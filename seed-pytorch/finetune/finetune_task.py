"""
FinetuneTaskModel — extends the SEED TaskModel with adapter integration.

Supports three modes:
    1. warmup:   Train adapter only (both encoders frozen)
    2. finetune: Train adapter + SEED diffusion (new encoder frozen)
    3. eval:     Full pipeline inference: NewEncoder → Adapter → SEED
"""

from __future__ import annotations

import importlib
from typing import Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.diffusion.networks.mlp.rdm_mlp import RDMMLP
from models.diffusion.pipeline.diffusion_pipeline import DiffusionPipeline

from finetune.adapter import EmbeddingAdapter, AdapterConfig
from finetune.registry import EncoderRegistry


class FinetuneTaskModel(nn.Module):
    """
    Full finetuning pipeline:  NewEncoder → Adapter → SEED Diffusion

    For warmup mode, also holds the reference encoder (SEED's original backbone)
    so that we can compute paired embeddings.
    """

    def __init__(self, args, **kwargs):
        super().__init__()

        self.mode: Literal["warmup", "finetune", "eval"] = getattr(args, "ft_mode", "finetune")

        # ---- 1. New (source) encoder ----
        new_encoder_n_mels = getattr(args, "ft_new_encoder_n_mels", getattr(args, "n_mels", 80))
        self.new_encoder, self.new_encoder_dim = EncoderRegistry.load(
            name=args.ft_new_encoder,
            pretrained=getattr(args, "ft_new_encoder_weights", None),
            freeze=True,
            n_mels=new_encoder_n_mels,
            C=getattr(args, "ft_new_encoder_C", getattr(args, "C", 1024)),
            nOut=getattr(args, "ft_new_encoder_nOut", getattr(args, "nOut", 256)),
            log_input=getattr(args, "log_input", True),
            encoder_type=getattr(args, "ft_new_encoder_type", getattr(args, "encoder_type", "ECA")),
        )

        # ---- 2. Reference (target) encoder — only needed during warmup ----
        if self.mode == "warmup":
            ref_n_mels = getattr(args, "n_mels", 80)
            self.ref_encoder, self.ref_encoder_dim = EncoderRegistry.load(
                name=args.backbone,
                pretrained=getattr(args, "pretrained_backbone_model", None),
                freeze=True,
                n_mels=ref_n_mels,
                C=getattr(args, "C", 1024),
                nOut=getattr(args, "nOut", 256),
                log_input=getattr(args, "log_input", True),
                encoder_type=getattr(args, "encoder_type", "ECA"),
            )
            target_dim = self.ref_encoder_dim
        else:
            self.ref_encoder = None
            target_dim = getattr(args, "nOut", 256)

        # ---- 3. Adapter ----
        adapter_cfg = AdapterConfig(
            source_dim=self.new_encoder_dim,
            target_dim=target_dim,
            adapter_type=getattr(args, "ft_adapter_type", "mlp"),
            hidden_dim=getattr(args, "ft_adapter_hidden_dim", None),
            num_layers=getattr(args, "ft_adapter_num_layers", 2),
            dropout=getattr(args, "ft_adapter_dropout", 0.0),
            use_spectral_norm=getattr(args, "ft_adapter_spectral_norm", False),
            use_learnable_scale=getattr(args, "ft_adapter_learnable_scale", True),
            activation=getattr(args, "ft_adapter_activation", "silu"),
        )
        self.adapter = EmbeddingAdapter(adapter_cfg)

        # ---- 4. SEED diffusion (only needed for finetune/eval) ----
        self.train_diffusion = getattr(args, "train_diffusion", True)
        self.embedding_size = target_dim

        if self.mode in ("finetune", "eval"):
            self.diffusion_network = RDMMLP(
                in_channels=self.embedding_size,
                time_embed_dim=self.embedding_size,
                model_channels=self.embedding_size * 2,
                bottleneck_channels=self.embedding_size * 2,
                out_channels=self.embedding_size,
                num_res_blocks=getattr(args, "diffusion_num_layers", 3),
                dropout=0,
                use_context=getattr(args, "conditional_diffusion", False),
                context_channels=self.embedding_size,
            )

            self.diffusion_pipeline = DiffusionPipeline(
                diffusion_network=self.diffusion_network,
                diffusion_pipeline=getattr(args, "diffusion_pipeline", "ddpm"),
                args=args,
            )
        else:
            self.diffusion_network = None
            self.diffusion_pipeline = None

        # ---- Set requires_grad based on mode ----
        self._configure_grad()

    def _configure_grad(self):
        """Freeze/unfreeze parameters based on current mode."""
        # New encoder is always frozen
        for p in self.new_encoder.parameters():
            p.requires_grad = False
        self.new_encoder.eval()

        # Reference encoder is always frozen (if present)
        if self.ref_encoder is not None:
            for p in self.ref_encoder.parameters():
                p.requires_grad = False
            self.ref_encoder.eval()

        if self.mode == "warmup":
            # Only adapter is trainable
            for p in self.adapter.parameters():
                p.requires_grad = True
            if self.diffusion_network is not None:
                for p in self.diffusion_network.parameters():
                    p.requires_grad = False

        elif self.mode == "finetune":
            # Adapter + diffusion are trainable
            for p in self.adapter.parameters():
                p.requires_grad = True
            if self.diffusion_network is not None:
                for p in self.diffusion_network.parameters():
                    p.requires_grad = True

        elif self.mode == "eval":
            for p in self.parameters():
                p.requires_grad = False

    def set_mode(self, mode: Literal["warmup", "finetune", "eval"]):
        """Switch training mode and reconfigure gradients."""
        self.mode = mode
        self._configure_grad()

    def get_trainable_params(self) -> list[nn.Parameter]:
        """Return list of currently trainable parameters."""
        return [p for p in self.parameters() if p.requires_grad]

    def forward(self, data, eval=False):
        """
        Forward pass.

        In warmup mode:
            data: (S, B, D) raw audio — passed through both encoders
            Returns: dict with 'source_embeds', 'target_embeds', 'adapted_embeds'

        In finetune mode:
            data: (S, B, D) raw audio — passed through new encoder + adapter + SEED
            Returns: dict with 'diffusion_loss'

        In eval mode:
            data: (B, D) or (num_eval, B, D) raw audio
            Returns: dict with 'speaker_embedding'
        """
        if eval or self.mode == "eval":
            return self._forward_eval(data)
        elif self.mode == "warmup":
            return self._forward_warmup(data)
        elif self.mode == "finetune":
            return self._forward_finetune(data)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def _forward_eval(self, data):
        """Eval: NewEncoder → Adapter → (optionally SEED)."""
        with torch.no_grad():
            self.new_encoder.eval()
            data = data.reshape(-1, data.size(-1)).cuda()
            embeds = self.new_encoder(data).detach()
            embeds = self.adapter(embeds)

        return {"speaker_embedding": embeds}

    def _forward_warmup(self, data):
        """
        Warmup: Both encoders process same audio, adapter aligns new → ref.

        data shape: (S, B, D) — S segments, B batch, D audio samples
        We only use the clean segment (index 0) for warmup alignment.
        """
        if len(data.size()) == 3:
            # Use clean audio only (first segment) for warmup
            clean_audio = data[0]  # (B, D)
        else:
            clean_audio = data

        clean_audio = clean_audio.cuda()

        with torch.no_grad():
            self.new_encoder.eval()
            self.ref_encoder.eval()
            source_embeds = self.new_encoder(clean_audio).detach()
            target_embeds = self.ref_encoder(clean_audio).detach()

        # Adapter is the only trainable component
        adapted_embeds = self.adapter(source_embeds)

        return {
            "source_embeds": source_embeds,
            "target_embeds": target_embeds,
            "adapted_embeds": adapted_embeds,
        }

    def _forward_finetune(self, data):
        """
        Finetune: NewEncoder → Adapter → SEED diffusion loss.

        Follows the same data protocol as original SEED:
        data shape: (S, B, D) where S = [clean, clean, music, noise, rir]
        """
        if len(data.size()) == 3:
            S, B, D = data.size()

        with torch.no_grad():
            self.new_encoder.eval()
            flat_data = data.reshape(-1, data.size(-1)).cuda()
            raw_embeds = self.new_encoder(flat_data).detach()

        # Pass through adapter (trainable)
        adapted_embeds = self.adapter(raw_embeds)

        adapted_embeds = adapted_embeds.reshape(S, B, adapted_embeds.size(-1))
        spk_target_embed = adapted_embeds[0]                    # Clean (B, D)
        spk_paired_embed = adapted_embeds[1:]                   # Clean+noisy (S-1, B, D)

        x_target = spk_target_embed.unsqueeze(0).expand(
            spk_paired_embed.size(0), -1, -1
        )  # (S-1, B, D)

        x_target = x_target.reshape(-1, x_target.size(-1))     # ((S-1)*B, D)
        x_start = spk_paired_embed.reshape(-1, spk_paired_embed.size(-1))

        nloss_diff, pred_embed = self.diffusion_pipeline(x_target=x_target, x_start=x_start)

        return {"diffusion_loss": nloss_diff}
