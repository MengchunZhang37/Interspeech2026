"""
Intermediate Adapter for cross-encoder embedding alignment.

Bridges the embedding space of a new encoder to the distribution expected
by the pretrained SEED diffusion network.  Three architecture variants:

  1. linear   – single Linear + LayerNorm  (fastest warmup, lowest capacity)
  2. mlp      – 2-3 layer MLP with residual connection + LayerNorm
  3. procrustes – orthogonal Procrustes initialisation followed by learnable affine

All variants optionally support:
  - Learnable scale/shift (affine after projection)
  - Spectral normalisation on projection weights
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class AdapterConfig:
    """Configuration for the embedding adapter."""
    source_dim: int = 256                       # Dimension of the new encoder's embeddings
    target_dim: int = 256                       # Dimension expected by SEED (backbone nOut)
    adapter_type: Literal["linear", "mlp", "procrustes"] = "mlp"
    hidden_dim: Optional[int] = None            # MLP hidden dim; defaults to max(src, tgt) * 2
    num_layers: int = 2                         # Number of layers for MLP variant
    dropout: float = 0.0
    use_spectral_norm: bool = False             # Apply spectral norm to linear layers
    use_learnable_scale: bool = True            # Learnable affine scale+shift after projection
    activation: Literal["silu", "relu", "gelu"] = "silu"

    def __post_init__(self):
        if self.hidden_dim is None:
            self.hidden_dim = max(self.source_dim, self.target_dim) * 2


def _get_activation(name: str) -> nn.Module:
    return {"silu": nn.SiLU(), "relu": nn.ReLU(), "gelu": nn.GELU()}[name]


def _maybe_spectral_norm(layer: nn.Linear, use: bool) -> nn.Linear:
    return nn.utils.spectral_norm(layer) if use else layer


# ---------------------------------------------------------------------------
# Adapter Architectures
# ---------------------------------------------------------------------------

class LinearAdapter(nn.Module):
    """Single linear projection + LayerNorm."""

    def __init__(self, cfg: AdapterConfig):
        super().__init__()
        self.proj = _maybe_spectral_norm(
            nn.Linear(cfg.source_dim, cfg.target_dim), cfg.use_spectral_norm
        )
        self.norm = nn.LayerNorm(cfg.target_dim)
        if cfg.use_learnable_scale:
            self.scale = nn.Parameter(torch.ones(cfg.target_dim))
            self.shift = nn.Parameter(torch.zeros(cfg.target_dim))
        else:
            self.scale = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(self.proj(x))
        if self.scale is not None:
            x = x * self.scale + self.shift
        return x


class MLPAdapter(nn.Module):
    """Multi-layer MLP with residual connection + LayerNorm."""

    def __init__(self, cfg: AdapterConfig):
        super().__init__()
        layers = []
        in_dim = cfg.source_dim
        for i in range(cfg.num_layers - 1):
            out_dim = cfg.hidden_dim
            layers.extend([
                _maybe_spectral_norm(nn.Linear(in_dim, out_dim), cfg.use_spectral_norm),
                nn.LayerNorm(out_dim),
                _get_activation(cfg.activation),
                nn.Dropout(cfg.dropout),
            ])
            in_dim = out_dim

        # Final projection to target dim
        layers.append(
            _maybe_spectral_norm(nn.Linear(in_dim, cfg.target_dim), cfg.use_spectral_norm)
        )
        self.net = nn.Sequential(*layers)
        self.norm = nn.LayerNorm(cfg.target_dim)

        # Residual shortcut (dimension-matching linear if dims differ)
        if cfg.source_dim != cfg.target_dim:
            self.residual_proj = nn.Linear(cfg.source_dim, cfg.target_dim, bias=False)
        else:
            self.residual_proj = nn.Identity()

        if cfg.use_learnable_scale:
            self.scale = nn.Parameter(torch.ones(cfg.target_dim))
            self.shift = nn.Parameter(torch.zeros(cfg.target_dim))
        else:
            self.scale = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.residual_proj(x)
        h = self.net(x)
        h = self.norm(h + residual)
        if self.scale is not None:
            h = h * self.scale + self.shift
        return h


class ProcrustesAdapter(nn.Module):
    """
    Orthogonal Procrustes initialisation + learnable affine.

    Initialise with the closed-form orthogonal solution Q = U V^T from the SVD
    of X_target^T X_source, then allow fine-tuning of the full weight matrix.
    This gives a strong starting point when the two embedding spaces are related
    by a near-isometric rotation (common for speaker encoders).
    """

    def __init__(self, cfg: AdapterConfig):
        super().__init__()
        assert cfg.source_dim == cfg.target_dim, (
            "Procrustes adapter requires source_dim == target_dim. "
            "Use 'mlp' adapter for different dimensions."
        )
        self.weight = nn.Parameter(torch.eye(cfg.source_dim))
        self.bias = nn.Parameter(torch.zeros(cfg.target_dim))
        self.norm = nn.LayerNorm(cfg.target_dim)

        if cfg.use_learnable_scale:
            self.scale = nn.Parameter(torch.ones(cfg.target_dim))
            self.shift = nn.Parameter(torch.zeros(cfg.target_dim))
        else:
            self.scale = None

    @torch.no_grad()
    def init_procrustes(self, source_embeds: torch.Tensor, target_embeds: torch.Tensor):
        """
        Compute optimal orthogonal mapping from source → target using SVD.

        Args:
            source_embeds: (N, D) embeddings from the new encoder
            target_embeds: (N, D) embeddings from SEED's original encoder
                           (same utterances, paired)
        """
        # Centre both sets
        source_centred = source_embeds - source_embeds.mean(0, keepdim=True)
        target_centred = target_embeds - target_embeds.mean(0, keepdim=True)

        # Cross-covariance
        M = target_centred.T @ source_centred  # (D, D)
        U, S, Vh = torch.linalg.svd(M)
        Q = U @ Vh  # Optimal orthogonal rotation

        self.weight.copy_(Q)
        self.bias.copy_(target_embeds.mean(0) - Q @ source_embeds.mean(0))
        print(f"[ProcrustesAdapter] Initialised with Procrustes alignment "
              f"(singular values range: {S.min():.4f} – {S.max():.4f})")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.linear(x, self.weight, self.bias)
        h = self.norm(h)
        if self.scale is not None:
            h = h * self.scale + self.shift
        return h


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

class EmbeddingAdapter(nn.Module):
    """
    Top-level adapter module — factory wrapper.

    Usage:
        cfg = AdapterConfig(source_dim=192, target_dim=256, adapter_type="mlp")
        adapter = EmbeddingAdapter(cfg)
        aligned = adapter(new_encoder_embeddings)
    """

    _REGISTRY = {
        "linear": LinearAdapter,
        "mlp": MLPAdapter,
        "procrustes": ProcrustesAdapter,
    }

    def __init__(self, cfg: AdapterConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.adapter_type not in self._REGISTRY:
            raise ValueError(f"Unknown adapter type '{cfg.adapter_type}'. "
                             f"Choose from {list(self._REGISTRY.keys())}")
        self.adapter = self._REGISTRY[cfg.adapter_type](cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.adapter(x)

    @torch.no_grad()
    def init_procrustes(self, source_embeds: torch.Tensor, target_embeds: torch.Tensor):
        """Initialise with Procrustes alignment (only for 'procrustes' type)."""
        if not isinstance(self.adapter, ProcrustesAdapter):
            print("[Warning] init_procrustes called on non-Procrustes adapter — skipping.")
            return
        self.adapter.init_procrustes(source_embeds, target_embeds)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
