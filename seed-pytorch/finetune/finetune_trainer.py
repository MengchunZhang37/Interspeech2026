"""
FinetuneTrainer — orchestrates the two-stage training pipeline:

    Stage 1 (warmup):    Train adapter to align new encoder → SEED encoder space
    Stage 2 (finetune):  Train adapter + SEED diffusion on downstream task
"""

from __future__ import annotations

import os
import sys
import time
import importlib
import itertools
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler

from finetune.losses import AdapterWarmupLoss
from finetune.diagnostics import EmbeddingDiagnostics

from DatasetLoader import test_dataset_loader
from task import (
    WrappedModel,
    tuneThresholdfromScore,
    ComputeErrorRates,
    ComputeMinDcf,
)

try:
    from torch_ema import ExponentialMovingAverage
except ImportError:
    ExponentialMovingAverage = None


class FinetuneTrainer:
    """
    Two-stage trainer for SEED finetuning.

    Attributes:
        task:  WrappedModel or DDP-wrapped FinetuneTaskModel
    """

    def __init__(self, task, args, **kwargs):
        self.task = task
        self.args = args
        self.gpu = args.gpu

        self.mixedprec = getattr(args, "mixedprec", False)
        self.scaler = GradScaler() if self.mixedprec else None
        self.grad_clip = getattr(args, "grad_clip", 9999)
        self.grad_clip_type = getattr(args, "grad_clip_type", 2.0)

        # Will be initialised per-stage
        self.optimizer = None
        self.scheduler = None
        self.lr_step = None

        # EMA for diffusion
        ema_decay = getattr(args, "ema", 0)
        self.ema = None
        if ema_decay > 0 and ExponentialMovingAverage is not None:
            diffnet = self.task.module.diffusion_network
            if diffnet is not None:
                self.ema = ExponentialMovingAverage(diffnet.parameters(), decay=ema_decay)

        # Diagnostics
        self.diagnostics = EmbeddingDiagnostics()

        # Warmup loss
        self.warmup_loss_fn = AdapterWarmupLoss(
            w_mse=getattr(args, "ft_warmup_w_mse", 1.0),
            w_cos=getattr(args, "ft_warmup_w_cos", 0.5),
            w_mmd=getattr(args, "ft_warmup_w_mmd", 0.1),
            w_moment=getattr(args, "ft_warmup_w_moment", 0.1),
        )

    # ------------------------------------------------------------------
    # Optimizer setup
    # ------------------------------------------------------------------

    def _setup_optimizer(self, params, lr: float, optimizer_name: str, scheduler_name: str, **kwargs):
        """Create optimizer and scheduler for a set of parameters."""
        Optimizer = importlib.import_module(f"optimizer.{optimizer_name}").__getattribute__("Optimizer")
        self.optimizer = Optimizer(params, lr=lr, **kwargs)

        Scheduler = importlib.import_module(f"scheduler.{scheduler_name}").__getattribute__("Scheduler")
        self.scheduler, self.lr_step = Scheduler(self.optimizer, **kwargs)

    # ------------------------------------------------------------------
    # Stage 1: Adapter Warmup
    # ------------------------------------------------------------------

    def run_warmup(self, train_loader, num_epochs: int, lr: float = 1e-3,
                   diag_interval: int = 5, save_dir: str = ""):
        """
        Stage 1: Train adapter to align new encoder embeddings to the SEED
        encoder embedding space.

        Both encoders are frozen; only the adapter is trained.
        """
        model = self.task.module
        model.set_mode("warmup")

        # Setup optimizer for adapter only
        adapter_params = list(model.adapter.parameters())
        self._setup_optimizer(
            adapter_params,
            lr=lr,
            optimizer_name=getattr(self.args, "ft_warmup_optimizer", "adam"),
            scheduler_name=getattr(self.args, "ft_warmup_scheduler", "steplr"),
            weight_decay=getattr(self.args, "weight_decay", 5e-5),
            lr_decay=getattr(self.args, "lr_decay", 0.97),
            lr_decay_interval=getattr(self.args, "lr_decay_interval", 1),
        )

        print("\n" + "=" * 72)
        print("  STAGE 1: ADAPTER WARMUP")
        print(f"  Trainable params: {sum(p.numel() for p in adapter_params)/1e3:.1f}K")
        print(f"  Epochs: {num_epochs}, LR: {lr}")
        print("=" * 72 + "\n")

        best_loss = float("inf")

        for epoch in range(num_epochs):
            self.task.train()
            # Keep encoders in eval
            model.new_encoder.eval()
            if model.ref_encoder is not None:
                model.ref_encoder.eval()

            epoch_loss = 0.0
            epoch_losses = {}
            counter = 0
            tstart = time.time()

            for idx, data in enumerate(train_loader):
                data = data.transpose(1, 0)  # (B, S, D) → (S, B, D)

                self.optimizer.zero_grad()

                with autocast(enabled=self.mixedprec):
                    outputs = self.task(data)

                    losses = self.warmup_loss_fn(
                        adapted=outputs["adapted_embeds"],
                        target=outputs["target_embeds"],
                        paired=True,
                    )
                    loss = losses["total"]

                if self.mixedprec and self.scaler is not None:
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(adapter_params, self.grad_clip, self.grad_clip_type)
                    self.optimizer.step()

                epoch_loss += loss.item()
                for k, v in losses.items():
                    epoch_losses[k] = epoch_losses.get(k, 0.0) + v.item()
                counter += 1

                # Collect diagnostics periodically
                if epoch % diag_interval == 0 and idx < 10:
                    self.diagnostics.collect(
                        source=outputs["source_embeds"],
                        target=outputs["target_embeds"],
                        adapted=outputs["adapted_embeds"].detach(),
                    )

            avg_loss = epoch_loss / counter
            telapsed = time.time() - tstart

            if self.lr_step == "epoch":
                self.scheduler.step()

            lr_current = self.optimizer.param_groups[0]["lr"]

            # Print summary
            loss_parts = " | ".join(
                f"{k}: {v / counter:.4f}" for k, v in epoch_losses.items() if k != "total"
            )
            print(f"  [Warmup] Epoch {epoch:3d}/{num_epochs}  Loss: {avg_loss:.6f}  "
                  f"({loss_parts})  LR: {lr_current:.6f}  Time: {telapsed:.1f}s")

            # Save best
            if avg_loss < best_loss and save_dir:
                best_loss = avg_loss
                os.makedirs(save_dir, exist_ok=True)
                path = os.path.join(save_dir, "adapter_warmup_best.pt")
                torch.save(model.adapter.state_dict(), path)
                print(f"    → Saved best adapter to {path}")

            # Run diagnostics
            if epoch % diag_interval == 0 and epoch > 0:
                report = self.diagnostics.compute_report()
                self.diagnostics.print_report(report)
                if save_dir:
                    self.diagnostics.save_for_visualization(
                        os.path.join(save_dir, f"diag_epoch_{epoch}")
                    )
                self.diagnostics.reset()

        # Final save
        if save_dir:
            path = os.path.join(save_dir, "adapter_warmup_final.pt")
            torch.save(model.adapter.state_dict(), path)
            print(f"\n  [Warmup] Final adapter saved to {path}")

        # Final diagnostics
        print("\n  [Warmup] Running final diagnostics...")
        self.task.eval()
        model.new_encoder.eval()
        if model.ref_encoder is not None:
            model.ref_encoder.eval()
        self.diagnostics.reset()
        with torch.no_grad():
            for idx, data in enumerate(train_loader):
                if idx >= 20:  # Sample ~20 batches
                    break
                data = data.transpose(1, 0)
                outputs = self.task(data)
                self.diagnostics.collect(
                    source=outputs["source_embeds"],
                    target=outputs["target_embeds"],
                    adapted=outputs["adapted_embeds"],
                )
        report = self.diagnostics.compute_report()
        self.diagnostics.print_report(report)
        if save_dir:
            self.diagnostics.save_for_visualization(os.path.join(save_dir, "diag_final"))
        self.diagnostics.reset()

        return best_loss

    # ------------------------------------------------------------------
    # Stage 2: SEED Finetuning
    # ------------------------------------------------------------------

    def run_finetune(
        self,
        train_loader,
        test_lists: list[str],
        num_epochs: int,
        lr: float = 5e-4,
        test_interval: int = 1,
        save_dir: str = "",
        logger=None,
    ):
        """
        Stage 2: Finetune adapter + SEED diffusion network together.
        Follows the same training protocol as original SEED.
        """
        model = self.task.module
        model.set_mode("finetune")

        trainable_params = model.get_trainable_params()
        self._setup_optimizer(
            trainable_params,
            lr=lr,
            optimizer_name=getattr(self.args, "optimizer", "adamW"),
            scheduler_name=getattr(self.args, "scheduler", "steplr"),
            weight_decay=getattr(self.args, "weight_decay", 5e-5),
            lr_decay=getattr(self.args, "lr_decay", 1),
            lr_decay_interval=getattr(self.args, "lr_decay_interval", 1),
        )

        adapter_params_count = sum(p.numel() for p in model.adapter.parameters())
        diffusion_params_count = sum(
            p.numel() for p in model.diffusion_network.parameters()
        ) if model.diffusion_network else 0

        print("\n" + "=" * 72)
        print("  STAGE 2: SEED FINETUNING")
        print(f"  Adapter params:   {adapter_params_count / 1e3:.1f}K")
        print(f"  Diffusion params: {diffusion_params_count / 1e6:.2f}M")
        print(f"  Total trainable:  {sum(p.numel() for p in trainable_params) / 1e6:.2f}M")
        print(f"  Epochs: {num_epochs}, LR: {lr}")
        print("=" * 72 + "\n")

        for epoch in range(num_epochs):
            loss, _ = self._train_epoch(train_loader, epoch, logger=logger)

            lr_current = self.optimizer.param_groups[0]["lr"]
            print(f"\n  [Finetune] Epoch {epoch:3d}/{num_epochs}  "
                  f"Loss: {loss:.6f}  LR: {lr_current:.6f}")

            if self.lr_step == "epoch":
                self.scheduler.step()

            # Evaluation
            if epoch % test_interval == 0 and test_lists:
                for test_list in test_lists:
                    test_name = os.path.splitext(os.path.basename(test_list))[0]
                    self.args.test_list = test_list
                    eer, mindcf, threshold = self.evaluate(
                        test_list=test_list,
                        test_path=self.args.test_path,
                    )
                    if eer is not None:
                        print(f"    [{test_name}] EER: {eer:.4f}%  MinDCF: {mindcf:.5f}")

                        if logger is not None:
                            logger.log({
                                f"eval/EER_{test_name}": eer,
                                f"eval/MinDCF_{test_name}": mindcf,
                                "epoch": epoch,
                            })

                # Save checkpoint
                if save_dir:
                    os.makedirs(save_dir, exist_ok=True)
                    self._save_checkpoint(
                        os.path.join(save_dir, f"checkpoint_epoch_{epoch:04d}.pt"),
                        epoch=epoch,
                    )

        # Final save
        if save_dir:
            self._save_checkpoint(
                os.path.join(save_dir, "checkpoint_final.pt"),
                epoch=num_epochs,
            )
            print(f"\n  [Finetune] Final checkpoint saved to {save_dir}/checkpoint_final.pt")

    def _train_epoch(self, loader, epoch, logger=None):
        """Single training epoch for finetuning (matches original SEED protocol)."""
        self.task.train()
        # Keep encoder in eval
        self.task.module.new_encoder.eval()

        total_loss = 0.0
        counter = 0
        tstart = time.time()

        for idx, data in enumerate(loader):
            data = data.transpose(1, 0)  # (B, S, D) → (S, B, D)

            self.optimizer.zero_grad()

            with autocast(enabled=self.mixedprec):
                outputs = self.task(data)
                nloss = outputs["diffusion_loss"]

            if self.mixedprec and self.scaler is not None:
                self.scaler.scale(nloss).backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.task.parameters(), self.grad_clip, self.grad_clip_type
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                nloss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.task.parameters(), self.grad_clip, self.grad_clip_type
                )
                self.optimizer.step()

            if self.ema is not None:
                self.ema.update(self.task.module.diffusion_network.parameters())

            total_loss += nloss.item()
            counter += 1

            if self.lr_step == "iteration":
                self.scheduler.step()

            telapsed = time.time() - tstart
            tstart = time.time()

            if idx % 50 == 0:
                sys.stdout.write(
                    f"\r  [Finetune] Epoch {epoch} | Batch {idx}/{len(loader)} | "
                    f"Loss: {total_loss / counter:.4f} | "
                    f"Speed: {loader.batch_size / telapsed:.1f} Hz"
                )
                sys.stdout.flush()

            if logger is not None and idx % 10 == 0:
                logger.log({
                    "train/loss_step": total_loss / counter,
                    "train/grad_norm": grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm,
                    "train/lr": self.optimizer.param_groups[0]["lr"],
                })

        return total_loss / max(counter, 1), 0.0

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, test_list: str, test_path: str) -> tuple:
        """
        Run speaker verification evaluation using the finetuned pipeline.
        Compatible with the original SEED evaluation protocol.
        """
        self.task.eval()
        model = self.task.module

        # Apply EMA if available
        ema_active = False
        if self.ema is not None and model.diffusion_network is not None:
            self.ema.store(model.diffusion_network.parameters())
            self.ema.copy_to(model.diffusion_network.parameters())
            ema_active = True

        feats = {}
        num_eval = self.args.num_eval

        with open(test_list) as f:
            lines = f.readlines()

        files = list(itertools.chain(*[x.strip().split()[-2:] for x in lines]))
        setfiles = list(set(files))
        setfiles.sort()

        test_dataset = test_dataset_loader(
            setfiles, test_path,
            eval_frames=self.args.eval_frames,
            num_eval=num_eval,
            musan_path=self.args.musan_path,
            rir_path=self.args.rir_path,
        )
        test_loader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=max(1, self.args.batch_size // num_eval),
            shuffle=False,
            num_workers=self.args.nDataLoaderThread,
            drop_last=False,
        )

        for idx, data in enumerate(test_loader):
            inp, labels = data
            with torch.no_grad():
                outputs = self.task(inp, eval=True)
                spk_embeds = outputs["speaker_embedding"]

                # Apply SEED diffusion if available
                if model.diffusion_pipeline is not None and self.args.train_diffusion:
                    enhanced = model.diffusion_pipeline.sample(x_start=spk_embeds, args=self.args)
                    spk_embeds = spk_embeds + enhanced if self.args.feature_ensemble else enhanced

                embed_dims = spk_embeds.size(-1)
                spk_embeds = spk_embeds.reshape(-1, num_eval, embed_dims).detach().cpu()

            for i, label in enumerate(labels):
                feats[label] = spk_embeds[i]

        # Restore EMA
        if ema_active:
            self.ema.restore(model.diffusion_network.parameters())

        # Compute scores
        all_scores, all_labels = [], []
        import random as _random
        import numpy

        for line in lines:
            data = line.split()
            if len(data) == 2:
                data = [_random.randint(0, 1)] + data

            ref_feat = feats[data[1]].cuda().float()
            com_feat = feats[data[2]].cuda().float()

            ref_feat = F.normalize(ref_feat, p=2, dim=1)
            com_feat = F.normalize(com_feat, p=2, dim=1)

            dist = torch.cdist(
                ref_feat.reshape(-1, embed_dims),
                com_feat.reshape(-1, embed_dims),
            ).detach().cpu().numpy()
            score = -1 * numpy.mean(dist)

            all_scores.append(score)
            all_labels.append(int(data[0]))

        result = tuneThresholdfromScore(all_scores, all_labels, [1, 0.1])
        eer = result[1]
        fnrs, fprs, thresholds = ComputeErrorRates(all_scores, all_labels)
        mindcf, threshold = ComputeMinDcf(
            fnrs, fprs, thresholds,
            self.args.dcf_p_target, self.args.dcf_c_miss, self.args.dcf_c_fa,
        )

        return eer, mindcf, threshold

    # ------------------------------------------------------------------
    # Save / Load
    # ------------------------------------------------------------------

    def _save_checkpoint(self, path: str, epoch: int = 0):
        """Save full finetuning checkpoint."""
        model = self.task.module
        checkpoint = {
            "epoch": epoch,
            "adapter_state_dict": model.adapter.state_dict(),
        }
        if model.diffusion_network is not None:
            checkpoint["diffusion_state_dict"] = model.diffusion_network.state_dict()
        if self.optimizer is not None:
            checkpoint["optimizer_state_dict"] = self.optimizer.state_dict()
        if self.ema is not None:
            checkpoint["ema_state_dict"] = self.ema.state_dict()
        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str, load_optimizer: bool = False):
        """Load a finetuning checkpoint."""
        checkpoint = torch.load(path, map_location=f"cuda:{self.gpu}")
        model = self.task.module

        model.adapter.load_state_dict(checkpoint["adapter_state_dict"])
        print(f"[FinetuneTrainer] Loaded adapter weights from {path}")

        if "diffusion_state_dict" in checkpoint and model.diffusion_network is not None:
            model.diffusion_network.load_state_dict(checkpoint["diffusion_state_dict"])
            print(f"[FinetuneTrainer] Loaded diffusion weights from {path}")

        if load_optimizer and "optimizer_state_dict" in checkpoint and self.optimizer is not None:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        return checkpoint.get("epoch", 0)

    def load_adapter_weights(self, path: str):
        """Load only adapter weights (e.g., from warmup stage)."""
        state_dict = torch.load(path, map_location=f"cuda:{self.gpu}")
        self.task.module.adapter.load_state_dict(state_dict)
        print(f"[FinetuneTrainer] Loaded adapter from {path}")

    def load_seed_diffusion_weights(self, path: str):
        """Load pretrained SEED diffusion weights."""
        state_dict = torch.load(path, map_location=f"cuda:{self.gpu}")
        model = self.task.module
        if model.diffusion_network is not None:
            incompatible = model.diffusion_network.load_state_dict(state_dict, strict=False)
            print(f"[FinetuneTrainer] Loaded SEED diffusion from {path}")
            if incompatible.missing_keys:
                print(f"  Missing: {incompatible.missing_keys[:5]}...")
            if incompatible.unexpected_keys:
                print(f"  Unexpected: {incompatible.unexpected_keys[:5]}...")
        else:
            print("[FinetuneTrainer] Warning: No diffusion network to load into.")
