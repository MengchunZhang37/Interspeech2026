"""
Embedding distribution diagnostics.

Provides tools for monitoring whether the adapter output distribution
stays within the support of SEED's training distribution.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F


class EmbeddingDiagnostics:
    """
    Collects and compares embedding statistics between source and target
    distributions during adapter warmup and finetuning.

    Tracks:
        - Per-dimension mean, std
        - L2 norm distribution
        - Cosine similarity distribution (if paired)
        - Effective dimensionality (PCA)
        - Condition number of covariance
    """

    def __init__(self, max_samples: int = 10000):
        self.max_samples = max_samples
        self._source_buffer = []
        self._target_buffer = []
        self._adapted_buffer = []

    def reset(self):
        self._source_buffer.clear()
        self._target_buffer.clear()
        self._adapted_buffer.clear()

    @torch.no_grad()
    def collect(
        self,
        source: Optional[torch.Tensor] = None,
        target: Optional[torch.Tensor] = None,
        adapted: Optional[torch.Tensor] = None,
    ):
        """Accumulate embedding batches for later analysis."""
        for buf, tensor in [
            (self._source_buffer, source),
            (self._target_buffer, target),
            (self._adapted_buffer, adapted),
        ]:
            if tensor is not None:
                buf.append(tensor.detach().cpu())

    def _get_tensor(self, buf: list) -> Optional[torch.Tensor]:
        if not buf:
            return None
        t = torch.cat(buf, dim=0)
        if t.shape[0] > self.max_samples:
            idx = torch.randperm(t.shape[0])[: self.max_samples]
            t = t[idx]
        return t

    @torch.no_grad()
    def compute_report(self) -> dict:
        """
        Compute a comprehensive diagnostic report.

        Returns dict with keys:
            target_stats, adapted_stats, source_stats:
                Each contains {mean, std, l2_norm_mean, l2_norm_std,
                               effective_dim, cov_condition_number}
            alignment:
                {mse, cosine_sim_mean, cosine_sim_std, mmd_approx,
                 mean_diff_norm, std_diff_norm}
        """
        target = self._get_tensor(self._target_buffer)
        adapted = self._get_tensor(self._adapted_buffer)
        source = self._get_tensor(self._source_buffer)

        report = {}

        for name, tensor in [("target", target), ("adapted", adapted), ("source", source)]:
            if tensor is not None:
                report[f"{name}_stats"] = self._compute_stats(tensor)

        if target is not None and adapted is not None:
            report["alignment"] = self._compute_alignment(adapted, target)

        return report

    @staticmethod
    def _compute_stats(x: torch.Tensor) -> dict:
        """Per-distribution statistics."""
        norms = x.norm(dim=-1)
        stats = {
            "mean_per_dim": x.mean(0),
            "std_per_dim": x.std(0),
            "global_mean": x.mean().item(),
            "global_std": x.std().item(),
            "l2_norm_mean": norms.mean().item(),
            "l2_norm_std": norms.std().item(),
            "l2_norm_min": norms.min().item(),
            "l2_norm_max": norms.max().item(),
        }

        # Effective dimensionality via PCA (participation ratio)
        try:
            centred = x - x.mean(0, keepdim=True)
            cov = (centred.T @ centred) / (x.shape[0] - 1)
            eigvals = torch.linalg.eigvalsh(cov)
            eigvals = eigvals.clamp(min=0)
            # Participation ratio: (sum λ)^2 / sum(λ^2)
            total = eigvals.sum()
            if total > 0:
                p = eigvals / total
                stats["effective_dim"] = (total ** 2 / (eigvals ** 2).sum()).item()
            else:
                stats["effective_dim"] = 0.0

            # Condition number (ratio of largest to smallest non-zero eigenvalue)
            nonzero = eigvals[eigvals > 1e-10]
            if len(nonzero) > 0:
                stats["cov_condition_number"] = (nonzero.max() / nonzero.min()).item()
            else:
                stats["cov_condition_number"] = float("inf")
        except Exception:
            stats["effective_dim"] = -1
            stats["cov_condition_number"] = -1

        return stats

    @staticmethod
    def _compute_alignment(adapted: torch.Tensor, target: torch.Tensor) -> dict:
        """Alignment metrics between adapted and target distributions."""
        n = min(adapted.shape[0], target.shape[0])
        adapted, target = adapted[:n], target[:n]

        # Point-wise (assumes paired data)
        mse = F.mse_loss(adapted, target).item()
        cos_sim = F.cosine_similarity(adapted, target, dim=-1)

        # Distributional
        mean_diff = (adapted.mean(0) - target.mean(0)).norm().item()
        std_diff = (adapted.std(0) - target.std(0)).norm().item()

        return {
            "mse": mse,
            "cosine_sim_mean": cos_sim.mean().item(),
            "cosine_sim_std": cos_sim.std().item(),
            "mean_diff_norm": mean_diff,
            "std_diff_norm": std_diff,
        }

    def print_report(self, report: Optional[dict] = None):
        """Pretty-print the diagnostic report."""
        if report is None:
            report = self.compute_report()

        print("\n" + "=" * 72)
        print("  EMBEDDING DISTRIBUTION DIAGNOSTICS")
        print("=" * 72)

        for name in ["target", "adapted", "source"]:
            key = f"{name}_stats"
            if key not in report:
                continue
            s = report[key]
            print(f"\n  [{name.upper()}]")
            print(f"    Global mean/std:      {s['global_mean']:.4f} / {s['global_std']:.4f}")
            print(f"    L2 norm (mean±std):   {s['l2_norm_mean']:.4f} ± {s['l2_norm_std']:.4f}")
            print(f"    L2 norm (min/max):    {s['l2_norm_min']:.4f} / {s['l2_norm_max']:.4f}")
            print(f"    Effective dim:        {s['effective_dim']:.1f}")
            cond = s['cov_condition_number']
            print(f"    Cov condition number:  {cond:.1f}" if cond < 1e8 else f"    Cov condition number:  {cond:.2e}")

        if "alignment" in report:
            a = report["alignment"]
            print(f"\n  [ALIGNMENT: adapted → target]")
            print(f"    MSE:                  {a['mse']:.6f}")
            print(f"    Cosine sim (mean±std): {a['cosine_sim_mean']:.4f} ± {a['cosine_sim_std']:.4f}")
            print(f"    Mean diff norm:       {a['mean_diff_norm']:.4f}")
            print(f"    Std diff norm:        {a['std_diff_norm']:.4f}")

        print("=" * 72 + "\n")

    @torch.no_grad()
    def save_for_visualization(self, save_dir: str, report: Optional[dict] = None):
        """
        Save raw embeddings and stats as .npy files for external visualisation
        (e.g., t-SNE / UMAP in a Jupyter notebook).
        """
        os.makedirs(save_dir, exist_ok=True)
        for name, buf in [
            ("target", self._target_buffer),
            ("adapted", self._adapted_buffer),
            ("source", self._source_buffer),
        ]:
            tensor = self._get_tensor(buf)
            if tensor is not None:
                np.save(os.path.join(save_dir, f"{name}_embeddings.npy"), tensor.numpy())

        if report is None:
            report = self.compute_report()

        # Save scalar metrics
        scalars = {}
        for key in report:
            if isinstance(report[key], dict):
                for k, v in report[key].items():
                    if isinstance(v, (int, float)):
                        scalars[f"{key}/{k}"] = v
        np.savez(os.path.join(save_dir, "diagnostics_scalars.npz"), **scalars)
        print(f"[Diagnostics] Saved embeddings and stats to {save_dir}")
