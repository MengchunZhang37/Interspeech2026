"""
Loss functions for adapter warmup training.

Provides point-wise (MSE, cosine) and distributional (MMD) alignment losses,
plus a combined loss that balances both.
"""

from __future__ import annotations

from typing import Literal, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class CosineSimilarityLoss(nn.Module):
    """1 - mean(cosine_similarity(pred, target))."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return 1.0 - F.cosine_similarity(pred, target, dim=-1).mean()


class GaussianMMDLoss(nn.Module):
    """
    Maximum Mean Discrepancy with Gaussian (RBF) kernel.

    Measures the distributional distance between two sets of embeddings.
    Uses multiple bandwidths for robustness (median heuristic + neighbours).
    """

    def __init__(self, bandwidths: Optional[list[float]] = None):
        super().__init__()
        self.bandwidths = bandwidths  # If None, auto-computed

    @staticmethod
    def _pairwise_sq_dist(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Pairwise squared L2 distances between rows of x and y."""
        return torch.cdist(x, y, p=2.0).pow(2)

    def _gaussian_kernel(self, sq_dist: torch.Tensor, bandwidths: list[float]) -> torch.Tensor:
        """Multi-bandwidth Gaussian kernel."""
        kernels = []
        for bw in bandwidths:
            kernels.append(torch.exp(-sq_dist / (2.0 * bw * bw)))
        return torch.stack(kernels).mean(0)

    def forward(self, source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Auto bandwidth: use median heuristic
        if self.bandwidths is None:
            with torch.no_grad():
                all_data = torch.cat([source, target], dim=0)
                dists = self._pairwise_sq_dist(all_data, all_data)
                median_dist = dists.median().sqrt().item()
                bandwidths = [median_dist * f for f in [0.5, 1.0, 2.0]]
        else:
            bandwidths = self.bandwidths

        xx = self._gaussian_kernel(self._pairwise_sq_dist(source, source), bandwidths)
        yy = self._gaussian_kernel(self._pairwise_sq_dist(target, target), bandwidths)
        xy = self._gaussian_kernel(self._pairwise_sq_dist(source, target), bandwidths)

        return xx.mean() + yy.mean() - 2.0 * xy.mean()


class MomentMatchingLoss(nn.Module):
    """
    Match first and second moments (mean + variance) of two embedding distributions.
    Lightweight alternative to full MMD.
    """

    def forward(self, source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        mean_loss = F.mse_loss(source.mean(0), target.mean(0))
        var_loss = F.mse_loss(source.var(0), target.var(0))
        return mean_loss + var_loss


class AdapterWarmupLoss(nn.Module):
    """
    Combined warmup loss for adapter training.

    L = w_mse * MSE(adapted, target)
      + w_cos * (1 - cos_sim(adapted, target))
      + w_mmd * MMD(adapted, target)
      + w_moment * MomentMatch(adapted, target)

    Supports paired mode (point-wise + distributional) and
    unpaired mode (distributional only).

    Args:
        w_mse:    Weight for point-wise MSE (requires paired data)
        w_cos:    Weight for cosine similarity loss (requires paired data)
        w_mmd:    Weight for MMD distributional loss
        w_moment: Weight for moment matching loss
    """

    def __init__(
        self,
        w_mse: float = 1.0,
        w_cos: float = 0.5,
        w_mmd: float = 0.1,
        w_moment: float = 0.1,
    ):
        super().__init__()
        self.w_mse = w_mse
        self.w_cos = w_cos
        self.w_mmd = w_mmd
        self.w_moment = w_moment

        self.mse_loss = nn.MSELoss()
        self.cos_loss = CosineSimilarityLoss()
        self.mmd_loss = GaussianMMDLoss()
        self.moment_loss = MomentMatchingLoss()

    def forward(
        self,
        adapted: torch.Tensor,
        target: torch.Tensor,
        paired: bool = True,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            adapted: (B, D) adapted embeddings from new encoder through adapter
            target:  (B, D) target embeddings from SEED's original encoder
            paired:  whether adapted[i] and target[i] correspond to the same utterance

        Returns:
            dict with 'total', 'mse', 'cosine', 'mmd', 'moment' losses
        """
        losses = {}
        total = torch.tensor(0.0, device=adapted.device)

        if paired and self.w_mse > 0:
            mse = self.mse_loss(adapted, target)
            losses["mse"] = mse
            total = total + self.w_mse * mse

        if paired and self.w_cos > 0:
            cos = self.cos_loss(adapted, target)
            losses["cosine"] = cos
            total = total + self.w_cos * cos

        if self.w_mmd > 0:
            mmd = self.mmd_loss(adapted, target)
            losses["mmd"] = mmd
            total = total + self.w_mmd * mmd

        if self.w_moment > 0:
            moment = self.moment_loss(adapted, target)
            losses["moment"] = moment
            total = total + self.w_moment * moment

        losses["total"] = total
        return losses
