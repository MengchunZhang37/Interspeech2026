# SEED Finetuning Framework — User Guide

## Overview

This framework extends the [SEED](https://github.com/kaistmm/seed-pytorch) (Speaker Embedding Enhancement Diffusion) model with a production-ready finetuning pipeline for adapting SEED to work with different encoders and downstream tasks. The core idea: insert a lightweight **adapter** between a new encoder and the pretrained SEED diffusion network, train it in two stages, and obtain enhanced embeddings for your target task.

```
Pipeline:   NewEncoder  →  Adapter  →  SEED Diffusion  →  Enhanced Embedding
               (frozen)    (trainable)     (trainable)
```

---

## Architecture

### File Structure

```
seed-pytorch/
├── finetune/                          # ← NEW: Finetuning framework
│   ├── __init__.py
│   ├── adapter.py                     # Adapter architectures (linear, MLP, Procrustes)
│   ├── losses.py                      # Warmup losses (MSE, cosine, MMD, moment)
│   ├── registry.py                    # Encoder registry for plug-and-play encoders
│   ├── diagnostics.py                 # Embedding distribution monitoring
│   ├── finetune_task.py               # FinetuneTaskModel (extends TaskModel)
│   └── finetune_trainer.py            # Two-stage trainer orchestration
├── configs/
│   ├── finetune_template.yaml         # ← NEW: General-purpose template config
│   ├── finetune_sanity_ecapa2resnet.yaml  # ← NEW: Sanity check config
│   └── finetune_sanity_resnet2ecapa.yaml  # ← NEW: Sanity check config
├── run_finetune.py                    # ← NEW: Main finetuning entry point
├── run_sanity_check.py                # ← NEW: Sanity check experiment
├── main.py                           # Original SEED entry point (untouched)
├── task.py                            # Original SEED task model (untouched)
└── ...                                # All original SEED files preserved
```

### Module Descriptions

**`finetune/adapter.py`** — Three adapter architectures:

- **`linear`**: Single `Linear → LayerNorm → Scale/Shift`. The smallest and fastest, with roughly `source_dim × target_dim` parameters. Use when the two embedding spaces are related by a near-affine transformation.
- **`mlp`** (recommended): Multi-layer MLP with residual connection. Uses `Linear → LN → SiLU → Linear → LN + Residual → Scale/Shift`. Provides enough capacity to capture non-linear warping between manifolds while remaining lightweight (~50–200K parameters depending on dims).
- **`procrustes`**: Initialised with the closed-form orthogonal Procrustes solution (SVD of cross-covariance), then fine-tuned. Requires `source_dim == target_dim`. Ideal when you know the two embedding spaces are related by a near-isometric rotation (common for different speaker encoders trained on similar data).

All variants include optional **learnable scale/shift** (per-dimension affine) and **spectral normalisation** for training stability.

**`finetune/losses.py`** — Warmup loss components:

- **MSE**: Point-wise mean squared error (requires paired data, i.e. same utterance through both encoders).
- **Cosine similarity**: `1 - cos_sim(adapted, target)`, aligns embedding directions on the hypersphere.
- **MMD** (Maximum Mean Discrepancy): Multi-bandwidth Gaussian kernel MMD for distributional alignment. Uses median heuristic for automatic bandwidth selection.
- **Moment matching**: Matches per-dimension mean and variance — a lightweight distributional regulariser.

The combined `AdapterWarmupLoss` sums all four with configurable weights. Default: `w_mse=1.0, w_cos=0.5, w_mmd=0.1, w_moment=0.1`.

**`finetune/diagnostics.py`** — Monitors whether adapted embeddings stay within SEED's expected distribution. Tracks per-dimension statistics, L2 norm distributions, effective dimensionality (PCA participation ratio), covariance condition number, and point-wise alignment metrics. Outputs `.npy` files for external t-SNE/UMAP visualisation.

**`finetune/registry.py`** — Unified interface for loading encoders. Built-in support for `ECAPA_TDNN` and `ResNetSE34V2`. Register custom encoders via `EncoderRegistry.register("MyEncoder", factory_fn, default_nOut=768)`.

---

## Two-Stage Training Pipeline

### Stage 1: Adapter Warmup

Both the new encoder and SEED's original (reference) encoder are frozen. Only the adapter is trained to minimise the combined alignment loss.

```
Clean audio  →  NewEncoder (frozen)  →  Adapter (training)  →  adapted_embed
             →  RefEncoder (frozen)  →                          target_embed

Loss = MSE(adapted, target) + cos_loss + MMD + moment_matching
```

This stage ensures the adapter output distribution overlaps significantly with the distribution SEED was trained on. Diagnostics are printed periodically to monitor convergence.

### Stage 2: SEED Finetuning

The reference encoder is removed. The adapter and SEED diffusion network are trained jointly using the same DDPM loss as original SEED.

```
[clean, clean, music, noise, rir] audio
    → NewEncoder (frozen) → Adapter (training) → SEED Diffusion (training)
    → diffusion loss (L1 sample prediction)
```

This stage fine-tunes SEED to work with the adapter-transformed embeddings, recovering or exceeding the original SEED performance.

---

## Step-by-Step Usage

### Prerequisites

Ensure the original SEED setup is complete:

```bash
cd seed-pytorch
pip install -r requirements.txt
# Prepare datasets following datasets/README.md
# Download pretrained models to pretrained/
```

### Step 1: Run the Sanity Check

**Always start here.** The sanity check verifies the framework works by testing the simplest transfer scenario: using SEED trained with one encoder but evaluating with the other built-in encoder.

```bash
# Test: ECAPA-TDNN embeddings → adapter → SEED trained on ResNetSE34V2
python run_sanity_check.py --config configs/finetune_sanity_ecapa2resnet.yaml

# Or the reverse direction:
python run_sanity_check.py --config configs/finetune_sanity_resnet2ecapa.yaml

# Quick mode for debugging (5 warmup + 10 finetune epochs):
python run_sanity_check.py --config configs/finetune_sanity_ecapa2resnet.yaml --quick
```

The sanity check runs both stages automatically and prints EER/MinDCF at the end. Compare these against the baseline (original SEED with its native encoder). If finetuned results are close to or better than baseline, the framework is working correctly.

### Step 2: Configure Your Experiment

Copy the template and modify for your task:

```bash
cp configs/finetune_template.yaml configs/my_experiment.yaml
```

Key parameters to set:

```yaml
# What SEED was trained on (reference encoder)
backbone: ECAPA_TDNN
pretrained_backbone_model: ./pretrained/official_ecapatdnn.model
nOut: 256

# What you want to use (new encoder)
ft_new_encoder: ECAPA_TDNN          # or your custom encoder name
ft_new_encoder_weights: /path/to/weights.pt
ft_new_encoder_nOut: 192             # your encoder's embedding dim

# SEED diffusion weights
pretrained_diffusion_model: ./pretrained/ecapa_SEED_evalseed_898.model

# Adapter (mlp recommended for different dims, procrustes for same dims)
ft_adapter_type: mlp
ft_adapter_num_layers: 2
```

### Step 3: Run Both Stages

```bash
# Run warmup then finetune sequentially:
python run_finetune.py --config configs/my_experiment.yaml --stage both

# Or run stages separately (useful for tuning):
python run_finetune.py --config configs/my_experiment.yaml --stage warmup
python run_finetune.py --config configs/my_experiment.yaml --stage finetune \
    --adapter_weights exps/finetune/warmup/adapter_warmup_best.pt

# Evaluate a checkpoint:
python run_finetune.py --config configs/my_experiment.yaml --stage eval \
    --checkpoint exps/finetune/finetune/checkpoint_final.pt
```

### Step 4: Monitor Diagnostics

During warmup, the framework prints diagnostic reports every `ft_warmup_diag_interval` epochs:

```
========================================================================
  EMBEDDING DISTRIBUTION DIAGNOSTICS
========================================================================

  [TARGET]
    Global mean/std:      -0.0012 / 0.0623
    L2 norm (mean±std):   1.0021 ± 0.0034
    Effective dim:        142.3
    Cov condition number:  1247.5

  [ADAPTED]
    Global mean/std:      -0.0008 / 0.0618
    L2 norm (mean±std):   0.9987 ± 0.0041
    Effective dim:        138.7
    Cov condition number:  1389.2

  [ALIGNMENT: adapted → target]
    MSE:                  0.001234
    Cosine sim (mean±std): 0.9823 ± 0.0156
    Mean diff norm:       0.0234
    Std diff norm:        0.0187
========================================================================
```

What to look for:
- **L2 norm**: adapted and target should have similar mean and std.
- **Cosine similarity**: should be > 0.95 for good alignment.
- **Effective dim**: should be in a similar range (not collapsing).
- **Cov condition number**: should not be orders of magnitude different.

Embedding `.npy` files are saved for external t-SNE/UMAP visualisation.

### Step 5: Register Custom Encoders

For encoders beyond the built-in ECAPA/ResNet:

```python
# In your script, before building the model:
from finetune.registry import EncoderRegistry

def build_my_encoder(**kwargs):
    model = MyCustomEncoder(...)
    model.nOut = 768  # set output dim
    return model

EncoderRegistry.register(
    name="MyEncoder",
    factory=build_my_encoder,
    default_nOut=768,
    description="My custom speech encoder"
)

# Then in your config:
# ft_new_encoder: MyEncoder
# ft_new_encoder_weights: /path/to/weights.pt
```

---

## Configuration Reference

### Adapter Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ft_adapter_type` | `mlp` | Architecture: `linear`, `mlp`, or `procrustes` |
| `ft_adapter_num_layers` | `2` | MLP layers (2–3 recommended) |
| `ft_adapter_hidden_dim` | auto | Hidden dim (default: `max(src,tgt)*2`) |
| `ft_adapter_dropout` | `0.0` | Dropout rate |
| `ft_adapter_spectral_norm` | `False` | Spectral norm on linear layers |
| `ft_adapter_learnable_scale` | `True` | Per-dim learnable scale+shift |
| `ft_adapter_activation` | `silu` | Activation: `silu`, `relu`, `gelu` |

### Warmup Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ft_warmup_epochs` | `30` | Number of warmup epochs |
| `ft_warmup_lr` | `1e-3` | Learning rate |
| `ft_warmup_w_mse` | `1.0` | MSE loss weight |
| `ft_warmup_w_cos` | `0.5` | Cosine loss weight |
| `ft_warmup_w_mmd` | `0.1` | MMD loss weight |
| `ft_warmup_w_moment` | `0.1` | Moment matching weight |
| `ft_warmup_diag_interval` | `5` | Diagnostics interval (epochs) |

### Finetune Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ft_finetune_epochs` | `60` | Number of finetuning epochs |
| `ft_finetune_lr` | `5e-4` | Learning rate |

All original SEED diffusion parameters (`predict_type`, `self_cond`, `normalize_type`, etc.) are inherited and should generally be kept at their original values.

---

## Design Decisions and Rationale

**Why MLP adapter over linear?** A linear projection matches first-order statistics but cannot reparameterise non-linear manifold geometry. Speaker embeddings from different encoders trained with different losses (AAM-Softmax vs. contrastive) have different covariance structures and cluster geometries. A 2-layer MLP with residual connection provides enough capacity for non-linear warping while remaining lightweight.

**Why combined warmup loss?** MSE alone treats all dimensions equally and is sensitive to scale. Adding cosine similarity aligns direction on the hypersphere (critical since SEED L2-normalises embeddings during sampling). MMD and moment matching provide distributional regularisation to prevent the adapter from producing out-of-distribution inputs to SEED.

**Why two stages instead of end-to-end?** SEED's diffusion network has never seen embeddings from your new encoder. If you finetune end-to-end from scratch, the diffusion network receives random-looking inputs in early training, making gradient signals noisy and training unstable. The warmup stage provides a "warm start" that puts adapted embeddings within SEED's expected distribution, making the subsequent finetuning stable and efficient. This follows the same principle as the Embedded Representation Warmup (ERW) methodology from the image diffusion literature.

**Why Procrustes initialisation?** When two speaker encoders have the same embedding dimension, their spaces are often related by a near-orthogonal rotation (both are trained to spread speakers on a hypersphere). The Procrustes solution gives the optimal rotation matrix analytically, providing an excellent initialisation that often converges in a few epochs.