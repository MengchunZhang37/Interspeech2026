#!/usr/bin/python
# -*- coding: utf-8 -*-
"""
run_sanity_check.py — Sanity check: cross-encoder transfer within SEED.

This script verifies the finetuning framework works correctly by testing
the simplest possible transfer scenario: using SEED trained with one
speaker encoder (e.g., ECAPA-TDNN) but evaluating/finetuning with the
other built-in encoder (e.g., ResNetSE34V2), or vice versa.

This isolates the adapter alignment problem from the semantic gap problem,
because both encoders produce speaker embeddings from the same domain.

Usage:
    # ECAPA-TDNN → (Adapter) → SEED-trained-on-ResNet
    python run_sanity_check.py --config configs/finetune_sanity_ecapa2resnet.yaml

    # ResNet → (Adapter) → SEED-trained-on-ECAPA
    python run_sanity_check.py --config configs/finetune_sanity_resnet2ecapa.yaml

    # Quick mode (fewer epochs, for debugging)
    python run_sanity_check.py --config configs/finetune_sanity_ecapa2resnet.yaml --quick
"""

import sys
import os
import argparse
import yaml
import random
import warnings
import time

import numpy as np
import torch

from task import WrappedModel
from DatasetLoader import train_dataset_loader, worker_init_fn

from finetune.finetune_task import FinetuneTaskModel
from finetune.finetune_trainer import FinetuneTrainer
from finetune.diagnostics import EmbeddingDiagnostics

warnings.simplefilter("ignore")


def parse_args():
    parser = argparse.ArgumentParser(description="SEED Sanity Check: Cross-Encoder Transfer")

    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--quick", action="store_true",
                        help="Quick mode: 5 warmup + 10 finetune epochs")
    parser.add_argument("--warmup_only", action="store_true",
                        help="Only run adapter warmup (skip finetuning)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=int, default=0)

    args = parser.parse_args()

    # Load YAML
    with open(args.config, "r") as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    for k, v in cfg.items():
        setattr(args, k, v)

    # Quick mode overrides
    if args.quick:
        args.ft_warmup_epochs = 5
        args.ft_finetune_epochs = 10
        args.ft_warmup_diag_interval = 2

    # Defaults for missing args
    defaults = {
        "mixedprec": False, "distributed": False, "port": "8890",
        "max_frames": 200, "eval_frames": 400, "num_eval": 10,
        "batch_size": 200, "nDataLoaderThread": 8, "augment": True,
        "augment_8k": False, "specaug": False, "max_seg_per_spk": 1500,
        "optimizer": "adamW", "scheduler": "steplr",
        "weight_decay": 5e-5, "grad_clip": 9999, "grad_clip_type": 2.0,
        "lr_decay": 1, "lr_decay_interval": 1, "lr_decay_start": 0,
        "train_diffusion": True, "diffusion_network": "rdm_mlp",
        "diffusion_num_layers": 3, "diffusion_pipeline": "ddpm",
        "train_timesteps": 1000, "sample_timesteps": 50,
        "conditional_diffusion": False, "loss_type": "l1",
        "predict_type": "sample", "self_cond": True,
        "training_clamp_norm": False, "init_x0_scale": False,
        "sampling_clamp_norm": False, "sampling_final_norm": False,
        "normalize_type": "l2", "clamp_scale": None,
        "use_ddim": False, "feature_ensemble": False, "ema": 0,
        "dcf_p_target": 0.05, "dcf_c_miss": 1, "dcf_c_fa": 1,
        "n_mels": 80, "log_input": True,
        "musan_path": "datasets/musan", "rir_path": "datasets/simulated_rirs",
        "test_interval": 1, "eval": False, "wandb": False,
        "ft_adapter_type": "mlp", "ft_adapter_hidden_dim": None,
        "ft_adapter_num_layers": 2, "ft_adapter_dropout": 0.0,
        "ft_adapter_spectral_norm": False, "ft_adapter_learnable_scale": True,
        "ft_adapter_activation": "silu",
        "ft_warmup_epochs": 30, "ft_warmup_lr": 1e-3,
        "ft_warmup_optimizer": "adam", "ft_warmup_scheduler": "steplr",
        "ft_warmup_w_mse": 1.0, "ft_warmup_w_cos": 0.5,
        "ft_warmup_w_mmd": 0.1, "ft_warmup_w_moment": 0.1,
        "ft_warmup_diag_interval": 5,
        "ft_finetune_epochs": 60, "ft_finetune_lr": 5e-4,
        "lr": 5e-4,
    }
    for k, v in defaults.items():
        if not hasattr(args, k):
            setattr(args, k, v)

    return args


def run_sanity_check(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    save_path = getattr(args, "save_path", "exps/sanity_check")
    os.makedirs(save_path, exist_ok=True)
    warmup_dir = os.path.join(save_path, "warmup")
    finetune_dir = os.path.join(save_path, "finetune")

    print("\n" + "=" * 72)
    print("  SEED FINETUNING — SANITY CHECK")
    print("=" * 72)
    print(f"  New encoder:        {args.ft_new_encoder}")
    print(f"  Reference encoder:  {args.backbone}")
    print(f"  Adapter type:       {args.ft_adapter_type}")
    print(f"  SEED diffusion:     {args.pretrained_diffusion_model}")
    print(f"  Save path:          {save_path}")
    print("=" * 72)

    # ---- Step 1: Baseline eval (original SEED, no adapter) ----
    print("\n\n>>> STEP 0: Baseline evaluation (original SEED pipeline)")
    print("    This uses the ORIGINAL encoder + SEED diffusion (no adapter).")
    print("    Results here are the target to match/exceed.\n")

    # We'll run baseline eval using the original task.py infrastructure
    # This is informational only — the user can compare manually.
    print("    [INFO] Run the original SEED eval command for baseline comparison:")
    print(f"    python main.py --eval --config configs/{{original_config}}.yaml \\\n"
          f"        --pretrained_backbone_model {args.pretrained_backbone_model} \\\n"
          f"        --pretrained_diffusion_model {args.pretrained_diffusion_model}")

    # ---- Step 2: Warmup ----
    print("\n\n>>> STEP 1: Adapter Warmup")
    args.ft_mode = "warmup"

    task = FinetuneTaskModel(args)
    task = WrappedModel(task).cuda(args.gpu)
    trainer = FinetuneTrainer(task, args)

    # Build data loader
    train_dataset = train_dataset_loader(**vars(args))
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.nDataLoaderThread,
        shuffle=True,
        pin_memory=False,
        worker_init_fn=worker_init_fn,
        drop_last=True,
    )

    warmup_loss = trainer.run_warmup(
        train_loader=train_loader,
        num_epochs=args.ft_warmup_epochs,
        lr=args.ft_warmup_lr,
        diag_interval=args.ft_warmup_diag_interval,
        save_dir=warmup_dir,
    )

    print(f"\n  [Warmup Complete] Best loss: {warmup_loss:.6f}")

    if args.warmup_only:
        print("\n  --warmup_only flag set. Stopping here.")
        return

    # ---- Step 3: Finetune ----
    print("\n\n>>> STEP 2: SEED Finetuning (Adapter + Diffusion)")

    # Rebuild model in finetune mode
    args.ft_mode = "finetune"
    task = FinetuneTaskModel(args)
    task = WrappedModel(task).cuda(args.gpu)
    trainer = FinetuneTrainer(task, args)

    # Load warmup adapter
    adapter_path = os.path.join(warmup_dir, "adapter_warmup_best.pt")
    if os.path.exists(adapter_path):
        trainer.load_adapter_weights(adapter_path)
    else:
        print(f"  [WARNING] Adapter weights not found at {adapter_path}")

    # Load pretrained SEED diffusion
    if hasattr(args, "pretrained_diffusion_model") and args.pretrained_diffusion_model:
        trainer.load_seed_diffusion_weights(args.pretrained_diffusion_model)

    test_lists = [args.test_list]
    if hasattr(args, "extra_test_list") and args.extra_test_list:
        test_lists.append(args.extra_test_list)

    trainer.run_finetune(
        train_loader=train_loader,
        test_lists=test_lists,
        num_epochs=args.ft_finetune_epochs,
        lr=args.ft_finetune_lr,
        test_interval=args.test_interval,
        save_dir=finetune_dir,
    )

    # ---- Step 4: Final evaluation ----
    print("\n\n>>> STEP 3: Final Evaluation")
    for tl in test_lists:
        test_name = os.path.splitext(os.path.basename(tl))[0]
        eer, mindcf, _ = trainer.evaluate(test_list=tl, test_path=args.test_path)
        if eer is not None:
            print(f"  [{test_name}] EER: {eer:.4f}%  MinDCF: {mindcf:.5f}")

    print("\n" + "=" * 72)
    print("  SANITY CHECK COMPLETE")
    print("  Compare the final EER/MinDCF above with the baseline from Step 0.")
    print("  If the finetuned results are close to or better than baseline,")
    print("  the adapter alignment is working correctly.")
    print("=" * 72 + "\n")


if __name__ == "__main__":
    args = parse_args()
    run_sanity_check(args)
