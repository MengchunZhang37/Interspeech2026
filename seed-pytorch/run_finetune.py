#!/usr/bin/python
# -*- coding: utf-8 -*-
"""
run_finetune.py — Main entry point for the SEED finetuning pipeline.

Usage:
    # Stage 1: Adapter warmup only
    python run_finetune.py --config configs/finetune_template.yaml --stage warmup

    # Stage 2: SEED finetuning (loads adapter from warmup)
    python run_finetune.py --config configs/finetune_template.yaml --stage finetune \
        --adapter_weights exps/finetune/warmup/adapter_warmup_best.pt

    # Both stages sequentially
    python run_finetune.py --config configs/finetune_template.yaml --stage both

    # Evaluation only
    python run_finetune.py --config configs/finetune_template.yaml --stage eval \
        --checkpoint exps/finetune/finetune/checkpoint_final.pt
"""

import sys
import os
import argparse
import yaml
import random
import warnings
import datetime
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from task import WrappedModel
from DatasetLoader import train_dataset_loader, worker_init_fn

from finetune.finetune_task import FinetuneTaskModel
from finetune.finetune_trainer import FinetuneTrainer

warnings.simplefilter("ignore")

# ======================================================================
# Argument parser
# ======================================================================

parser = argparse.ArgumentParser(
    description="SEED Finetuning Pipeline: Encoder → Adapter → SEED"
)

# --- Finetuning stage control ---
parser.add_argument("--stage", type=str, default="both",
                    choices=["warmup", "finetune", "both", "eval"],
                    help="Which stage(s) to run")
parser.add_argument("--config", type=str, required=True,
                    help="Config YAML file")

# --- New encoder ---
parser.add_argument("--ft_new_encoder", type=str, default="ECAPA_TDNN",
                    help="Name of the new encoder to finetune with")
parser.add_argument("--ft_new_encoder_weights", type=str, default=None,
                    help="Pretrained weights for the new encoder")
parser.add_argument("--ft_new_encoder_C", type=int, default=1024,
                    help="Channel size for new encoder (if applicable)")
parser.add_argument("--ft_new_encoder_nOut", type=int, default=256,
                    help="Output embedding dim of new encoder")
parser.add_argument("--ft_new_encoder_type", type=str, default="ECA",
                    help="Encoder type for new encoder (if applicable)")
parser.add_argument("--ft_new_encoder_n_mels", type=int, default=None,
                    help="n_mels for new encoder (None = use same as reference)")

# --- Adapter ---
parser.add_argument("--ft_adapter_type", type=str, default="mlp",
                    choices=["linear", "mlp", "procrustes"],
                    help="Adapter architecture type")
parser.add_argument("--ft_adapter_hidden_dim", type=int, default=None,
                    help="Hidden dim for MLP adapter")
parser.add_argument("--ft_adapter_num_layers", type=int, default=2,
                    help="Number of layers for MLP adapter")
parser.add_argument("--ft_adapter_dropout", type=float, default=0.0)
parser.add_argument("--ft_adapter_spectral_norm", action="store_true")
parser.add_argument("--ft_adapter_learnable_scale", type=bool, default=True)
parser.add_argument("--ft_adapter_activation", type=str, default="silu")

# --- Warmup ---
parser.add_argument("--ft_warmup_epochs", type=int, default=30,
                    help="Number of warmup epochs")
parser.add_argument("--ft_warmup_lr", type=float, default=1e-3,
                    help="Learning rate for warmup")
parser.add_argument("--ft_warmup_optimizer", type=str, default="adam")
parser.add_argument("--ft_warmup_scheduler", type=str, default="steplr")
parser.add_argument("--ft_warmup_w_mse", type=float, default=1.0)
parser.add_argument("--ft_warmup_w_cos", type=float, default=0.5)
parser.add_argument("--ft_warmup_w_mmd", type=float, default=0.1)
parser.add_argument("--ft_warmup_w_moment", type=float, default=0.1)
parser.add_argument("--ft_warmup_diag_interval", type=int, default=5,
                    help="Run diagnostics every N warmup epochs")

# --- Finetune ---
parser.add_argument("--ft_finetune_epochs", type=int, default=60,
                    help="Number of finetuning epochs")
parser.add_argument("--ft_finetune_lr", type=float, default=5e-4,
                    help="Learning rate for finetuning")

# --- Load / save ---
parser.add_argument("--adapter_weights", type=str, default=None,
                    help="Path to pretrained adapter weights (for finetune/eval stage)")
parser.add_argument("--checkpoint", type=str, default=None,
                    help="Path to full checkpoint (for eval/resume)")
parser.add_argument("--pretrained_diffusion_model", type=str, default="",
                    help="Pretrained SEED diffusion model weights")
parser.add_argument("--pretrained_backbone_model", type=str, default="",
                    help="Pretrained backbone (reference encoder) weights")
parser.add_argument("--save_path", type=str, default="exps/finetune",
                    help="Base save directory")

# --- Original SEED args (inherited) ---
parser.add_argument("--backbone", type=str, default="ECAPA_TDNN",
                    help="Reference encoder (SEED's original backbone)")
parser.add_argument("--n_mels", type=int, default=80)
parser.add_argument("--log_input", type=bool, default=True)
parser.add_argument("--encoder_type", type=str, default="ECA")
parser.add_argument("--C", type=int, default=1024)
parser.add_argument("--nOut", type=int, default=256)

parser.add_argument("--max_frames", type=int, default=200)
parser.add_argument("--eval_frames", type=int, default=400)
parser.add_argument("--num_eval", type=int, default=10)
parser.add_argument("--batch_size", type=int, default=200)
parser.add_argument("--nDataLoaderThread", type=int, default=8)
parser.add_argument("--augment", type=bool, default=True)
parser.add_argument("--augment-8k", type=bool, default=False)
parser.add_argument("--specaug", action="store_true")
parser.add_argument("--seed", type=int, default=random.randint(0, 10**4))

parser.add_argument("--max_epoch", type=int, default=300)
parser.add_argument("--test_interval", type=int, default=1)
parser.add_argument("--optimizer", type=str, default="adamW")
parser.add_argument("--scheduler", type=str, default="steplr")
parser.add_argument("--lr", type=float, default=5e-4)
parser.add_argument("--weight_decay", type=float, default=5e-5)
parser.add_argument("--grad_clip", type=float, default=9999)
parser.add_argument("--grad_clip_type", type=float, default=2.0)
parser.add_argument("--lr_decay", type=float, default=0.97)
parser.add_argument("--lr_decay_interval", type=int, default=1)
parser.add_argument("--lr_decay_start", type=int, default=0)

# Diffusion
parser.add_argument("--train_diffusion", type=bool, default=True)
parser.add_argument("--diffusion_network", type=str, default="rdm_mlp")
parser.add_argument("--diffusion_num_layers", type=int, default=3)
parser.add_argument("--diffusion_pipeline", type=str, default="ddpm")
parser.add_argument("--train_timesteps", type=int, default=1000)
parser.add_argument("--sample_timesteps", type=int, default=50)
parser.add_argument("--conditional_diffusion", type=bool, default=False)
parser.add_argument("--loss_type", type=str, default="l1")
parser.add_argument("--predict_type", type=str, default="sample")
parser.add_argument("--self_cond", type=bool, default=True)
parser.add_argument("--training_clamp_norm", type=bool, default=False)
parser.add_argument("--init_x0_scale", type=bool, default=False)
parser.add_argument("--sampling_clamp_norm", type=bool, default=False)
parser.add_argument("--sampling_final_norm", type=bool, default=False)
parser.add_argument("--normalize_type", type=str, default="l2")
parser.add_argument("--clamp_scale", type=float, default=None)
parser.add_argument("--use_ddim", type=bool, default=False)
parser.add_argument("--feature_ensemble", type=bool, default=False)
parser.add_argument("--ema", type=float, default=0)

# Evaluation
parser.add_argument("--dcf_p_target", type=float, default=0.05)
parser.add_argument("--dcf_c_miss", type=float, default=1)
parser.add_argument("--dcf_c_fa", type=float, default=1)

# Data paths
parser.add_argument("--train_list", type=str, default="datasets/manifests/train_list.txt")
parser.add_argument("--test_list", type=str, default="datasets/manifests/vox1-O.txt")
parser.add_argument("--extra_test_list", type=str, default="")
parser.add_argument("--train_path", type=str, default=None)
parser.add_argument("--test_path", type=str, default=None)
parser.add_argument("--musan_path", type=str, default="datasets/musan")
parser.add_argument("--rir_path", type=str, default="datasets/simulated_rirs")

# Misc
parser.add_argument("--mixedprec", action="store_true")
parser.add_argument("--distributed", action="store_true")
parser.add_argument("--port", type=str, default="8889")
parser.add_argument("--gpu", type=int, default=0)
parser.add_argument("--eval", action="store_true")
parser.add_argument("--wandb", action="store_true")
parser.add_argument("--project", type=str, default="SEED-Finetune")
parser.add_argument("--entity", type=str, default="seed_finetune")
parser.add_argument("--group", type=str, default="finetune")
parser.add_argument("--name", type=str, default="default")
parser.add_argument("--max_seg_per_spk", type=int, default=1500)

args = parser.parse_args()


# ======================================================================
# Parse YAML config
# ======================================================================

def find_option_type(key, parser):
    for opt in parser._get_optional_actions():
        if ("--" + key) in opt.option_strings:
            return opt.type
    raise ValueError(f"Unknown key: {key}")


if args.config is not None:
    with open(args.config, "r") as f:
        yml_config = yaml.load(f, Loader=yaml.FullLoader)
    for k, v in yml_config.items():
        if k in args.__dict__:
            typ = find_option_type(k, parser)
            if typ is not None:
                args.__dict__[k] = typ(v)
            else:
                args.__dict__[k] = v
        else:
            # Store unknown keys as attributes (for ft_* params)
            args.__dict__[k] = v


# ======================================================================
# Main worker
# ======================================================================

def main_worker(gpu, ngpus_per_node, args):
    # Seed everything
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    args.gpu = gpu

    # Set ft_mode based on stage
    if args.stage == "eval":
        args.ft_mode = "eval"
    elif args.stage == "warmup":
        args.ft_mode = "warmup"
    elif args.stage in ("finetune", "both"):
        args.ft_mode = "warmup" if args.stage == "both" else "finetune"

    # Build model
    task = FinetuneTaskModel(args)

    if args.distributed:
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = args.port
        dist.init_process_group(backend="nccl", world_size=ngpus_per_node, rank=gpu)
        torch.cuda.set_device(gpu)
        task.cuda(gpu)
        task = torch.nn.parallel.DistributedDataParallel(
            task, device_ids=[gpu], find_unused_parameters=True
        )
    else:
        task = WrappedModel(task).cuda(gpu)

    # Build trainer
    trainer = FinetuneTrainer(task, args)

    # Load pretrained SEED diffusion weights
    if args.pretrained_diffusion_model and args.stage in ("finetune", "both", "eval"):
        trainer.load_seed_diffusion_weights(args.pretrained_diffusion_model)

    # Load adapter weights if provided
    if args.adapter_weights:
        trainer.load_adapter_weights(args.adapter_weights)

    # Load full checkpoint if provided
    if args.checkpoint:
        trainer.load_checkpoint(args.checkpoint)

    # Init wandb
    if gpu == 0 and args.wandb:
        import wandb
        wandb.init(project=args.project, entity=args.entity,
                   group=args.group, name=args.name, config=vars(args))
        logger = wandb
    else:
        logger = None

    # Print summary
    if gpu == 0:
        total_params = sum(p.numel() for p in task.module.parameters())
        trainable = sum(p.numel() for p in task.module.parameters() if p.requires_grad)
        frozen = total_params - trainable
        print(f"\nTotal params:     {total_params / 1e6:.2f}M")
        print(f"Trainable params: {trainable / 1e6:.2f}M")
        print(f"Frozen params:    {frozen / 1e6:.2f}M")

    # ----- Evaluation only -----
    if args.stage == "eval" or args.eval:
        test_lists = [args.test_list]
        if args.extra_test_list:
            test_lists.append(args.extra_test_list)
        for tl in test_lists:
            test_name = os.path.splitext(os.path.basename(tl))[0]
            eer, mindcf, threshold = trainer.evaluate(
                test_list=tl, test_path=args.test_path,
            )
            print(f"  [{test_name}] EER: {eer:.4f}%  MinDCF: {mindcf:.5f}")
        return

    # ----- Build data loader -----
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

    warmup_dir = os.path.join(args.save_path, "warmup")
    finetune_dir = os.path.join(args.save_path, "finetune")

    # ----- Stage 1: Warmup -----
    if args.stage in ("warmup", "both"):
        trainer.run_warmup(
            train_loader=train_loader,
            num_epochs=args.ft_warmup_epochs,
            lr=args.ft_warmup_lr,
            diag_interval=args.ft_warmup_diag_interval,
            save_dir=warmup_dir,
        )

    # ----- Stage 2: Finetune -----
    if args.stage in ("finetune", "both"):
        # If running both stages, load warmup adapter and switch mode
        if args.stage == "both":
            adapter_path = os.path.join(warmup_dir, "adapter_warmup_best.pt")
            if os.path.exists(adapter_path):
                trainer.load_adapter_weights(adapter_path)
            task.module.set_mode("finetune")

            # Need to reload SEED diffusion weights for finetune
            if args.pretrained_diffusion_model:
                trainer.load_seed_diffusion_weights(args.pretrained_diffusion_model)

        test_lists = [args.test_list]
        if args.extra_test_list:
            test_lists.append(args.extra_test_list)

        trainer.run_finetune(
            train_loader=train_loader,
            test_lists=test_lists,
            num_epochs=args.ft_finetune_epochs,
            lr=args.ft_finetune_lr,
            test_interval=args.test_interval,
            save_dir=finetune_dir,
            logger=logger,
        )

    if gpu == 0 and args.wandb:
        import wandb
        wandb.finish()


# ======================================================================
# Entry point
# ======================================================================

def main():
    os.makedirs(args.save_path, exist_ok=True)

    n_gpus = torch.cuda.device_count()
    print(f"Python: {sys.version}")
    print(f"PyTorch: {torch.__version__}")
    print(f"GPUs: {n_gpus}")
    print(f"Save path: {args.save_path}")
    print(f"Stage: {args.stage}")

    if args.distributed:
        mp.spawn(main_worker, nprocs=n_gpus, args=(n_gpus, args))
    else:
        main_worker(0, None, args)


if __name__ == "__main__":
    main()
