"""
Encoder registry for the SEED finetuning framework.

Provides a unified interface for loading pretrained speaker/audio encoders.
Supports the two built-in SEED encoders (ECAPA-TDNN, ResNetSE34V2) plus
arbitrary user-defined encoders via the register() API.
"""

from __future__ import annotations

import importlib
from typing import Callable, Optional

import torch
import torch.nn as nn


class EncoderRegistry:
    """
    Registry mapping encoder names → (constructor, default_config) pairs.

    Built-in encoders:
        - 'ECAPA_TDNN':    models.speakernet.ECAPA_TDNN.MainModel
        - 'ResNetSE34V2':  models.speakernet.ResNetSE34V2.MainModel

    Usage:
        # Built-in
        encoder = EncoderRegistry.load("ECAPA_TDNN", pretrained="path.model", C=1024, nOut=256)

        # Custom
        EncoderRegistry.register("WavLM", my_wavlm_factory, default_nOut=768)
        encoder = EncoderRegistry.load("WavLM", pretrained="wavlm.pt")
    """

    _registry: dict[str, dict] = {}

    @classmethod
    def register(
        cls,
        name: str,
        factory: Callable[..., nn.Module],
        default_nOut: int = 256,
        description: str = "",
    ):
        """Register a custom encoder.

        Args:
            name: Unique encoder name.
            factory: Callable(**kwargs) → nn.Module with a `.nOut` attribute or
                     returning (model, nOut) tuple.
            default_nOut: Fallback output dimension if model lacks `.nOut`.
            description: Human-readable description.
        """
        cls._registry[name] = {
            "factory": factory,
            "default_nOut": default_nOut,
            "description": description,
        }

    @classmethod
    def load(
        cls,
        name: str,
        pretrained: Optional[str] = None,
        freeze: bool = True,
        device: str = "cpu",
        **kwargs,
    ) -> tuple[nn.Module, int]:
        """
        Instantiate and optionally load weights for a registered encoder.

        Returns:
            (model, embedding_dim) tuple
        """
        # Try built-in SEED speakernet models first
        builtin_names = ["ECAPA_TDNN", "ResNetSE34V2"]
        if name in builtin_names:
            return cls._load_seed_builtin(name, pretrained, freeze, device, **kwargs)

        # Then try custom registry
        if name in cls._registry:
            entry = cls._registry[name]
            model = entry["factory"](**kwargs)
            nOut = getattr(model, "nOut", entry["default_nOut"])
        else:
            raise KeyError(
                f"Unknown encoder '{name}'. "
                f"Built-in: {builtin_names}. "
                f"Registered: {list(cls._registry.keys())}. "
                f"Use EncoderRegistry.register() to add custom encoders."
            )

        if pretrained:
            state_dict = torch.load(pretrained, map_location=device)
            incompatible = model.load_state_dict(state_dict, strict=False)
            if incompatible.missing_keys:
                print(f"[EncoderRegistry] Missing keys: {incompatible.missing_keys[:5]}...")
            if incompatible.unexpected_keys:
                print(f"[EncoderRegistry] Unexpected keys: {incompatible.unexpected_keys[:5]}...")
            print(f"[EncoderRegistry] Loaded weights for '{name}' from {pretrained}")

        if freeze:
            for param in model.parameters():
                param.requires_grad = False
            model.eval()
            print(f"[EncoderRegistry] Encoder '{name}' frozen ({sum(p.numel() for p in model.parameters())/1e6:.2f}M params)")

        return model, nOut

    @classmethod
    def _load_seed_builtin(
        cls,
        name: str,
        pretrained: Optional[str],
        freeze: bool,
        device: str,
        **kwargs,
    ) -> tuple[nn.Module, int]:
        """Load a built-in SEED speakernet model."""
        module = importlib.import_module(f"models.speakernet.{name}")
        model = module.MainModel(**kwargs)
        nOut = model.nOut

        if pretrained:
            state_dict = torch.load(pretrained, map_location=device)
            incompatible = model.load_state_dict(state_dict, strict=False)
            if incompatible.missing_keys:
                print(f"[EncoderRegistry] Missing keys: {incompatible.missing_keys[:5]}...")
            if incompatible.unexpected_keys:
                print(f"[EncoderRegistry] Unexpected keys: {incompatible.unexpected_keys[:5]}...")
            print(f"[EncoderRegistry] Loaded '{name}' from {pretrained}")

        if freeze:
            for param in model.parameters():
                param.requires_grad = False
            model.eval()
            print(f"[EncoderRegistry] Encoder '{name}' frozen ({sum(p.numel() for p in model.parameters())/1e6:.2f}M params)")

        return model, nOut

    @classmethod
    def list_available(cls) -> list[str]:
        builtin = ["ECAPA_TDNN", "ResNetSE34V2"]
        custom = list(cls._registry.keys())
        return builtin + custom
