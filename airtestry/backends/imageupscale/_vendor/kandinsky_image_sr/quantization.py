"""Load ImageSR transformer weights with the original Diffusers VAE and pipeline config."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from kandinsky_image_sr import KandinskyImageSRBakedTransformer3DModel, KandinskyImageSRPipeline

GGUF_ARCHITECTURE = "kandinsky-imagesr"
GGUF_CONFIG = f"{GGUF_ARCHITECTURE}.transformer_config"


def gguf_config(config) -> str:
    return json.dumps({key: value for key, value in config.items() if not key.startswith("_")}, sort_keys=True)


def _load_gguf_transformer(model: str, weights: Path, device: torch.device):
    import gguf
    from accelerate import init_empty_weights
    from diffusers.models.model_loading_utils import load_gguf_checkpoint
    from diffusers.quantizers.gguf.utils import GGUFLinear, GGUFParameter

    cls = KandinskyImageSRBakedTransformer3DModel
    config = cls.load_config(model, subfolder="transformer")
    reader = gguf.GGUFReader(weights)
    architecture = reader.get_field("general.architecture")
    stored_config = reader.get_field(GGUF_CONFIG)
    if architecture is None or architecture.contents() != GGUF_ARCHITECTURE:
        raise ValueError(f"{weights} is not a Kandinsky ImageSR GGUF file")
    if stored_config is None or stored_config.contents() != gguf_config(config):
        raise ValueError("GGUF transformer config does not match the base ImageSR model")
    del reader

    # RoPE has non-persistent buffers that must be initialized from the config.
    with init_empty_weights(include_buffers=False):
        transformer = cls.from_config(config)
    expected = transformer.state_dict()
    tensors = load_gguf_checkpoint(str(weights), return_tensors=True)
    if tensors.keys() != expected.keys():
        raise ValueError("GGUF tensor names do not match the ImageSR transformer")

    for name, value in tensors.items():
        if isinstance(value, GGUFParameter):
            owner, _, attr = name.rpartition(".")
            original = transformer.get_submodule(owner)
            if attr != "weight" or not isinstance(original, nn.Linear) or value.quant_shape != expected[name].shape:
                raise ValueError(f"GGUF tensor {name!r} does not match a transformer linear layer")
            parent, _, child = owner.rpartition(".")
            replacement = GGUFLinear(
                original.in_features,
                original.out_features,
                bias=original.bias is not None,
                compute_dtype=torch.bfloat16,
                device="meta",
            )
            replacement.requires_grad_(False)
            replacement.weight = value.to(device)
            transformer.get_submodule(parent).set_submodule(child, replacement)
            tensors[name] = replacement.weight
        else:
            keep_fp32 = any(key in name.split(".") for key in cls._keep_in_fp32_modules)
            dtype = torch.float32 if keep_fp32 else torch.bfloat16
            tensors[name] = value.to(device=device, dtype=dtype)
    transformer.load_state_dict(tensors, strict=True, assign=True)
    return transformer.to(device=device).requires_grad_(False).eval()


def load_quantized_pipeline(
    model: str, weights: str | Path, device: str | torch.device = "cuda"
) -> KandinskyImageSRPipeline:
    """Use a local ImageSR GGUF file or TorchAO transformer directory with a base ImageSR bundle."""
    device = torch.device(device)
    weights = Path(weights)
    if weights.is_file() and weights.suffix.lower() == ".gguf":
        transformer = _load_gguf_transformer(model, weights, device)
    elif weights.is_dir():
        if device.type != "cuda" or torch.cuda.get_device_capability(device) < (8, 9):
            raise ValueError("TorchAO FP8 ImageSR requires an NVIDIA GPU with compute capability 8.9 or newer")
        # Diffusers casts during reload. TorchAO needs the normal Tensor subclass
        # dispatch here, even if the caller wraps a whole workflow in inference mode.
        with torch.inference_mode(False), torch.no_grad():
            transformer = KandinskyImageSRBakedTransformer3DModel.from_pretrained(
                weights, dtype=torch.bfloat16, device_map={"": str(device)}, local_files_only=True
            )
        base_config = transformer.load_config(model, subfolder="transformer")
        actual = {key: transformer.config[key] for key in base_config if not key.startswith("_")}
        if gguf_config(base_config) != gguf_config(actual):
            raise ValueError("Quantized transformer config does not match the base ImageSR model")
    else:
        raise ValueError("weights must point to an ImageSR GGUF file or a TorchAO transformer directory")
    pipeline = KandinskyImageSRPipeline.from_pretrained(model, transformer=transformer, dtype=torch.bfloat16)
    pipeline.vae.to(device)
    return pipeline
