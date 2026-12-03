# Image Diffusion Models (`models/_imagediffusion/`)

Airtestry loads image diffusion models strictly from local folders inside `models/_imagediffusion/`.

---

## FLUX.3 Image Klein (NVFP4) Setup Guide

- **Model Page (accept license first):** https://huggingface.co/black-forest-labs/flux-3-image-klein
- **NVFP4 Variant Folder:** https://huggingface.co/black-forest-labs/flux-3-image-klein/tree/main/variants/nvfp4
- **Target Folder:** `models/_imagediffusion/flux-3-image-klein/`

### Required Files & Folder Structure

The NVFP4 setup uses the ~3.2 GB Blackwell 4-bit quantized transformer checkpoint inside `variants/nvfp4/` alongside the shared `text_encoder/`, `vae/`, and `transformer/config.json`:

```text
models/_imagediffusion/flux-3-image-klein/
├── modular_model_index.json        # Root modular pipeline index (keep)
├── variants/
│   └── nvfp4/
│       └── *.safetensors           # Download the NVFP4 quantized transformer checkpoint here
├── transformer/
│   └── config.json                 # Keep ONLY config.json (no BF16 .safetensors shards needed)
├── text_encoder/
│   ├── config.json                 # Qwen3-VL-4B-Instruct config (keep)
│   ├── model-*.safetensors         # Text encoder shards + model.safetensors.index.json (keep)
│   └── tokenizer/processor JSON & TXT files (keep)
└── vae/
    ├── config.json                 # AutoencoderKLFlux2 config (keep)
    └── diffusion_pytorch_model.safetensors (keep)
```
