# 3D Gen Models (`models/_geometry/`)

Airtestry loads 3D reconstruction and 360° asset generation models strictly from local folders inside `models/_geometry/`.

---

## 1. TRELLIS.2 (360° Asset)

- **Repo:** https://huggingface.co/microsoft/TRELLIS.2-4B/tree/main
- **Target Folder:** `models/_geometry/trellis2/`
- **Worker Environment:** `Airtestry/.venv_trellis2/` (isolated `torch 2.8+cu128` + `o_voxel`, `cumesh`, `flex_gemm`, `nvdiffrast`, `nvdiffrec_render`, `trellis2`, `rembg`)

Required files inside `models/_geometry/trellis2/`:
```text
models/_geometry/trellis2/
├── pipeline.json
└── ckpts/
    ├── ss_dec_conv3d_16l8_fp16.{json,safetensors}
    ├── ss_flow_img_dit_1_3B_64_bf16.{json,safetensors}
    ├── shape_dec_next_dc_f16c32_fp16.{json,safetensors}
    ├── shape_enc_next_dc_f16c32_fp16.{json,safetensors}
    ├── slat_flow_img2shape_dit_1_3B_512_bf16.{json,safetensors}
    ├── slat_flow_img2shape_dit_1_3B_1024_bf16.{json,safetensors}
    ├── tex_dec_next_dc_f16c32_fp16.{json,safetensors}
    ├── slat_flow_imgshape2tex_dit_1_3B_512_bf16.{json,safetensors}
    └── slat_flow_imgshape2tex_dit_1_3B_1024_bf16.{json,safetensors}
```

---

## 2. MoGe-2 (Depth / Scene)

- **Repo:** https://huggingface.co/Ruicheng/moge-2-vitl-normal/tree/main
- **Target Folder:** `models/_geometry/moge-2-vitl-normal/`
- **Required File:** `model.pt`

---

## 3. Ubisoft CHORD v1 (Image → PBR)

- **Repo:** https://huggingface.co/Ubisoft/ubisoft-laforge-chord/tree/main (gated)
- **Target Folder:** `models/_geometry/chord/`
- **Required File:** `chord_v1.safetensors` (~3.5 GB)
