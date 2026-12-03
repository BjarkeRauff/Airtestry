# Mocap Models (`models/_mocap/`)

Local weights for single-video 3D motion capture models used by the **Mocap** workspace (ExMR workflow).

## Supported Components

- `exmr/` — **ExMR Core** (`exmr.safetensors`, `config.json`)
- `sapiens2/` — **Sapiens2-1B Pose** (`sapiens2_1b_pose.safetensors`)
- `sam-3d-body/` — **SAM-3D-Body (DINOv3)** (`model.ckpt`, `model_config.yaml`, `assets/mhr_model.pt`)
- `hamer/` — **HaMeR + MANO Hand Encoder** (`hamer.ckpt`, `mano_mean_params.npz`, `MANO_RIGHT.pkl`)
- `smplx/` — **SMPL-X Neutral Body Model** (`SMPLX_NEUTRAL.npz`)
- `yolo/` — **YOLOv8x Person Detector** (`yolov8x.pt`)

Use the **Models** tab inside Airtestry to inspect missing files via **Checklist**, Quick Download open weights, or **Import...** existing weights from disk.
