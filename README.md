



# Airtestry — Local 3D Art AI Studio

**Airtestry** is a standalone, offline-first PySide6 desktop AI studio built for 3D artists, lookdev artists, and technical animators. Designed to run locally on **8 GB VRAM consumer GPUs** (such as an NVIDIA RTX 5060), it unifies concept generation, image editing, upscaling, video generation, 3D mesh & PBR material creation, text-to-animation, and single-video motion capture in one native dark studio interface.

---

## Demo

<!-- Drag and drop outputs/airtestry_demo_github.mp4 here in GitHub's README editor to embed the native inline video player -->
https://github.com/user-attachments/assets/cac22eb5-73a6-450d-9ec2-1f971f6c19f0
---

## Workspaces

Airtestry organizes its pipeline into **8 modular tabs** with one-click cross-tab routing (**Send to →**):

| Tab | Workflow | Powered By | Key Highlights |
| :--- | :--- | :--- | :--- |
| **Models** | Local Weight Manager | Built-in Catalog | Green/red install badges, disk usage, per-file checklists, **Quick Download** for open models, and **Import** for gated/manual weights. |
| **Image Gen** | Text-to-Image Concepting | FLUX.3 Klein (NVFP4), SDXL Turbo | Fast 4-step local concept generation with seed/step control and Send-to routing. |
| **Image Edit** | Multi-Reference Editing | FLUX.3 Klein, SDXL Turbo Img2Img | Multi-reference image conditioning, interactive **A/B split compare**, and iterative self-send. |
| **Image Upscale** | Detail Enhancement | 4x-UltraSharp, Kandinsky ImageSR 2.0 (GGUF) | Crisp texture & concept upscaling with live A/B before/after inspection. |
| **Video Gen** | Image / Text → Video | Wan 2.2 TI2V-5B (Diffusers) | 8 GB VRAM-safe block/leaf offloading + tiled `bf16` 3D VAE, preset & custom frame counts, native H.264 MP4 playback/export, and **Send to Mocap**. |
| **3D Gen** | 360° Assets, Depth & PBR | TRELLIS.2, MoGe-2, Ubisoft CHORD v1 | Real-time OpenGL PBR viewport with **HDRI IBL**, **blurred skybox**, **PCF shadows**, **Parallax Occlusion Mapping**, **Auto-Smooth normals**, **Edge Flow / Mirror seamless tiling**, `1× / 2× / 4×` UV repeat, custom preview meshes (`assets/preview_meshes/`), and **`.glb` / `.fbx` (+ textures) / `.obj` / `.ply`** export. |
| **Animation** | Text-to-3D Animation | NVIDIA Kimodo (SOMA-77) + CPU Llama-3-8B | Prompt-driven 3D humanoid motion with real-time 3D character/skeleton playback and **`.fbx` / `.bvh` / `.npz`** export. |
| **Mocap** | Video-to-3D Motion Capture | ExMR (Full Body + Feet + HaMeR Hands) | Single-person, selected-people, or multi-person tracking, static & moving camera (SimpleVO), interactive **Foot Locking** with floor rings & contact bars, 3D character playback, and **`.fbx` / `.bvh` / `.npz`** export. |

---

## Studio Viewport & UX Features

- **Native GPU 3D PBR Viewport:** GGX PBR shading, equirectangular `.hdr`/`.exr`/image HDRI lighting (`assets/hdris/`) with rotatable blurred skybox, real-time `1024×1024` soft PCF shadow mapping + ground contact shadow + height-map parallax self-shadowing, Blender-style Auto-Smooth vertex normals, wireframe & 3D grid toggles.
- **Custom Preview Assets:** Drop your own `.hdr` environments into `assets/hdris/` and custom shader-ball / production meshes (`.glb`, `.obj`, `.ply`, `.stl`) into `assets/preview_meshes/`.
- **Global Cancellation:** Click **Cancel (Esc)** in the bottom status bar or press **`Esc`** anywhere in the app to cleanly stop any running generation, subprocess, or download.
- **Zero-Clutter Staging:** Intermediate outputs are staged in OS temp directories and cleaned up automatically; files are only written to `outputs/` when you explicitly export.
- **Automatic VRAM Management:** Switching workspaces and starting a new job automatically unloads GPU weights held by other tabs to stay comfortably within 8 GB VRAM.

---

## System Requirements

> **GPU Note:** AI inference requires an **NVIDIA CUDA GPU**. AMD (Windows DirectML) and Apple Silicon (`mps`) are not currently supported for AI backends (only the OpenGL 3D viewports/UI run on non-NVIDIA GPUs). An **RTX 50-series (Blackwell)** GPU is required for **FLUX.3 Klein NVFP4**; RTX 30/40-series GPUs can use SDXL Turbo and all other workspaces.

| Component | Minimum | Recommended |
| :--- | :--- | :--- |
| **OS** | Windows 10 / 11 or Linux (64-bit) | Windows 11 or Ubuntu 22.04+ (64-bit) |
| **GPU** | NVIDIA RTX 3060 / 4060 (**8 GB VRAM**, CUDA 12.1+) | NVIDIA RTX 5060+ (**8–16+ GB VRAM**, CUDA 12.8+, Blackwell for NVFP4) |
| **System RAM** | **16 GB** (Image, 3D, CHORD, MoGe-2) | **32 GB+** (required for Wan 2.2 Video Gen & CPU Llama-3-8B in Animation) |
| **Storage** | **15 GB** free SSD space (core models) | **80–120 GB** free NVMe SSD (if installing all 18 models across all 8 workspaces) |
| **Python** | Python 3.11 | Python 3.11.9 |

---

## Quick Start

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
   *(Install PyTorch with the CUDA wheel matching your GPU, e.g. `cu128` for Blackwell RTX 50-series.)*

3. **Launch Airtestry:**
   ```powershell
   python main.py
   ```

4. **Install AI Models:**
   - Open the **Models** tab inside Airtestry.
   - Use **Quick Download** for open Hugging Face models, or **Manual Download ↗** + **Import...** for gated models.
   - All weights are stored locally under `models/_<category>/` and are excluded from Git via `.gitignore`.

---

## Project Structure

```text
Airtestry/
├── main.py                      # Application entry point
├── airtestry/
│   ├── app.py                   # Bootstrap & GPU runtime setup
│   ├── theme.py                 # Dark studio QSS theme
│   ├── core/                    # Paths, model catalog, workspace registry, cancellation, Binary FBX 7.4 exporter
│   ├── ui/                      # MainWindow + 3D PBR Viewport, Skeleton/Character Viewport, Image & A/B Viewers
│   ├── backends/                # Modular AI model backends (imagediffusion, imageupscale, videogen, geometry, animation, mocap)
│   └── workspaces/              # Self-contained PySide6 workspace tabs & background workers
├── assets/
│   ├── hdris/                   # Drop custom .hdr / .exr / image HDRIs here
│   ├── preview_meshes/          # Drop custom .glb / .obj / .ply / .stl shader balls here
│   └── characters/              # Optional skinned character meshes for Animation & Mocap
├── models/                      # Local AI model weights (gitignored)
└── outputs/                     # User-exported files (gitignored)
```

---

## Export Formats

- **Images:** `.png`, `.jpg`, `.webp`
- **Video:** `.mp4` (H.264 via PyAV — no external FFmpeg binary required)
- **3D Meshes & Materials:** `.glb`, **`.fbx` (Binary 7.4 with embedded & sidecar PBR PNG maps)**, `.obj`, `.ply`, plus individual PBR texture maps (`basecolor`, `normal`, `roughness`, `metalness`, `height`)
- **Animation & Mocap:** **`.fbx` (Binary 7.4 animated skeleton)**, `.bvh`, `.npz` (AMASS / Kimodo)
