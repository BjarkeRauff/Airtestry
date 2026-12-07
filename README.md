# Airtestry — Local 3D Art AI Studio

**Airtestry** (`v0.1.03`) is a standalone, offline-first PySide6 desktop AI studio built for 3D artists, lookdev artists, and technical animators. Designed to run locally on **8 GB VRAM consumer GPUs** (such as an NVIDIA RTX 5060), it unifies concept generation, image editing, upscaling, video generation, 3D mesh & PBR material creation, quad auto-retopology, automatic character rigging, text-to-animation, and single-video motion capture in one native dark studio interface.

---

## Demo

https://github.com/user-attachments/assets/cac22eb5-73a6-450d-9ec2-1f971f6c19f0

---

## Workspaces

Airtestry organizes its pipeline into **10 modular tabs** with one-click cross-tab routing (**Send to →** for images, video, and 3D meshes):

| Tab | Workflow | Powered By | Key Highlights |
| :--- | :--- | :--- | :--- |
| **Models** | Local Weight Manager | Built-in Catalog + HF Sign In | Green/red install badges, disk usage, per-file checklists, built-in **Hugging Face Sign In** for gated repos, **Quick Download** (`hf_xet`), and **Import** for manual weights. |
| **Image Gen** | Text-to-Image Concepting | FLUX.3 Klein (NVFP4), SDXL Turbo | Fast 4-step concept generation with **Resolution** presets (`512²` – `1024²`, `16:9`, `9:16`), **Seed** control (`Random` / fixed / `Reuse Last`), and Send-to routing. |
| **Image Edit** | Multi-Reference Editing | FLUX.3 Klein, SDXL Turbo Img2Img | Multi-reference image conditioning, interactive **A/B split compare**, and iterative self-send. |
| **Image Upscale** | Detail Enhancement | 4x-UltraSharp, Kandinsky ImageSR 2.0 (GGUF) | Crisp 2×/4×/8× texture & concept upscaling with `channels_last` CUDA acceleration and live A/B before/after inspection. |
| **Video Gen** | Image / Text → Video | Wan 2.2 TI2V-5B (Diffusers) | 8 GB VRAM-safe block/leaf offloading + tiled `bf16` 3D VAE, preset & custom frame counts, native H.264 MP4 playback/export, and **Send to Mocap**. |
| **3D Gen** | 360° Assets, Depth & PBR | TRELLIS.2 (+ optional UltraTex 2K PBR), MoGe-2, Ubisoft CHORD v1 | Real-time OpenGL PBR viewport with **HDRI IBL**, **PCF shadows**, **POM**, **Auto-Smooth normals**, selectable **TRELLIS.2 Mesh Extraction** (`Watertight`, `Single-Wall Exterior`, `Watertight + Interior/Pinhole Cull` with `128³–256³` grid), automatic floor-grounding (`Y-min = 0`), **Send 3D Mesh To → Retopo / UniRig**, and **`.glb` / `.fbx` / `.obj` / `.ply`** export. |
| **Retopo** | Quad Auto-Retopology & UV Bake | Instant Meshes, Fast QEM, PyMeshLab, `xatlas` | Pure Quads & Quad-Dominant remeshing with custom target face count (`200 – 2,000,000`), watertight Poisson pre-remesh + fast hole closing, **`xatlas`** UV unwrap, vectorized barycentric PBR texture transfer (`2048×2048`), pure-quad wireframe preview, **Send to UniRig**, and native quad **`.obj` / `.fbx` / `.glb`** export. |
| **UniRig** | Auto Character Rigging | VAST-AI UniRig (Skeleton + Skinning) | Automatic 3D skeleton & skinning weight prediction on 8 GB VRAM (with pure-PyTorch Windows/Linux/Blackwell shims), X-Ray Rig / Mesh+Rig / Rig Only views, live LBS **Test Pose** slider, humanoid auto-detection with 30 FPS Kimodo idle preview, and on-demand skinned **`.glb` / `.fbx`** export. |
| **Animation** | Text-to-3D Animation | NVIDIA Kimodo (SOMA-77) + CPU Llama-3-8B | Prompt-driven 3D humanoid motion with real-time 3D character/skeleton playback and **`.fbx` / `.bvh` / `.npz`** export. |
| **Mocap** | Video-to-3D Motion Capture | ExMR (Full Body + Feet + HaMeR Hands) | Single-person, selected-people, or multi-person tracking, static & moving camera (SimpleVO), interactive **Foot Locking** with floor rings & contact bars, 3D character playback, and **`.fbx` / `.bvh` / `.npz`** export. |

---

## Studio Viewport & UX Features

- **Native GPU 3D PBR Viewport:** GGX PBR shading, equirectangular `.hdr`/`.exr`/image HDRI lighting (`assets/hdris/`) with rotatable blurred skybox, real-time `1024×1024` soft PCF shadow mapping + ground contact shadow + height-map parallax self-shadowing, Blender-style Auto-Smooth vertex normals, pure-quad wireframe & dynamic floor grid.
- **Customizable Workspaces & Temp Cleanup (`⚙ Settings`):** Reorder or hide workspace tabs, reset defaults, scan & clean temporary Airtestry staging files, and optionally auto-clean temp files on exit.
- **Custom Preview Assets:** Drop your own `.hdr` environments into `assets/hdris/` and custom shader-ball / production meshes (`.glb`, `.obj`, `.ply`, `.stl`) into `assets/preview_meshes/`.
- **Global Cancellation:** Click **Cancel (Esc)** in the bottom status bar or press **`Esc`** anywhere in the app to cleanly stop any running generation, subprocess, or download.
- **Zero-Clutter On-Demand Saving:** Intermediate outputs are staged in OS temp directories; files are only written to disk when you explicitly click Export / Save.
- **Automatic VRAM Management:** Switching workspaces and starting a new job automatically unloads GPU weights held by other tabs to stay comfortably within 8 GB VRAM.

---

## System Requirements

> **GPU Note:** AI inference requires an **NVIDIA CUDA GPU**. AMD (Windows DirectML) and Apple Silicon (`mps`) are not currently supported for AI backends (only the OpenGL 3D viewports/UI run on non-NVIDIA GPUs). An **RTX 50-series (Blackwell)** GPU is required for **FLUX.3 Klein NVFP4**; RTX 30/40-series GPUs can use SDXL Turbo and all other workspaces.

| Component | Minimum | Recommended |
| :--- | :--- | :--- |
| **OS** | Windows 10 / 11 or Linux (64-bit) | Windows 11 or Ubuntu 22.04+ (64-bit) |
| **GPU** | NVIDIA RTX 3060 / 4060 (**8 GB VRAM**, CUDA 12.1+) | NVIDIA RTX 5060+ (**8–16+ GB VRAM**, CUDA 12.8+, Blackwell for NVFP4) |
| **System RAM** | **16 GB** (Image, 3D, Retopo, UniRig, CHORD, MoGe-2) | **32 GB+** (recommended for Wan 2.2 Video Gen, UltraTex, & CPU Llama-3-8B in Animation) |
| **Storage** | **15 GB** free SSD space (core models) | **80–140 GB** free NVMe SSD (if installing all models across all 10 workspaces) |
| **Python** | Python 3.11+ | Python 3.11.9 or 3.12 |

---

## Quick Start

### Windows

1. **Create a virtual environment:**
   ```powershell
   python -m venv .venv
   ```

2. **Install PyTorch (CUDA) and pure-PyPI dependencies:**
   ```powershell
   .\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
   *(Using `.\.venv\Scripts\python.exe` directly avoids PowerShell `Activate.ps1` execution policy restrictions.)*

3. **Launch Airtestry:**
   - Double-click **`Airtestry.bat`**, or run:
   ```powershell
   .\.venv\Scripts\python.exe main.py
   ```

### Linux (Ubuntu / Debian / Fedora / Arch)

1. **Ensure system OpenGL/Qt runtime libraries are installed (Ubuntu/Debian):**
   ```bash
   sudo apt install -y libgl1 libegl1 libxkbcommon0 libdbus-1-3 libxcb-cursor0
   ```

2. **Create a virtual environment & install dependencies:**
   ```bash
   python3 -m venv .venv
   .venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
   .venv/bin/python -m pip install -r requirements.txt
   ```

3. **Launch Airtestry:**
   ```bash
   chmod +x airtestry.sh
   ./airtestry.sh
   ```

### Install AI Models
- Open the **Models** tab inside Airtestry.
- Click **HF Sign In** (optional) to authenticate with Hugging Face for gated models.
- Use **Quick Download** for automated downloads, or **Manual Download ↗** + **Import...** for local files.
- All weights are stored locally under `models/_<category>/` and are excluded from Git via `.gitignore`.

---

## Project Structure

```text
Airtestry/
├── main.py                      # Application entry point
├── Airtestry.bat                # Windows launcher
├── airtestry.sh                 # Linux/macOS launcher
├── requirements.txt             # Pure-PyPI Python dependencies
├── airtestry/
│   ├── app.py                   # Bootstrap, CUDA/TF32 flags & native icon setup
│   ├── theme/                   # Dark studio QSS theme, palette & icons
│   ├── core/                    # Paths, settings, model catalog, workspace registry, cancellation, Binary FBX 7.4 exporter
│   ├── ui/                      # MainWindow, Settings dialog, 3D PBR Viewport, Skeleton/Rig Viewports, Image & A/B Viewers
│   ├── backends/                # Modular AI backends (imagediffusion, imageupscale, videogen, geometry, retopo, rigging, animation, mocap)
│   └── workspaces/              # Self-contained PySide6 workspace tabs & background workers
├── assets/
│   ├── animations/              # Built-in Kimodo idle clip for UniRig humanoid preview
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
- **3D Meshes, Retopo & PBR Materials:** `.glb`, **`.fbx` (Binary 7.4 with embedded & sidecar PBR PNG maps)**, `.obj` (native 4-vertex quads from Retopo), `.ply`, plus individual PBR texture maps (`basecolor`, `normal`, `roughness`, `metalness`, `height`)
- **Rigged Characters (UniRig):** Skinned **`.glb` (glTF 2.0)** and **`.fbx`**
- **Animation & Mocap:** **`.fbx` (Binary 7.4 animated skeleton)**, `.bvh`, `.npz` (AMASS / Kimodo)

---

## Credits

Created by **Bjarke Rauff** — [github.com/BjarkeRauff/Airtestry](https://github.com/BjarkeRauff/Airtestry)
