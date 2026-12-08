"""Central catalog of Airtestry models across workspaces for the Model Manager."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from airtestry.backends.animation.kimodo import KimodoSomaModel
from airtestry.backends.geometry.chord_pbr import ChordPBRModel
from airtestry.backends.geometry.ultratex_baker import (
    ULTRATEX_MODELS_DIR,
    is_ultratex_adapters_downloaded,
    is_ultratex_backbone_downloaded,
    is_ultratex_qwen_downloaded,
)
from airtestry.backends.geometry.moge_v2 import MoGe2Model
from airtestry.backends.geometry.trellis2 import Trellis2Model
from airtestry.backends.imagediffusion.flux3_klein import Flux3ImageKleinModel
from airtestry.backends.imagediffusion.sdxl_turbo import SDXLTurboModel
from airtestry.backends.imageupscale.kandinsky_sr import KandinskyImageSRModel
from airtestry.backends.imageupscale.ultrasharp import UltraSharpUpscaleModel
from airtestry.backends.mocap.exmr import ExMRMocapModel
from airtestry.backends.rigging.unirig import SKELETON_CKPT_REL, SKIN_CKPT_REL, UniRigModel
from airtestry.backends.videogen.wan22_ti2v import Wan22TI2VModel


@dataclass(slots=True)
class ChecklistItem:
    """Single expected file or subfolder inside a model's local directory."""

    rel_path: str
    description: str = ""
    is_dir: bool = False


@dataclass(slots=True)
class ModelCatalogEntry:
    """Metadata describing an installable model for Model Manager."""

    entry_id: str
    workspace_group: str
    display_name: str
    description: str
    repo_id: str
    download_url: str
    local_dir: Path
    gated: bool
    is_installed_fn: Callable[[], bool]
    # If set, Quick Download fetches only these specific files from repo_id;
    # if empty, Quick Download fetches the snapshot (optionally filtered by hf_allow_patterns).
    hf_files: list[str] = field(default_factory=list)
    hf_allow_patterns: list[str] = field(default_factory=list)
    # Import mode: "file" (single weight file) or "folder" (directory of files)
    import_kind: str = "folder"
    # Optional target subfolder inside local_dir when importing a single file
    import_target_subdir: str = ""
    import_file_filter: str = (
        "Model Files (*.safetensors *.ckpt *.pth *.pt *.pkl *.npz *.gguf *.onnx *.json *.yaml *.yml);;All Files (*.*)"
    )
    approx_size: str = ""
    # Required files/folders shown in the Model Manager Checklist popup
    required_files: list[ChecklistItem] = field(default_factory=list)
    checklist_note: str = ""

    def is_installed(self) -> bool:
        try:
            return bool(self.is_installed_fn())
        except Exception:  # noqa: BLE001
            return False

    @property
    def supports_hf_quick_download(self) -> bool:
        """Return True if this entry can be downloaded via Hugging Face Hub."""
        return bool(self.repo_id) and "huggingface.co" in self.download_url.lower()

    def evaluate_checklist(self) -> list[tuple[ChecklistItem, bool, int]]:
        """Check each required file/folder and return (item, exists, size_bytes)."""
        results: list[tuple[ChecklistItem, bool, int]] = []
        for item in self.required_files:
            target = self.local_dir / item.rel_path
            if item.is_dir:
                if target.is_dir():
                    total = 0
                    file_count = 0
                    for child in target.rglob("*"):
                        if child.is_file() and ".cache" not in child.parts and child.name != ".gitignore":
                            file_count += 1
                            try:
                                total += child.stat().st_size
                            except OSError:
                                pass
                    results.append((item, file_count > 0, total))
                else:
                    results.append((item, False, 0))
            else:
                if target.is_file():
                    try:
                        size = target.stat().st_size
                    except OSError:
                        size = 0
                    results.append((item, size > 0, size))
                else:
                    results.append((item, False, 0))
        return results

    def disk_size_bytes(self) -> int:
        if not self.local_dir.is_dir():
            return 0
        total = 0
        for item in self.local_dir.rglob("*"):
            if item.is_file() and ".cache" not in item.parts:
                try:
                    total += item.stat().st_size
                except OSError:
                    pass
        return total


def format_bytes(num_bytes: int) -> str:
    """Format byte count into human-readable KB / MB / GB string."""
    if num_bytes <= 0:
        return "0 B"
    gb = num_bytes / (1024**3)
    if gb >= 1.0:
        return f"{gb:.2f} GB"
    mb = num_bytes / (1024**2)
    if mb >= 1.0:
        return f"{mb:.1f} MB"
    kb = num_bytes / 1024
    return f"{kb:.1f} KB"


def get_model_catalog() -> list[ModelCatalogEntry]:
    """Return all known Airtestry models grouped logically by workspace."""
    flux3 = Flux3ImageKleinModel()
    sdxl_turbo = SDXLTurboModel()
    ultrasharp = UltraSharpUpscaleModel()
    kandinsky = KandinskyImageSRModel()
    trellis2 = Trellis2Model()
    moge2 = MoGe2Model()
    chord_pbr = ChordPBRModel()
    kimodo = KimodoSomaModel()
    exmr = ExMRMocapModel()
    unirig = UniRigModel()
    wan22 = Wan22TI2VModel()

    return [
        ModelCatalogEntry(
            entry_id="flux_3_image_klein",
            workspace_group="Image Gen & Image Edit",
            display_name="FLUX.3 Image Klein (NVFP4)",
            description="Text-to-image and single/multi-reference image editing (NVFP4 Blackwell quantized).",
            repo_id=flux3.repo_id,
            download_url="https://huggingface.co/black-forest-labs/flux-3-image-klein/tree/main",
            local_dir=flux3.local_dir,
            gated=True,
            is_installed_fn=flux3.is_downloaded,
            import_kind="folder",
            approx_size="~13.8 GB",
            required_files=[
                ChecklistItem("modular_model_index.json", "Modular pipeline index"),
                ChecklistItem("transformer", "FLUX.3 transformer weights & config", is_dir=True),
                ChecklistItem("text_encoder", "Text encoder weights & tokenizer", is_dir=True),
                ChecklistItem("vae", "VAE encoder/decoder weights", is_dir=True),
                ChecklistItem("variants", "NVFP4 quantized variant files", is_dir=True),
            ],
            checklist_note="Download the full repository snapshot (including variants/ for NVFP4 Blackwell weights).",
        ),
        ModelCatalogEntry(
            entry_id="sdxl_turbo",
            workspace_group="Image Gen & Image Edit",
            display_name="SDXL Turbo (Fast 4-Step)",
            description="Ultra-fast 4-step text-to-image & single-image Img2Img (FP16 weights).",
            repo_id=sdxl_turbo.repo_id,
            download_url="https://huggingface.co/stabilityai/sdxl-turbo/tree/main",
            local_dir=sdxl_turbo.local_dir,
            gated=False,
            is_installed_fn=sdxl_turbo.is_downloaded,
            hf_allow_patterns=["*.json", "*.txt", "*fp16.safetensors"],
            import_kind="folder",
            approx_size="~6.9 GB",
            required_files=[
                ChecklistItem("model_index.json", "Diffusers pipeline index"),
                ChecklistItem("unet", "UNet FP16 weights & config", is_dir=True),
                ChecklistItem("vae", "VAE FP16 weights & config", is_dir=True),
                ChecklistItem("text_encoder", "CLIP text encoder 1", is_dir=True),
                ChecklistItem("text_encoder_2", "OpenCLIP text encoder 2", is_dir=True),
                ChecklistItem("tokenizer", "Tokenizer 1", is_dir=True),
                ChecklistItem("tokenizer_2", "Tokenizer 2", is_dir=True),
                ChecklistItem("scheduler", "Euler scheduler config", is_dir=True),
            ],
            checklist_note="Only FP16 .safetensors and JSON/TXT config files are needed (FP32 weights are skipped).",
        ),
        ModelCatalogEntry(
            entry_id="4x_ultrasharp",
            workspace_group="Image Upscale",
            display_name="4x-UltraSharp (Fast)",
            description="Fast RRDB super-resolution (2x / 4x / 8x) — great for rapid 3D textures and renders.",
            repo_id=ultrasharp.repo_id,
            download_url="https://huggingface.co/Kim2091/UltraSharp/tree/main",
            local_dir=ultrasharp.local_dir,
            gated=False,
            is_installed_fn=ultrasharp.is_downloaded,
            hf_files=["4x-UltraSharp.pth"],
            import_kind="file",
            import_file_filter="PyTorch Weights (*.pth *.pt *.safetensors);;All Files (*.*)",
            approx_size="~64 MB",
            required_files=[
                ChecklistItem("4x-UltraSharp.pth", "4x-UltraSharp RRDB PyTorch weights (~64 MB)"),
            ],
        ),
        ModelCatalogEntry(
            entry_id="kandinsky_imagesr_2",
            workspace_group="Image Upscale",
            display_name="Kandinsky ImageSR 2.0 (GGUF)",
            description="One-step diffusion super-resolution for generative fine-detail restoration.",
            repo_id=kandinsky.repo_id,
            download_url="https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF/tree/main",
            local_dir=kandinsky.local_dir,
            gated=False,
            is_installed_fn=kandinsky.is_downloaded,
            hf_files=[],
            import_kind="folder",
            approx_size="~4.5 GB",
            required_files=[
                ChecklistItem("model_index.json", "Pipeline config index"),
                ChecklistItem("Kandinsky-ImageSR-2.0-x1-Q8_0.gguf", "Quantized GGUF diffusion weights"),
                ChecklistItem("transformer", "Transformer config", is_dir=True),
                ChecklistItem("vae", "VAE weights & config", is_dir=True),
            ],
        ),
        ModelCatalogEntry(
            entry_id="trellis_2",
            workspace_group="3D Gen",
            display_name="TRELLIS.2 (360° Asset)",
            description="Full 360° watertight 3D mesh & PBR texture generation (512³ / 1024³ / 1536³).",
            repo_id=trellis2.repo_id,
            download_url="https://huggingface.co/microsoft/TRELLIS.2-4B/tree/main",
            local_dir=trellis2.local_dir,
            gated=True,
            is_installed_fn=trellis2.is_downloaded,
            import_kind="folder",
            approx_size="~15 GB",
            required_files=[
                ChecklistItem("pipeline.json", "TRELLIS.2 pipeline definition"),
                ChecklistItem("ckpts", "Flow & shape/texture checkpoints", is_dir=True),
                ChecklistItem("dinov3", "Local DINOv3 image feature encoder", is_dir=True),
                ChecklistItem("rembg", "Local background removal model (u2net.onnx)", is_dir=True),
            ],
            checklist_note=(
                "Includes local dinov3/ and rembg/ subfolders for 100% offline 3D generation. "
                "Also requires the TRELLIS.2 Python worker (.venv_trellis2/ or trellis2 + o_voxel in .venv) "
                "for the badge to turn green."
            ),
        ),
        ModelCatalogEntry(
            entry_id="moge_2_vitl_normal",
            workspace_group="3D Gen",
            display_name="MoGe-2 (Depth / Scene)",
            description="Fast monocular metric depth, dense surface normals, and 2.5D relief meshes.",
            repo_id=moge2.repo_id,
            download_url="https://huggingface.co/Ruicheng/moge-2-vitl-normal/tree/main",
            local_dir=moge2.local_dir,
            gated=False,
            is_installed_fn=moge2.is_downloaded,
            hf_files=["model.pt"],
            import_kind="file",
            import_file_filter="PyTorch Weights (*.pt *.safetensors);;All Files (*.*)",
            approx_size="~1.3 GB",
            required_files=[
                ChecklistItem("model.pt", "MoGe-2 ViT-L Normal checkpoint (~1.3 GB)"),
            ],
        ),
        ModelCatalogEntry(
            entry_id="chord_pbr",
            workspace_group="3D Gen",
            display_name="Ubisoft CHORD v1 (Image → PBR)",
            description="Single-image PBR material decomposition (BaseColor, Normal, Roughness, Metallic, Height).",
            repo_id=chord_pbr.repo_id,
            download_url="https://huggingface.co/Ubisoft/ubisoft-laforge-chord/tree/main",
            local_dir=chord_pbr.local_dir,
            gated=True,
            is_installed_fn=chord_pbr.is_downloaded,
            hf_files=["chord_v1.safetensors"],
            import_kind="file",
            import_file_filter="Safetensors (*.safetensors);;All Files (*.*)",
            approx_size="~3.5 GB",
            required_files=[
                ChecklistItem("chord_v1.safetensors", "Ubisoft CHORD v1 weights (~3.5 GB)"),
            ],
            checklist_note="Accept Ubisoft's license on Hugging Face, download chord_v1.safetensors, and click Import... (tiny SD 2.1 JSON configs cache automatically).",
        ),
        ModelCatalogEntry(
            entry_id="ultratex_adapters",
            workspace_group="Optional 3D Models",
            display_name="UltraTex 2K PBR Adapters (TRELLIS.2)",
            description="Optional Stage-2 2K multi-view PBR Albedo & Metallic/Roughness LoRAs + FG-aware decoder.",
            repo_id="Yibo-Zhang/UltraTex",
            download_url="https://www.modelscope.ai/models/Yibo-Zhang/UltraTex/files",
            local_dir=ULTRATEX_MODELS_DIR,
            gated=True,
            is_installed_fn=is_ultratex_adapters_downloaded,
            import_kind="folder",
            approx_size="~1.5 GB",
            required_files=[
                ChecklistItem("flux2/lora/dit_lora.safetensors", "UltraTex FLUX.2 Albedo LoRA"),
                ChecklistItem("flux2/decoder.pt", "UltraTex FG-Aware 2K VAE Decoder"),
                ChecklistItem("flux2_mr/lora/dit_lora.safetensors", "UltraTex Metallic/Roughness LoRA (optional)"),
            ],
            checklist_note="Download from ModelScope (Yibo-Zhang/UltraTex) into models/_geometry/ultratex/ (keeping flux2/ and flux2_mr/ subfolders).",
        ),
        ModelCatalogEntry(
            entry_id="ultratex_flux2_backbone",
            workspace_group="Optional 3D Models",
            display_name="FLUX.2-Klein-Base-9B (UltraTex Backbone)",
            description="Base FLUX.2-Klein-9B diffusion weights & AutoEncoder required by UltraTex.",
            repo_id="black-forest-labs/FLUX.2-klein-base-9B",
            download_url="https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/main",
            local_dir=ULTRATEX_MODELS_DIR / "base" / "flux2",
            gated=True,
            is_installed_fn=is_ultratex_backbone_downloaded,
            hf_files=["flux-2-klein-base-9b.safetensors"],
            import_kind="file",
            import_file_filter="Safetensors (*.safetensors);;All Files (*.*)",
            approx_size="~18.5 GB",
            required_files=[
                ChecklistItem("flux-2-klein-base-9b.safetensors", "FLUX.2-Klein-Base-9B weights"),
                ChecklistItem("ae.safetensors", "FLUX.2 AutoEncoder weights (from FLUX.2-dev)"),
            ],
            checklist_note="Import flux-2-klein-base-9b.safetensors and ae.safetensors into models/_geometry/ultratex/base/flux2/.",
        ),
        ModelCatalogEntry(
            entry_id="ultratex_qwen3",
            workspace_group="Optional 3D Models",
            display_name="Qwen3-8B (UltraTex Text Encoder)",
            description="Open Qwen3-8B text encoder used by UltraTex (runs on CPU to keep GPU VRAM < 8 GB).",
            repo_id="Qwen/Qwen3-8B",
            download_url="https://huggingface.co/Qwen/Qwen3-8B/tree/main",
            local_dir=ULTRATEX_MODELS_DIR / "base" / "flux2" / "qwen3-8b",
            gated=False,
            is_installed_fn=is_ultratex_qwen_downloaded,
            import_kind="folder",
            approx_size="~16 GB",
            required_files=[
                ChecklistItem("config.json", "Qwen3-8B model config"),
                ChecklistItem("tokenizer.json", "Qwen3 tokenizer"),
            ],
        ),
        ModelCatalogEntry(
            entry_id="unirig_v1",
            workspace_group="Rigging",
            display_name="UniRig (Auto Skeleton + Skinning)",
            description="SIGGRAPH 2025 AI character auto-rigger (3D skeleton + per-vertex skin weights, <= 8 GB VRAM).",
            repo_id=unirig.repo_id,
            download_url="https://huggingface.co/VAST-AI/UniRig/tree/main",
            local_dir=unirig.local_dir,
            gated=False,
            is_installed_fn=unirig.is_downloaded,
            hf_files=[SKELETON_CKPT_REL, SKIN_CKPT_REL],
            import_kind="folder",
            approx_size="~2.9 GB",
            required_files=[
                ChecklistItem(SKELETON_CKPT_REL, "Stage 1: Articulation-XL Skeleton AR checkpoint"),
                ChecklistItem(SKIN_CKPT_REL, "Stage 2: Articulation-XL Skinning PTv3 checkpoint"),
            ],
        ),
        ModelCatalogEntry(
            entry_id="kimodo_soma_rp",
            workspace_group="Animation",
            display_name="Kimodo-SOMA-RP v1.2 (Human 3D)",
            description="NVIDIA text-to-3D human skeletal motion diffusion (SOMA 30/77-joint, BVH & NPZ export).",
            repo_id=kimodo.repo_id,
            download_url="https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2/tree/main",
            local_dir=kimodo.local_dir,
            gated=False,
            is_installed_fn=kimodo.is_checkpoint_downloaded,
            hf_files=[],
            import_kind="folder",
            approx_size="~1.5 GB",
            required_files=[
                ChecklistItem("config.yaml", "Kimodo model & skeleton config"),
                ChecklistItem("model.safetensors", "Kimodo-SOMA-RP v1.2 diffusion weights"),
                ChecklistItem("stats", "Motion normalization statistics", is_dir=True),
            ],
        ),
        ModelCatalogEntry(
            entry_id="kimodo_llama3_8b",
            workspace_group="Animation",
            display_name="Meta-Llama-3-8B-Instruct (Kimodo Text Encoder)",
            description="Gated text encoder required by Kimodo. Runs on CPU in Airtestry to keep GPU VRAM under 3 GB.",
            repo_id=kimodo.llama_repo_id,
            download_url="https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct/tree/main",
            local_dir=kimodo.llama_local_dir,
            gated=True,
            is_installed_fn=kimodo.is_llama_downloaded,
            import_kind="folder",
            approx_size="~16.1 GB",
            required_files=[
                ChecklistItem("model-00001-of-00004.safetensors", "Weights shard 1 of 4 (~4.98 GB)"),
                ChecklistItem("model-00002-of-00004.safetensors", "Weights shard 2 of 4 (~5.00 GB)"),
                ChecklistItem("model-00003-of-00004.safetensors", "Weights shard 3 of 4 (~4.92 GB)"),
                ChecklistItem("model-00004-of-00004.safetensors", "Weights shard 4 of 4 (~1.17 GB)"),
                ChecklistItem("model.safetensors.index.json", "Safetensors shard index"),
                ChecklistItem("config.json", "Model architecture config"),
                ChecklistItem("generation_config.json", "Generation config"),
                ChecklistItem("tokenizer.json", "Tokenizer vocabulary"),
                ChecklistItem("tokenizer_config.json", "Tokenizer config"),
                ChecklistItem("special_tokens_map.json", "Special tokens map"),
            ],
            checklist_note="Skip the original/ folder (consolidated.00.pth) — Airtestry only uses the root .safetensors and JSON files.",
        ),
        ModelCatalogEntry(
            entry_id="kimodo_llm2vec_mntp",
            workspace_group="Animation",
            display_name="LLM2Vec Llama-3 MNTP Adapter (Kimodo)",
            description="Bidirectional LoRA adapter merged onto Llama-3-8B for Kimodo motion text encoding.",
            repo_id=kimodo._MNTP_REPO,
            download_url="https://huggingface.co/McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp/tree/main",
            local_dir=kimodo.llm2vec_mntp_dir,
            gated=False,
            is_installed_fn=kimodo.is_llm2vec_mntp_downloaded,
            hf_files=[],
            import_kind="folder",
            approx_size="~169 MB",
            required_files=[
                ChecklistItem("adapter_config.json", "PEFT LoRA adapter config"),
                ChecklistItem("adapter_model.safetensors", "MNTP LoRA adapter weights (~168 MB)"),
                ChecklistItem("config.json", "Model config"),
            ],
        ),
        ModelCatalogEntry(
            entry_id="kimodo_llm2vec_supervised",
            workspace_group="Animation",
            display_name="LLM2Vec Llama-3 Supervised Adapter (Kimodo)",
            description="Supervised LoRA adapter attached to LLM2Vec Llama-3-8B for Kimodo prompt embeddings.",
            repo_id=kimodo._SUPERVISED_REPO,
            download_url="https://huggingface.co/McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised/tree/main",
            local_dir=kimodo.llm2vec_supervised_dir,
            gated=False,
            is_installed_fn=kimodo.is_llm2vec_supervised_downloaded,
            hf_files=[],
            import_kind="folder",
            approx_size="~160 MB",
            required_files=[
                ChecklistItem("adapter_config.json", "PEFT LoRA adapter config"),
                ChecklistItem("adapter_model.safetensors", "Supervised LoRA adapter weights (~160 MB)"),
            ],
        ),
        ModelCatalogEntry(
            entry_id="mocap_exmr_core",
            workspace_group="Mocap",
            display_name="ExMR Core (Body + Feet + Hands)",
            description="Monocular 3D human motion refinement transformer with foot contact & finger prediction.",
            repo_id="twehrbein/ExMR",
            download_url="https://huggingface.co/twehrbein/ExMR/tree/main",
            local_dir=exmr.exmr_dir,
            gated=False,
            is_installed_fn=exmr.is_exmr_downloaded,
            hf_files=["exmr.safetensors", "config.json"],
            import_kind="folder",
            approx_size="~225 MB",
            required_files=[
                ChecklistItem("exmr.safetensors", "ExMR model weights (~225 MB)"),
                ChecklistItem("config.json", "ExMR model config"),
            ],
            checklist_note="You can import exmr.safetensors & config.json directly from an existing ExMR / RGBMoCap models/exmr/ folder.",
        ),
        ModelCatalogEntry(
            entry_id="mocap_sapiens2_pose",
            workspace_group="Mocap",
            display_name="Sapiens2-1B Whole-Body Pose (ExMR)",
            description="High-accuracy 2D body, foot, and hand keypoint estimator for ExMR.",
            repo_id="facebook/sapiens-pose-1b-torchscript",
            download_url="https://huggingface.co/twehrbein/ExMR/tree/main",
            local_dir=exmr.sapiens2_dir,
            gated=True,
            is_installed_fn=exmr.is_sapiens2_downloaded,
            import_kind="file",
            import_file_filter="Safetensors (*.safetensors);;All Files (*.*)",
            approx_size="~5.8 GB",
            required_files=[
                ChecklistItem("sapiens2_1b_pose.safetensors", "Sapiens2-1B pose checkpoint (~5.8 GB)"),
            ],
            checklist_note="Import sapiens2_1b_pose.safetensors (e.g. from models/exmr/sapiens2_1b_pose.safetensors).",
        ),
        ModelCatalogEntry(
            entry_id="mocap_sam3d_body",
            workspace_group="Mocap",
            display_name="SAM-3D-Body DINOv3 (ExMR)",
            description="Dense 3D human body feature backbone required by ExMR.",
            repo_id="facebook/sam-3d-body-dinov3",
            download_url="https://huggingface.co/facebook/sam-3d-body-dinov3/tree/main",
            local_dir=exmr.sam_dir,
            gated=True,
            is_installed_fn=exmr.is_sam_downloaded,
            import_kind="folder",
            approx_size="~2.7 GB",
            required_files=[
                ChecklistItem("model.ckpt", "SAM-3D-Body checkpoint (~2.0 GB)"),
                ChecklistItem("model_config.yaml", "SAM-3D-Body config YAML"),
                ChecklistItem("assets/mhr_model.pt", "MHR body asset (~664 MB)"),
            ],
            checklist_note="Import your sam-3d-body-dinov3 (or flowhmr/sam/) folder containing model.ckpt, model_config.yaml, and assets/mhr_model.pt.",
        ),
        ModelCatalogEntry(
            entry_id="mocap_hamer_mano",
            workspace_group="Mocap",
            display_name="HaMeR + MANO Hands (ExMR)",
            description="3D hand & finger feature extractor (HaMeR checkpoint + MANO_RIGHT.pkl).",
            repo_id="geopavlakos/hamer",
            download_url="https://github.com/geopavlakos/hamer",
            local_dir=exmr.hamer_dir,
            gated=True,
            is_installed_fn=exmr.is_hamer_downloaded,
            import_kind="folder",
            approx_size="~2.6 GB",
            required_files=[
                ChecklistItem("hamer.ckpt", "HaMeR checkpoint (~2.56 GB)"),
                ChecklistItem("model_config.yaml", "HaMeR model config YAML"),
                ChecklistItem("mano_mean_params.npz", "MANO mean hand parameters"),
                ChecklistItem("MANO_RIGHT.pkl", "Registered MANO right-hand model (~3.6 MB)"),
            ],
            checklist_note="Place hamer.ckpt, mano_mean_params.npz, and MANO_RIGHT.pkl in models/_mocap/hamer/ (via Import File(s)...).",
        ),
        ModelCatalogEntry(
            entry_id="mocap_smplx_neutral",
            workspace_group="Mocap",
            display_name="SMPL-X Neutral Body Model (ExMR)",
            description="Parametric 55-joint human body & hand skeleton model for ExMR + BVH/AMASS export.",
            repo_id="smplx/SMPLX_NEUTRAL",
            download_url="https://smpl-x.is.tue.mpg.de/",
            local_dir=exmr.smplx_dir,
            gated=True,
            is_installed_fn=exmr.is_smplx_downloaded,
            import_kind="file",
            import_file_filter="NPZ Model (*.npz);;All Files (*.*)",
            approx_size="~104 MB",
            required_files=[
                ChecklistItem("SMPLX_NEUTRAL.npz", "SMPL-X Neutral body model (~104 MB)"),
            ],
            checklist_note="Import SMPLX_NEUTRAL.npz directly from your body_models/smplx/ folder.",
        ),
        ModelCatalogEntry(
            entry_id="mocap_yolo_detector",
            workspace_group="Mocap",
            display_name="YOLO Person Detector (ExMR)",
            description="Person detection & ByteTrack multi-frame subject tracking (yolov8x / yolo11m / yolo11x).",
            repo_id="Ultralytics/YOLOv8",
            download_url="https://github.com/ultralytics/assets/releases",
            local_dir=exmr.yolo_dir,
            gated=False,
            is_installed_fn=exmr.is_yolo_downloaded,
            hf_files=[],
            import_kind="file",
            import_file_filter="PyTorch Weights (*.pt);;All Files (*.*)",
            approx_size="~131 MB",
            required_files=[
                ChecklistItem("yolov8x.pt", "YOLOv8x / YOLO11x person detector weights (~131 MB)"),
            ],
            checklist_note="Accepts yolov8x.pt, yolo11x.pt, or yolo11m.pt.",
        ),
        ModelCatalogEntry(
            entry_id="wan22_ti2v_5b",
            workspace_group="Video Gen",
            display_name="Wan 2.2 TI2V-5B (Image / Text → Video)",
            description="Open-weights 5B Image-to-Video & Text-to-Video model (runs on 8 GB VRAM with layer offloading).",
            repo_id=wan22.repo_id,
            download_url="https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/tree/main",
            local_dir=wan22.local_dir,
            gated=False,
            is_installed_fn=wan22.is_downloaded,
            hf_files=[],
            import_kind="folder",
            approx_size="~21.5 GB",
            required_files=[
                ChecklistItem("model_index.json", "Diffusers Wan 2.2 pipeline index"),
                ChecklistItem("transformer", "Wan 2.2 5B video DiT weights", is_dir=True),
                ChecklistItem("text_encoder", "UMT5-XXL text encoder", is_dir=True),
                ChecklistItem("tokenizer", "UMT5 tokenizer", is_dir=True),
                ChecklistItem("vae", "Wan 2.2 3D video VAE", is_dir=True),
                ChecklistItem("scheduler", "UniPC flow scheduler config", is_dir=True),
            ],
            checklist_note="Open weights — click Quick Download or import a downloaded Wan2.2-TI2V-5B-Diffusers folder.",
        ),
    ]
