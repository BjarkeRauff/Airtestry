"""NVIDIA Kimodo-SOMA-RP v1.2 text-to-3D-animation backend (8 GB VRAM safe)."""

from __future__ import annotations

import atexit
import gc
import os
import random
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

from airtestry.backends.animation.base import (
    AnimationProgressCallback,
    AnimationRequest,
    AnimationResult,
    BaseAnimationModel,
)
from airtestry.backends.animation.registry import AnimationRegistry
from airtestry.backends.imagediffusion.base import capture_tqdm_progress
from airtestry.core.paths import ANIMATION_MODELS_DIR

_STAGING_DIRS: list[Path] = []


def _cleanup_staging_dirs() -> None:
    for path in _STAGING_DIRS:
        shutil.rmtree(path, ignore_errors=True)


atexit.register(_cleanup_staging_dirs)


class _LocalLLM2VecEncoder:
    """CPU-hosted LLM2Vec text encoder matching Kimodo's LLM2VecEncoder interface."""

    def __init__(self, llm2vec_model: Any, llm_dim: int = 4096, device: str = "cpu") -> None:
        self.model = llm2vec_model
        self.llm_dim = llm_dim
        self._device = device
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

    def to(self, device: Any) -> "_LocalLLM2VecEncoder":
        # Keep text encoder pinned to CPU on 8 GB VRAM GPUs to prevent OOM
        return self

    def eval(self) -> "_LocalLLM2VecEncoder":
        self.model.eval()
        return self

    def get_device(self) -> torch.device:
        return torch.device(self._device)

    def __call__(self, text: list[str] | str) -> tuple[torch.Tensor, list[int] | int]:
        is_string = False
        if isinstance(text, str):
            text = [text]
            is_string = True

        with torch.no_grad():
            encoded_text = self.model.encode(
                text,
                batch_size=1,
                show_progress_bar=False,
                device=self._device,
            )

        encoded_text = encoded_text[:, None]
        lengths: Any = np.ones(len(encoded_text), dtype=int).tolist()

        if is_string:
            encoded_text = encoded_text[0]
            lengths = lengths[0]

        if isinstance(encoded_text, torch.Tensor):
            tensor = encoded_text.detach().clone().to(self._device)
        else:
            tensor = torch.tensor(encoded_text).to(self._device)
        return tensor, lengths


def _write_bvh_pure_python(
    bvh_path: Path,
    local_rot_mats: np.ndarray,
    root_positions: np.ndarray,
    joint_names: list[str],
    parents: list[int],
    rest_offsets: np.ndarray,
    fps: float = 30.0,
) -> None:
    """Pure-Python + SciPy BVH writer fallback (no bvhio / PyGLM required)."""
    from scipy.spatial.transform import Rotation

    num_frames, num_joints = local_rot_mats.shape[:2]
    children: dict[int, list[int]] = {i: [] for i in range(num_joints)}
    roots: list[int] = []
    for idx, p in enumerate(parents):
        if p < 0 or p >= num_joints or p == idx:
            roots.append(idx)
        else:
            children[p].append(idx)
    root_idx = roots[0] if roots else 0

    # Pre-order traversal defines exact channel order in MOTION section
    order: list[int] = []
    lines: list[str] = ["HIERARCHY"]

    def _emit_joint(j: int, depth: int, is_root: bool) -> None:
        order.append(j)
        indent = "  " * depth
        tag = "ROOT" if is_root else "JOINT"
        lines.append(f"{indent}{tag} {joint_names[j]}")
        lines.append(f"{indent}{{")
        off = rest_offsets[j]
        lines.append(f"{indent}  OFFSET {off[0]:.6f} {off[1]:.6f} {off[2]:.6f}")
        if is_root:
            lines.append(
                f"{indent}  CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation"
            )
        else:
            lines.append(f"{indent}  CHANNELS 3 Zrotation Yrotation Xrotation")
        kids = children[j]
        if not kids:
            lines.append(f"{indent}  End Site")
            lines.append(f"{indent}  {{")
            lines.append(f"{indent}    OFFSET 0.000000 0.050000 0.000000")
            lines.append(f"{indent}  }}")
        else:
            for c in kids:
                _emit_joint(c, depth + 1, is_root=False)
        lines.append(f"{indent}}}")

    _emit_joint(root_idx, 0, is_root=True)

    # Convert (T, J, 3, 3) local rotation matrices to ZYX Euler degrees in one vectorized pass
    eulers = (
        Rotation.from_matrix(local_rot_mats.reshape(-1, 3, 3))
        .as_euler("ZYX", degrees=True)
        .reshape(num_frames, num_joints, 3)
    )

    lines.append("MOTION")
    lines.append(f"Frames: {num_frames}")
    lines.append(f"Frame Time: {1.0 / max(float(fps), 1.0):.6f}")

    for t in range(num_frames):
        vals: list[str] = []
        for k, j in enumerate(order):
            if k == 0:
                rp = root_positions[t]
                vals.append(f"{rp[0]:.6f} {rp[1]:.6f} {rp[2]:.6f}")
            e = eulers[t, j]
            vals.append(f"{e[0]:.6f} {e[1]:.6f} {e[2]:.6f}")
        lines.append(" ".join(vals))

    bvh_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@AnimationRegistry.register
class KimodoSomaModel(BaseAnimationModel):
    """NVIDIA Kimodo-SOMA-RP v1.2 — 30/77-joint human motion diffusion with CPU Llama-3 encoder."""

    model_id = "kimodo_soma_rp"
    display_name = "Kimodo-SOMA-RP v1.2 (Human 3D)"
    repo_id = "nvidia/Kimodo-SOMA-RP-v1.2"
    local_dir = ANIMATION_MODELS_DIR / "kimodo-soma-rp"

    llama_repo_id = "meta-llama/Meta-Llama-3-8B-Instruct"
    llama_local_dir = ANIMATION_MODELS_DIR / "llama-3-8b-instruct"
    llm2vec_local_dir = ANIMATION_MODELS_DIR / "llm2vec"
    llm2vec_mntp_dir = llm2vec_local_dir / "mntp"
    llm2vec_supervised_dir = llm2vec_local_dir / "mntp-supervised"

    _MNTP_REPO = "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp"
    _SUPERVISED_REPO = "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised"

    def __init__(self) -> None:
        self._model: Any = None
        self._text_encoder: _LocalLLM2VecEncoder | None = None
        self._device: str = "cuda:0" if torch.cuda.is_available() else "cpu"

    def _resolve_checkpoint_dir(self) -> Path | None:
        """Locate the folder containing config.yaml inside self.local_dir."""
        candidates = [
            self.local_dir,
            self.local_dir / "Kimodo-SOMA-RP-v1.2",
        ]
        for cand in candidates:
            if (cand / "config.yaml").is_file():
                has_weights = any(cand.rglob("*.safetensors")) or any(cand.rglob("*.pt")) or any(cand.rglob("*.ckpt"))
                if has_weights:
                    return cand
        return None

    def is_checkpoint_downloaded(self) -> bool:
        return self._resolve_checkpoint_dir() is not None

    def is_llama_downloaded(self) -> bool:
        if not self.llama_local_dir.is_dir():
            return False
        if not (self.llama_local_dir / "config.json").is_file():
            return False
        index_path = self.llama_local_dir / "model.safetensors.index.json"
        if index_path.is_file():
            try:
                import json

                with open(index_path, "r", encoding="utf-8") as handle:
                    weight_map = json.load(handle).get("weight_map", {})
                required_shards = set(weight_map.values())
                if required_shards:
                    return all((self.llama_local_dir / shard).is_file() for shard in required_shards)
            except Exception:  # noqa: BLE001
                pass
        has_weights = any(self.llama_local_dir.rglob("*.safetensors")) or any(
            self.llama_local_dir.rglob("*.bin")
        )
        return has_weights

    @staticmethod
    def _has_peft_adapter(folder: Path) -> bool:
        return (folder / "adapter_config.json").is_file() and (
            any(folder.glob("*.safetensors")) or any(folder.glob("*.bin"))
        )

    def is_llm2vec_mntp_downloaded(self) -> bool:
        return self._has_peft_adapter(self.llm2vec_mntp_dir)

    def is_llm2vec_supervised_downloaded(self) -> bool:
        return self._has_peft_adapter(self.llm2vec_supervised_dir)

    def is_downloaded(self) -> bool:
        return self.is_checkpoint_downloaded() and self.is_llama_downloaded()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _ensure_llm2vec_adapters(
        self,
        progress_callback: AnimationProgressCallback | None = None,
    ) -> tuple[Path, Path]:
        """Ensure the small ungated McGill-NLP LLM2Vec LoRA adapters exist locally."""
        mntp_dir = self.llm2vec_local_dir / "mntp"
        sup_dir = self.llm2vec_local_dir / "mntp-supervised"

        def _has_adapter(folder: Path) -> bool:
            return (folder / "adapter_config.json").is_file() and (
                any(folder.glob("*.safetensors")) or any(folder.glob("*.bin"))
            )

        from huggingface_hub import snapshot_download

        if not _has_adapter(mntp_dir):
            if progress_callback:
                progress_callback(0, 0, "Downloading LLM2Vec MNTP adapter (~170 MB)...")
            mntp_dir.mkdir(parents=True, exist_ok=True)
            with capture_tqdm_progress(progress_callback):
                snapshot_download(repo_id=self._MNTP_REPO, local_dir=str(mntp_dir))

        if not _has_adapter(sup_dir):
            if progress_callback:
                progress_callback(0, 0, "Downloading LLM2Vec Supervised adapter (~170 MB)...")
            sup_dir.mkdir(parents=True, exist_ok=True)
            with capture_tqdm_progress(progress_callback):
                snapshot_download(repo_id=self._SUPERVISED_REPO, local_dir=str(sup_dir))

        return mntp_dir, sup_dir

    def _build_local_text_encoder(
        self,
        progress_callback: AnimationProgressCallback | None = None,
    ) -> _LocalLLM2VecEncoder:
        """Load Meta-Llama-3-8B-Instruct + LLM2Vec adapters on CPU (0 GB GPU VRAM)."""
        if not self.is_llama_downloaded():
            raise FileNotFoundError(
                "Meta-Llama-3-8B-Instruct is not installed locally.\n"
                "Open the Models tab -> Animation -> Meta-Llama-3-8B-Instruct to download and import it."
            )

        mntp_dir, sup_dir = self._ensure_llm2vec_adapters(progress_callback)

        if progress_callback:
            progress_callback(0, 0, "Loading Llama-3-8B text encoder on CPU (keeps GPU VRAM < 3 GB)...")

        from peft import PeftModel
        from transformers import AutoTokenizer

        from kimodo.model.llm2vec.llm2vec import LLM2Vec
        from kimodo.model.llm2vec.models.bidirectional_llama import LlamaBiModel

        tokenizer = AutoTokenizer.from_pretrained(str(self.llama_local_dir), local_files_only=True)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        base_model = LlamaBiModel.from_pretrained(
            str(self.llama_local_dir),
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        # Ensure LLM2Vec applies the Llama-3 prompt header template in prepare_for_tokenization()
        base_model.config._name_or_path = self.llama_repo_id

        if progress_callback:
            progress_callback(0, 0, "Merging LLM2Vec MNTP adapter on CPU...")
        peft_model = PeftModel.from_pretrained(base_model, str(mntp_dir), local_files_only=True)
        merged_model = peft_model.merge_and_unload()
        merged_model.config._name_or_path = self.llama_repo_id

        if progress_callback:
            progress_callback(0, 0, "Attaching LLM2Vec Supervised adapter on CPU...")
        final_model = PeftModel.from_pretrained(merged_model, str(sup_dir), local_files_only=True)
        final_model.config._name_or_path = self.llama_repo_id

        llm2vec_cfg: dict[str, Any] = {}
        cfg_file = sup_dir / "llm2vec_config.json"
        if cfg_file.is_file():
            import json

            with open(cfg_file, "r", encoding="utf-8") as handle:
                llm2vec_cfg = json.load(handle)

        llm2vec_model = LLM2Vec(model=final_model, tokenizer=tokenizer, **llm2vec_cfg)
        llm2vec_model.eval()
        return _LocalLLM2VecEncoder(llm2vec_model=llm2vec_model, llm_dim=4096, device="cpu")

    def load(self, progress_callback: AnimationProgressCallback | None = None) -> None:
        if self._model is not None:
            return

        checkpoint_dir = self._resolve_checkpoint_dir()
        if checkpoint_dir is None:
            raise FileNotFoundError(
                "Kimodo-SOMA-RP v1.2 is not installed locally.\n"
                "Open the Models tab -> Animation -> Kimodo-SOMA-RP v1.2 and click Quick Download."
            )

        os.environ["TEXT_ENCODER_DEVICE"] = "cpu"
        os.environ["TEXT_ENCODER_MODE"] = "local"

        self._text_encoder = self._build_local_text_encoder(progress_callback)

        if progress_callback:
            progress_callback(0, 0, "Loading Kimodo-SOMA-RP v1.2 motion diffusion model onto GPU...")

        from omegaconf import OmegaConf

        from kimodo.model.loading import instantiate_from_dict

        model_conf = OmegaConf.load(checkpoint_dir / "config.yaml")
        runtime_conf = OmegaConf.create({"checkpoint_dir": str(checkpoint_dir)})
        model_cfg = OmegaConf.to_container(OmegaConf.merge(model_conf, runtime_conf), resolve=True)
        assert isinstance(model_cfg, dict)
        model_cfg.pop("checkpoint_dir", None)
        model_cfg["text_encoder"] = None

        model = instantiate_from_dict(model_cfg, overrides={"device": self._device})
        model.text_encoder = self._text_encoder
        model = model.eval()
        self._model = model

        if progress_callback:
            progress_callback(1, 1, "Kimodo-SOMA-RP v1.2 ready.")

    def unload(self) -> None:
        if self._model is not None:
            try:
                self._model.text_encoder = None
            except Exception:  # noqa: BLE001
                pass
            del self._model
            self._model = None

        if self._text_encoder is not None:
            del self._text_encoder
            self._text_encoder = None

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def _has_motion_correction() -> bool:
        try:
            import motion_correction  # noqa: F401

            return True
        except ImportError:
            return False

    def generate(
        self,
        request: AnimationRequest,
        progress_callback: AnimationProgressCallback | None = None,
    ) -> AnimationResult:
        if not self.is_loaded:
            self.load(progress_callback=progress_callback)

        assert self._model is not None

        prompt = request.prompt.strip()
        if not prompt:
            raise ValueError("Please enter a motion description prompt.")

        seed = request.seed if request.seed is not None else random.randint(0, 2**31 - 1)

        from kimodo.exports.bvh import save_motion_bvh
        from kimodo.exports.motion_io import save_kimodo_npz
        from kimodo.skeleton import SOMASkeleton30, global_rots_to_local_rots
        from kimodo.tools import seed_everything

        seed_everything(seed)

        fps = float(getattr(self._model, "fps", request.fps))
        num_frames = max(15, int(round(request.duration_sec * fps)))
        use_postprocess = bool(request.post_process and self._has_motion_correction())

        if progress_callback:
            progress_callback(0, request.diffusion_steps, "Encoding prompt & diffusing 3D motion...")

        with torch.no_grad():
            with capture_tqdm_progress(progress_callback):
                output = self._model(
                    [prompt],
                    [num_frames],
                    constraint_lst=[],
                    num_denoising_steps=int(request.diffusion_steps),
                    num_samples=1,
                    multi_prompt=True,
                    num_transition_frames=5,
                    post_processing=use_postprocess,
                    return_numpy=True,
                )

        if progress_callback:
            progress_callback(request.diffusion_steps, request.diffusion_steps, "Staging BVH & NPZ outputs...")

        skeleton = self._model.skeleton
        if isinstance(skeleton, SOMASkeleton30):
            skeleton = skeleton.somaskel77.to(self._device)

        posed_joints = np.asarray(output["posed_joints"][0], dtype=np.float32)  # (T, J, 3)
        global_rot_mats = np.asarray(output["global_rot_mats"][0], dtype=np.float32)  # (T, J, 3, 3)
        parents = [int(p) for p in skeleton.joint_parents.detach().cpu().tolist()]
        joint_names = [str(n) for n in skeleton.bone_order_names]

        # Stage temporary BVH and NPZ in OS temp so outputs/ stays clean until Export
        staging_dir = Path(tempfile.mkdtemp(prefix="airtestry_anim_"))
        _STAGING_DIRS.append(staging_dir)

        npz_path = staging_dir / "motion.npz"
        single_sample = {
            k: (v[0] if hasattr(v, "shape") and len(v.shape) > 0 and v.shape[0] == 1 else v)
            for k, v in output.items()
        }
        save_kimodo_npz(str(npz_path), single_sample)

        bvh_path = staging_dir / "motion.bvh"
        joints_pos_t = torch.from_numpy(posed_joints).to(self._device)
        joints_rot_t = torch.from_numpy(global_rot_mats).to(self._device)
        local_rot_mats = global_rots_to_local_rots(joints_rot_t, skeleton)
        root_positions = joints_pos_t[:, skeleton.root_idx, :]
        try:
            save_motion_bvh(
                str(bvh_path),
                local_rot_mats,
                root_positions,
                skeleton=skeleton,
                fps=fps,
                standard_tpose=request.standard_tpose,
            )
        except ImportError:
            # Pure-Python + SciPy BVH fallback when optional bvhio/PyGLM isn't installed
            rest_j = getattr(skeleton, "neutral_joints", None)
            if rest_j is not None:
                rest_np = rest_j.detach().cpu().numpy().astype(np.float32)
            else:
                rest_np = posed_joints[0].astype(np.float32)
            offsets = np.zeros_like(rest_np)
            for j_idx, p_idx in enumerate(parents):
                if 0 <= p_idx < len(rest_np) and p_idx != j_idx:
                    offsets[j_idx] = rest_np[j_idx] - rest_np[p_idx]
            _write_bvh_pure_python(
                bvh_path,
                local_rot_mats.detach().cpu().numpy().astype(np.float64),
                root_positions.detach().cpu().numpy().astype(np.float64),
                joint_names=joint_names,
                parents=parents,
                rest_offsets=offsets,
                fps=fps,
            )

        return AnimationResult(
            joints=posed_joints,
            parents=parents,
            joint_names=joint_names,
            fps=fps,
            prompt=prompt,
            seed=seed,
            model_id=self.model_id,
            bvh_path=bvh_path,
            npz_path=npz_path,
            metadata={
                "diffusion_steps": int(request.diffusion_steps),
                "post_processed": use_postprocess,
                "skeleton": getattr(skeleton, "name", "somaskel77"),
            },
        )
