"""UniRig automatic 3D skeleton + skinning backend (VAST-AI/UniRig, SIGGRAPH 2025)."""

from __future__ import annotations

from dataclasses import dataclass, field
import gc
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np
from PIL import Image

from airtestry.backends.retopo.retopo_engine import SourceMeshInfo, load_source_mesh_info
from airtestry.backends.rigging.unirig_compat import install_unirig_compat_shims
from airtestry.core.paths import PROJECT_ROOT, RIGGING_MODELS_DIR

StatusCallback = Callable[[str], None]
ProgressCallback = Callable[[int, int, str], None]

UNIRIG_VENDOR_DIR = PROJECT_ROOT / "third_party" / "UniRig"
UNIRIG_MODELS_DIR = RIGGING_MODELS_DIR / "unirig"
UNIRIG_OUTPUTS_DIR = PROJECT_ROOT / "outputs" / "unirig"

SKELETON_CKPT_REL = "skeleton/articulation-xl_quantization_256/model.ckpt"
SKIN_CKPT_REL = "skin/articulation-xl/model.ckpt"


@dataclass(slots=True)
class RigRequest:
    """Parameters for a single UniRig auto-rigging job."""

    mesh_path: Path
    num_beams: int = 4  # 4 (Fast), 8 (Balanced), 15 (High Quality)
    predict_skinning: bool = True
    seed: int = 42
    skin_sample_verts: int = 8192  # 8192, 16384, 32768, or 0 (Full Mesh)
    skin_smooth_passes: int = 2
    skin_max_influences: int = 4  # 4 (glTF/Game), 6, 8 (DCC), or 0 (Unlimited)
    skin_prune_threshold: float = 0.02


@dataclass(slots=True)
class RigResult:
    """Output of UniRig auto-rigging (skeleton + per-vertex skin weights, exported on demand)."""

    source_stem: str
    vertices: np.ndarray  # (V, 3) float32
    normals: np.ndarray  # (V, 3) float32
    faces: np.ndarray  # (F, 3) uint32
    joints: np.ndarray  # (J, 3) float32 world-space joint positions
    parents: np.ndarray  # (J,) int32 parent indices (-1 for root)
    joint_names: list[str]
    output_glb_path: Path | None = None
    skin_weights: np.ndarray | None = None  # (V, J) float32 active cleaned weights
    raw_skin_weights: np.ndarray | None = None  # (V, J) float32 raw predicted weights
    uvs: np.ndarray | None = None
    pbr_maps: dict[str, Image.Image] = field(default_factory=dict)
    elapsed_sec: float = 0.0


def postprocess_skin_weights(
    weights: np.ndarray,
    faces: np.ndarray,
    smooth_passes: int = 2,
    max_influences: int = 4,
    prune_threshold: float = 0.02,
) -> np.ndarray:
    """Clean up per-vertex skinning weights with Laplacian smoothing, pruning, and top-K clamping."""
    w = np.maximum(np.asarray(weights, dtype=np.float32), 0.0)
    n_verts, n_joints = w.shape
    if n_verts == 0 or n_joints == 0:
        return w

    # 1. Mesh-topology Laplacian smoothing (averages each vertex with its connected neighbors)
    n_smooth = max(0, int(smooth_passes))
    if n_smooth > 0 and faces is not None and len(faces) > 0:
        from scipy.sparse import coo_matrix

        f = np.asarray(faces, dtype=np.int64)
        rows = np.concatenate([f[:, 0], f[:, 1], f[:, 1], f[:, 2], f[:, 2], f[:, 0]])
        cols = np.concatenate([f[:, 1], f[:, 0], f[:, 2], f[:, 1], f[:, 0], f[:, 2]])
        adj = coo_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(n_verts, n_verts),
        ).tocsr()
        adj.data[:] = 1.0
        deg = np.asarray(adj.sum(axis=1)).reshape(-1)
        inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0).astype(np.float32)
        for _ in range(n_smooth):
            nbr_avg = (adj @ w) * inv_deg[:, None]
            has_nbr = (deg > 0)[:, None]
            w = np.where(has_nbr, 0.55 * w + 0.45 * nbr_avg, w)

    # 2. Prune tiny stray bleed weights (preserving each vertex's dominant bone)
    thresh = max(0.0, float(prune_threshold))
    if thresh > 0.0:
        top_bone = np.argmax(w, axis=1)
        top_val = w[np.arange(n_verts), top_bone]
        w = np.where(w >= thresh, w, 0.0)
        w[np.arange(n_verts), top_bone] = np.maximum(w[np.arange(n_verts), top_bone], top_val)

    # 3. Clamp to top-K bone influences per vertex (e.g. 4 for glTF/Unity/Unreal)
    k_max = int(max_influences)
    if 0 < k_max < n_joints:
        top_idx = np.argpartition(w, -k_max, axis=1)[:, -k_max:]
        clamped = np.zeros_like(w)
        row_idx = np.arange(n_verts)[:, None]
        clamped[row_idx, top_idx] = w[row_idx, top_idx]
        w = clamped

    # 4. Renormalize so every vertex's weights sum strictly to 1.0
    row_sum = w.sum(axis=-1, keepdims=True)
    w = w / np.maximum(row_sum, 1e-8)
    return w.astype(np.float32)


def _emit(cb: StatusCallback | None, msg: str) -> None:
    if cb is not None:
        cb(msg)


def _emit_prog(cb: ProgressCallback | None, cur: int, tot: int, label: str = "") -> None:
    if cb is not None:
        cb(cur, tot, label)


def _strip_lightning_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Strip Lightning's leading 'model.' prefix if present."""
    if any(k.startswith("model.") for k in state_dict):
        return {
            (k[6:] if k.startswith("model.") else k): v
            for k, v in state_dict.items()
        }
    return state_dict


def _compute_tails(joints: np.ndarray, parents: np.ndarray) -> np.ndarray:
    """Compute bone tail positions for each joint (centroid of children or slight extension)."""
    n_j = len(joints)
    tails = joints.copy()
    children: list[list[int]] = [[] for _ in range(n_j)]
    for i in range(n_j):
        p = int(parents[i])
        if 0 <= p < n_j and p != i:
            children[p].append(i)

    for i in range(n_j):
        if children[i]:
            tails[i] = joints[children[i]].mean(axis=0)
        else:
            p = int(parents[i])
            if 0 <= p < n_j and p != i:
                direction = joints[i] - joints[p]
                norm = float(np.linalg.norm(direction))
                if norm > 1e-5:
                    tails[i] = joints[i] + direction * 0.25
                else:
                    tails[i] = joints[i] + np.array([0.0, 0.03, 0.0], dtype=np.float32)
            else:
                tails[i] = joints[i] + np.array([0.0, 0.05, 0.0], dtype=np.float32)
    return tails.astype(np.float32)


def _compute_bone_proximity_prior(
    verts: np.ndarray,
    joints: np.ndarray,
    tails: np.ndarray,
) -> np.ndarray:
    """Pure-NumPy bone-segment distance prior matching UniRig's voxel_skin shape (N, J)."""
    # verts: (N, 3), joints: (J, 3), tails: (J, 3)
    p = verts[:, None, :]  # (N, 1, 3)
    a = joints[None, :, :]  # (1, J, 3)
    b = tails[None, :, :]  # (1, J, 3)
    ab = b - a  # (1, J, 3)
    ab_len2 = np.maximum((ab * ab).sum(axis=-1, keepdims=True), 1e-8)  # (1, J, 1)
    t = np.clip(((p - a) * ab).sum(axis=-1, keepdims=True) / ab_len2, 0.0, 1.0)
    proj = a + t * ab
    dist = np.linalg.norm(p - proj, axis=-1)  # (N, J)
    # Inverse-distance softmax prior so closer bones get higher prior weight
    inv = 1.0 / (dist + 0.02)
    prior = inv ** 3.0
    prior = prior / np.maximum(prior.sum(axis=-1, keepdims=True), 1e-8)
    return prior.astype(np.float32)


class UniRigModel:
    """Two-stage UniRig auto-rigging backend (Skeleton AR + Skinning PTv3, <= 8 GB VRAM)."""

    model_id = "unirig_v1"
    display_name = "UniRig (Auto Skeleton + Skinning)"
    repo_id = "VAST-AI/UniRig"
    local_dir = UNIRIG_MODELS_DIR

    def __init__(self) -> None:
        self._device: str = "cuda" if self._has_cuda() else "cpu"

    @staticmethod
    def _has_cuda() -> bool:
        try:
            import torch

            return torch.cuda.is_available()
        except ImportError:
            return False

    def skeleton_ckpt_path(self) -> Path:
        return self.local_dir / SKELETON_CKPT_REL

    def skin_ckpt_path(self) -> Path:
        return self.local_dir / SKIN_CKPT_REL

    def is_downloaded(self) -> bool:
        sk = self.skeleton_ckpt_path()
        skin = self.skin_ckpt_path()
        return sk.is_file() and sk.stat().st_size > 0 and skin.is_file() and skin.stat().st_size > 0

    def is_skeleton_downloaded(self) -> bool:
        sk = self.skeleton_ckpt_path()
        return sk.is_file() and sk.stat().st_size > 0

    def _ensure_vendor_path(self) -> None:
        if not UNIRIG_VENDOR_DIR.is_dir():
            raise RuntimeError(
                f"UniRig source code not found at {UNIRIG_VENDOR_DIR}.\n"
                "Clone https://github.com/VAST-AI-Research/UniRig into third_party/UniRig."
            )
        install_unirig_compat_shims()
        vendor_str = str(UNIRIG_VENDOR_DIR.resolve())
        if vendor_str not in sys.path:
            sys.path.insert(0, vendor_str)

    @staticmethod
    def _normalize_mesh(verts: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Normalize vertices into [-0.95, 0.95] cube, returning (norm_v, center, scale)."""
        vmin = verts.min(axis=0)
        vmax = verts.max(axis=0)
        center = (vmin + vmax) * 0.5
        extent = float(np.max(vmax - vmin))
        scale = (extent * 0.5) / 0.95 if extent > 1e-6 else 1.0
        norm_v = (verts - center) / scale
        return norm_v.astype(np.float32), center.astype(np.float32), float(scale)

    @staticmethod
    def _sample_surface_points(
        verts: np.ndarray,
        faces: np.ndarray,
        num_samples: int = 8192,
        seed: int = 42,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Uniformly sample surface points and face normals from a triangle mesh."""
        import trimesh

        rng = np.random.default_rng(seed)
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        pts, face_idx = trimesh.sample.sample_surface(mesh, count=num_samples, seed=int(rng.integers(0, 2**31 - 1)))
        f_normals = mesh.face_normals[face_idx]
        # Guard against zero normals
        lens = np.linalg.norm(f_normals, axis=1, keepdims=True)
        f_normals = np.divide(f_normals, np.maximum(lens, 1e-8))
        return pts.astype(np.float32), f_normals.astype(np.float32)

    def _run_skeleton_stage(
        self,
        norm_verts: np.ndarray,
        faces: np.ndarray,
        num_beams: int,
        seed: int,
        status_cb: StatusCallback | None,
        progress_cb: ProgressCallback | None,
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        import torch
        import yaml
        from box import Box
        from transformers import OPTConfig

        self._ensure_vendor_path()
        from src.model.parse import get_model
        from src.tokenizer.parse import get_tokenizer
        from src.tokenizer.spec import TokenizerConfig

        sk_ckpt = self.skeleton_ckpt_path()
        if not sk_ckpt.is_file():
            raise FileNotFoundError(
                f"UniRig skeleton checkpoint not found at {sk_ckpt}.\n"
                "Open the Models tab → RIGGING → UniRig and click Quick Download."
            )

        _emit(status_cb, "Sampling 3D surface point cloud (8,192 pts)...")
        _emit_prog(progress_cb, 1, 5, "Sampling surface points")
        pts, nrms = self._sample_surface_points(norm_verts, faces, num_samples=8192, seed=seed)

        _emit(status_cb, "Loading UniRig Skeleton AR model...")
        _emit_prog(progress_cb, 2, 5, "Loading UniRig Skeleton model")

        tok_cfg = Box(
            yaml.safe_load(
                (UNIRIG_VENDOR_DIR / "configs" / "tokenizer" / "tokenizer_parts_articulationxl_256.yaml").read_text(
                    encoding="utf-8"
                )
            )
        )
        for k, v in list(tok_cfg.order_config.skeleton_path.items()):
            tok_cfg.order_config.skeleton_path[k] = str((UNIRIG_VENDOR_DIR / v).resolve())
        tokenizer = get_tokenizer(config=TokenizerConfig.parse(config=tok_cfg))

        ar_cfg = Box(
            yaml.safe_load(
                (UNIRIG_VENDOR_DIR / "configs" / "model" / "unirig_ar_350m_1024_81920_float32.yaml").read_text(
                    encoding="utf-8"
                )
            )
        )
        # Use native PyTorch SDPA instead of flash_attention_2 (Windows/Blackwell compatible)
        ar_cfg.llm._attn_implementation = "sdpa"

        # Patch AutoConfig.from_pretrained temporarily so facebook/opt-350m builds 100% offline
        import transformers

        orig_from_pretrained = transformers.AutoConfig.from_pretrained

        def _offline_opt_config(pretrained_model_name_or_path, **kwargs):
            if "opt-350m" in str(pretrained_model_name_or_path):
                kwargs.pop("pretrained_model_name_or_path", None)
                return OPTConfig(
                    vocab_size=kwargs.get("vocab_size", tokenizer.vocab_size),
                    hidden_size=kwargs.get("hidden_size", 1024),
                    num_hidden_layers=24,
                    ffn_dim=4096,
                    num_attention_heads=16,
                    word_embed_proj_dim=kwargs.get("word_embed_proj_dim", 1024),
                    max_position_embeddings=kwargs.get("max_position_embeddings", 3076),
                    do_layer_norm_before=kwargs.get("do_layer_norm_before", True),
                    _attn_implementation="sdpa",
                )
            return orig_from_pretrained(pretrained_model_name_or_path, **kwargs)

        transformers.AutoConfig.from_pretrained = _offline_opt_config
        try:
            ar_model = get_model(tokenizer=tokenizer, **ar_cfg)
        finally:
            transformers.AutoConfig.from_pretrained = orig_from_pretrained

        ckpt = torch.load(str(sk_ckpt), map_location="cpu", weights_only=False)
        sd = _strip_lightning_prefix(ckpt.get("state_dict", ckpt))
        ar_model.load_state_dict(sd, strict=False)
        del ckpt, sd

        device = torch.device(self._device)
        ar_model = ar_model.to(device).eval()

        _emit(status_cb, f"Predicting 3D skeleton ({num_beams} beams)...")
        _emit_prog(progress_cb, 3, 5, "Predicting 3D skeleton")

        torch.manual_seed(seed)
        v_t = torch.from_numpy(pts).to(device)
        n_t = torch.from_numpy(nrms).to(device)

        with torch.inference_mode():
            if device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    detok = ar_model.generate(
                        vertices=v_t,
                        normals=n_t,
                        cls="articulationxl",
                        max_new_tokens=1024,
                        num_return_sequences=1,
                        num_beams=max(1, int(num_beams)),
                        do_sample=True,
                        top_k=5,
                        top_p=0.95,
                        repetition_penalty=3.0,
                        temperature=1.2,
                    )
            else:
                detok = ar_model.generate(
                    vertices=v_t,
                    normals=n_t,
                    cls="articulationxl",
                    max_new_tokens=1024,
                    num_return_sequences=1,
                    num_beams=max(1, int(num_beams)),
                )

        joints = np.asarray(detok.joints, dtype=np.float32)
        parents_raw = detok.parents
        parents = np.array([-1 if (p is None or int(p) < 0) else int(p) for p in parents_raw], dtype=np.int32)
        names = (
            list(detok.names)
            if getattr(detok, "names", None) is not None and len(detok.names) == len(joints)
            else [f"Bone_{i:02d}" for i in range(len(joints))]
        )

        # Free Stage 1 model immediately so Stage 2 gets full 8 GB VRAM
        del ar_model, v_t, n_t
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if len(joints) == 0:
            raise RuntimeError("UniRig skeleton stage produced 0 joints. Try a different seed or cleaner mesh.")
        return joints, parents, names

    def _run_skinning_stage(
        self,
        norm_verts: np.ndarray,
        normals: np.ndarray,
        joints: np.ndarray,
        parents: np.ndarray,
        skin_sample_verts: int,
        status_cb: StatusCallback | None,
        progress_cb: ProgressCallback | None,
    ) -> np.ndarray:
        import torch
        import yaml
        from box import Box
        from scipy.spatial import cKDTree

        self._ensure_vendor_path()
        from src.model.parse import get_model

        skin_ckpt = self.skin_ckpt_path()
        if not skin_ckpt.is_file():
            raise FileNotFoundError(
                f"UniRig skinning checkpoint not found at {skin_ckpt}.\n"
                "Open the Models tab → RIGGING → UniRig and click Quick Download."
            )

        _emit(status_cb, "Loading UniRig Skinning model (PTv3 + Michelangelo)...")
        _emit_prog(progress_cb, 4, 5, "Predicting skinning weights")

        skin_cfg = Box(
            yaml.safe_load(
                (UNIRIG_VENDOR_DIR / "configs" / "model" / "unirig_skin.yaml").read_text(encoding="utf-8")
            )
        )
        skin_model = get_model(tokenizer=None, **skin_cfg)

        ckpt = torch.load(str(skin_ckpt), map_location="cpu", weights_only=False)
        sd = _strip_lightning_prefix(ckpt.get("state_dict", ckpt))
        skin_model.load_state_dict(sd, strict=False)
        del ckpt, sd

        device = torch.device(self._device)
        skin_model = skin_model.to(device).eval()

        # Subsample vertices if requested (0 = full mesh), then transfer back via distance-weighted kNN
        n_full = len(norm_verts)
        max_skin_verts = int(skin_sample_verts)
        if max_skin_verts > 0 and n_full > max_skin_verts:
            rng = np.random.default_rng(42)
            sub_idx = np.sort(rng.choice(n_full, size=max_skin_verts, replace=False))
            work_v = norm_verts[sub_idx]
            work_n = normals[sub_idx]
        else:
            sub_idx = None
            work_v = norm_verts
            work_n = normals

        n_work = len(work_v)
        n_j = len(joints)
        tails = _compute_tails(joints, parents)
        voxel_skin = _compute_bone_proximity_prior(work_v, joints, tails)

        batch = {
            "num_bones": torch.tensor([n_j], dtype=torch.long, device=device),
            "vertices": torch.from_numpy(work_v).unsqueeze(0).to(device),
            "normals": torch.from_numpy(work_n).unsqueeze(0).to(device),
            "joints": torch.from_numpy(joints).unsqueeze(0).to(device),
            "tails": torch.from_numpy(tails).unsqueeze(0).to(device),
            "voxel_skin": torch.from_numpy(voxel_skin).unsqueeze(0).to(device),
            "parents": torch.from_numpy(parents).unsqueeze(0).to(dtype=torch.long, device=device),
            "offset": torch.tensor([n_work], dtype=torch.long, device=device),
        }

        with torch.inference_mode():
            pred, _ = skin_model._get_predict(batch)
            weights_work = pred[0, :, :n_j].detach().float().cpu().numpy()

        del skin_model, batch, pred
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Transfer back to full mesh vertices via inverse-distance weighted kNN (smooth boundaries)
        if sub_idx is not None:
            tree = cKDTree(work_v)
            k_nn = min(6, len(work_v))
            dists, nn = tree.query(norm_verts, k=k_nn, workers=-1)
            if k_nn == 1:
                weights_full = weights_work[nn]
            else:
                inv_d = 1.0 / np.maximum(dists, 1e-6)
                inv_d = inv_d / inv_d.sum(axis=-1, keepdims=True)
                weights_full = np.einsum("vk,vkj->vj", inv_d, weights_work[nn]).astype(np.float32)
        else:
            weights_full = weights_work

        # Normalize per vertex
        weights_full = np.maximum(weights_full, 0.0)
        weights_full = weights_full / np.maximum(weights_full.sum(axis=-1, keepdims=True), 1e-8)
        return weights_full.astype(np.float32)

    def rig(
        self,
        request: RigRequest,
        status_cb: StatusCallback | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> RigResult:
        """Run full UniRig auto-rigging pipeline and export a rigged .glb."""
        import time

        t0 = time.perf_counter()
        _emit(status_cb, f"Loading {request.mesh_path.name}...")
        _emit_prog(progress_cb, 0, 5, "Loading 3D character")

        src: SourceMeshInfo = load_source_mesh_info(request.mesh_path)
        norm_v, center, scale = self._normalize_mesh(src.vertices)

        norm_joints, parents, names = self._run_skeleton_stage(
            norm_verts=norm_v,
            faces=src.faces,
            num_beams=request.num_beams,
            seed=request.seed,
            status_cb=status_cb,
            progress_cb=progress_cb,
        )

        raw_skin_weights: np.ndarray | None = None
        skin_weights: np.ndarray | None = None
        if request.predict_skinning:
            raw_skin_weights = self._run_skinning_stage(
                norm_verts=norm_v,
                normals=src.normals,
                joints=norm_joints,
                parents=parents,
                skin_sample_verts=request.skin_sample_verts,
                status_cb=status_cb,
                progress_cb=progress_cb,
            )
            skin_weights = postprocess_skin_weights(
                weights=raw_skin_weights,
                faces=src.faces,
                smooth_passes=request.skin_smooth_passes,
                max_influences=request.skin_max_influences,
                prune_threshold=request.skin_prune_threshold,
            )

        # Un-normalize joints back to original mesh world space
        world_joints = (norm_joints * scale + center).astype(np.float32)

        _emit_prog(progress_cb, 5, 5, "Complete")
        elapsed = time.perf_counter() - t0
        return RigResult(
            source_stem=request.mesh_path.stem[:40],
            output_glb_path=None,
            vertices=src.vertices,
            normals=src.normals,
            faces=src.faces,
            joints=world_joints,
            parents=parents,
            joint_names=names,
            skin_weights=skin_weights,
            raw_skin_weights=raw_skin_weights,
            uvs=src.uvs,
            pbr_maps=src.pbr_maps,
            elapsed_sec=elapsed,
        )

    def unload(self) -> None:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
