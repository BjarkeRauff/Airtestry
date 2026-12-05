"""Pure-PyTorch Windows/Blackwell compatibility shims for UniRig native extensions.

Provides drop-in pure-PyTorch GPU implementations of the exact subset of:
- ``torch_scatter`` (``segment_csr``)
- ``torch_cluster`` (``fps``)
- ``flash_attn`` (``MHA`` and ``flash_attn_varlen_qkvpacked_func`` via PyTorch SDPA)
- ``spconv.pytorch`` (``SparseConvTensor``, ``SubMConv3d``, ``is_spconv_module``)

This allows VAST-AI/UniRig to run natively on Windows 11 + CUDA 12.8 (RTX 5060 Blackwell)
with zero C++ extension compilation and zero Blender/Open3D/pyrender dependency.
"""

from __future__ import annotations

import importlib.machinery
import math
import sys
import types
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. torch_scatter shim (segment_csr)
# ---------------------------------------------------------------------------


def _segment_csr(
    src: torch.Tensor,
    indptr: torch.Tensor,
    out: torch.Tensor | None = None,
    reduce: str = "sum",
) -> torch.Tensor:
    """Pure-PyTorch equivalent of ``torch_scatter.segment_csr``."""
    indptr = indptr.to(device=src.device, dtype=torch.long)
    num_segments = int(indptr.numel()) - 1
    if num_segments <= 0:
        return src.new_zeros((0, *src.shape[1:]))

    counts = (indptr[1:] - indptr[:-1]).clamp(min=0)
    seg_ids = torch.repeat_interleave(
        torch.arange(num_segments, device=src.device, dtype=torch.long),
        counts,
    )

    if reduce == "min":
        reduce_op = "amin"
        init_val = float("inf") if src.is_floating_point() else torch.iinfo(src.dtype).max
    elif reduce == "max":
        reduce_op = "amax"
        init_val = float("-inf") if src.is_floating_point() else torch.iinfo(src.dtype).min
    elif reduce == "mean":
        reduce_op = "mean"
        init_val = 0
    else:
        reduce_op = "sum"
        init_val = 0

    if out is None:
        out = torch.full((num_segments, *src.shape[1:]), init_val, dtype=src.dtype, device=src.device)

    idx = seg_ids
    while idx.ndim < src.ndim:
        idx = idx.unsqueeze(-1)
    idx = idx.expand_as(src)

    out.scatter_reduce_(0, idx, src, reduce=reduce_op, include_self=False)
    # Zero-fill empty segments if any
    empty = counts == 0
    if empty.any():
        out[empty] = 0
    return out


# ---------------------------------------------------------------------------
# 2. torch_cluster shim (fps: Farthest Point Sampling)
# ---------------------------------------------------------------------------


def _fps(
    src: torch.Tensor,
    batch: torch.Tensor | None = None,
    ratio: float = 0.5,
    random_start: bool = True,
) -> torch.Tensor:
    """Pure-PyTorch GPU farthest point sampling matching ``torch_cluster.fps``."""
    device = src.device
    n_total = src.shape[0]
    if batch is None:
        batch = torch.zeros(n_total, dtype=torch.long, device=device)

    unique_batches = torch.unique(batch, sorted=True)
    selected_all: list[torch.Tensor] = []

    for b in unique_batches:
        mask = batch == b
        idx_global = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        pts = src[idx_global].float()
        n = pts.shape[0]
        m = max(1, min(n, int(math.ceil(n * float(ratio)))))

        if m >= n:
            selected_all.append(idx_global)
            continue

        centroids = torch.empty(m, dtype=torch.long, device=device)
        distances = torch.full((n,), float("inf"), dtype=torch.float32, device=device)
        farthest = int(torch.randint(0, n, (1,), device=device).item()) if random_start else 0

        for i in range(m):
            centroids[i] = farthest
            centroid = pts[farthest].unsqueeze(0)
            dist = ((pts - centroid) ** 2).sum(dim=-1)
            distances = torch.minimum(distances, dist)
            farthest = int(torch.argmax(distances).item())

        selected_all.append(idx_global[centroids])

    return torch.cat(selected_all, dim=0)


# ---------------------------------------------------------------------------
# 3. flash_attn shim (SDPA-backed MHA + varlen qkvpacked)
# ---------------------------------------------------------------------------


class _SDPAMHA(nn.Module):
    """Checkpoint-compatible replacement for ``flash_attn.modules.mha.MHA`` using PyTorch SDPA."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_heads_kv: int | None = None,
        cross_attn: bool = False,
        qkv_proj_bias: bool = True,
        out_proj_bias: bool = True,
        dropout: float = 0.0,
        causal: bool = False,
        **_kwargs: Any,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_heads_kv = num_heads_kv or num_heads
        self.head_dim = embed_dim // num_heads
        self.cross_attn = cross_attn
        self.dropout = dropout
        self.causal = causal

        if cross_attn:
            self.Wq = nn.Linear(embed_dim, embed_dim, bias=qkv_proj_bias)
            self.Wkv = nn.Linear(embed_dim, 2 * self.num_heads_kv * self.head_dim, bias=qkv_proj_bias)
        else:
            self.Wqkv = nn.Linear(embed_dim, embed_dim + 2 * self.num_heads_kv * self.head_dim, bias=qkv_proj_bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=out_proj_bias)

    def forward(
        self,
        x: torch.Tensor,
        x_kv: torch.Tensor | None = None,
        **_kwargs: Any,
    ) -> torch.Tensor:
        bsz, seq_q, _ = x.shape
        if self.cross_attn:
            assert x_kv is not None
            seq_kv = x_kv.shape[1]
            q = self.Wq(x).view(bsz, seq_q, self.num_heads, self.head_dim).transpose(1, 2)
            kv = self.Wkv(x_kv).view(bsz, seq_kv, 2, self.num_heads_kv, self.head_dim)
            k = kv[:, :, 0].transpose(1, 2)
            v = kv[:, :, 1].transpose(1, 2)
        else:
            qkv = self.Wqkv(x).view(bsz, seq_q, 3, self.num_heads, self.head_dim)
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=self.causal,
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_q, self.embed_dim)
        return self.out_proj(out)


def _flash_attn_varlen_qkvpacked_func(
    qkv: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    **_kwargs: Any,
) -> torch.Tensor:
    """Pure-PyTorch SDPA equivalent of ``flash_attn.flash_attn_varlen_qkvpacked_func``."""
    # qkv: (Total, 3, H, D)
    total, _, heads, head_dim = qkv.shape
    seqlens = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
    out = torch.empty((total, heads, head_dim), dtype=qkv.dtype, device=qkv.device)

    # Fast path when all chunks have equal length (common in PTv3 serialized patches!)
    if len(seqlens) > 0 and all(s == seqlens[0] for s in seqlens) and seqlens[0] > 0:
        n_chunks = len(seqlens)
        s = seqlens[0]
        qkv_b = qkv.view(n_chunks, s, 3, heads, head_dim)
        q = qkv_b[:, :, 0].transpose(1, 2)  # (B, H, S, D)
        k = qkv_b[:, :, 1].transpose(1, 2)
        v = qkv_b[:, :, 2].transpose(1, 2)
        res = F.scaled_dot_product_attention(
            q, k, v, dropout_p=dropout_p, is_causal=causal, scale=softmax_scale
        )
        return res.transpose(1, 2).contiguous().view(total, heads, head_dim)

    # General variable-length fallback
    offset = 0
    for s in seqlens:
        if s <= 0:
            continue
        chunk = qkv[offset : offset + s]  # (S, 3, H, D)
        q = chunk[:, 0].transpose(0, 1).unsqueeze(0)  # (1, H, S, D)
        k = chunk[:, 1].transpose(0, 1).unsqueeze(0)
        v = chunk[:, 2].transpose(0, 1).unsqueeze(0)
        res = F.scaled_dot_product_attention(
            q, k, v, dropout_p=dropout_p, is_causal=causal, scale=softmax_scale
        )
        out[offset : offset + s] = res.squeeze(0).transpose(0, 1)
        offset += s
    return out


# ---------------------------------------------------------------------------
# 4. spconv.pytorch shim (SparseConvTensor + exact SubMConv3d on GPU)
# ---------------------------------------------------------------------------


class _SparseConvTensor:
    """Minimal pure-PyTorch equivalent of ``spconv.pytorch.SparseConvTensor``."""

    def __init__(
        self,
        features: torch.Tensor,
        indices: torch.Tensor,
        spatial_shape: list[int] | tuple[int, int, int],
        batch_size: int,
    ) -> None:
        self.features = features
        self.indices = indices.to(dtype=torch.int32)
        self.spatial_shape = list(spatial_shape)
        self.batch_size = int(batch_size)
        self._hash_cache: dict[str, Any] = {}

    def replace_feature(self, feature: torch.Tensor) -> "_SparseConvTensor":
        out = _SparseConvTensor(feature, self.indices, self.spatial_shape, self.batch_size)
        out._hash_cache = self._hash_cache
        return out


class _SparseModule(nn.Module):
    """Base class for pure-PyTorch spconv modules."""


class _SubMConv3d(_SparseModule):
    """Exact pure-PyTorch GPU Submanifold 3D Convolution matching spconv v2 weights.

    Weight layout matches spconv v2 checkpoints: ``(out_channels, kD, kH, kW, in_channels)``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int] = 3,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        indice_key: str | None = None,
        **_kwargs: Any,
    ) -> None:
        super().__init__()
        if isinstance(kernel_size, int):
            ks = (kernel_size, kernel_size, kernel_size)
        else:
            ks = tuple(int(k) for k in kernel_size)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = ks
        self.indice_key = indice_key

        self.weight = nn.Parameter(
            torch.empty((out_channels, ks[0], ks[1], ks[2], in_channels))
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter("bias", None)
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    @staticmethod
    def _pack_coords(coords: torch.Tensor) -> torch.Tensor:
        """Pack (N, 4) int32 [b, x, y, z] into unique int64 keys for fast GPU binary search."""
        c = coords.to(torch.int64)
        # Shift spatial coords by +2^15 so negative neighbor queries never collide
        b = c[:, 0]
        x = c[:, 1] + 32768
        y = c[:, 2] + 32768
        z = c[:, 3] + 32768
        return (b << 48) | (x << 32) | (y << 16) | z

    def forward(self, x: _SparseConvTensor) -> _SparseConvTensor:
        feats = x.features  # (N, C_in)
        coords = x.indices  # (N, 4) int32 [b, x, y, z]
        n = feats.shape[0]
        device = feats.device

        # Cache sorted coordinate keys per SparseConvTensor so repeated SubMConv3d blocks reuse them
        if "sorted_keys" not in x._hash_cache:
            keys = self._pack_coords(coords)
            sorted_keys, sort_perm = torch.sort(keys)
            x._hash_cache["sorted_keys"] = sorted_keys
            x._hash_cache["sort_perm"] = sort_perm
        else:
            sorted_keys = x._hash_cache["sorted_keys"]
            sort_perm = x._hash_cache["sort_perm"]

        kd, kh, kw = self.kernel_size
        hd, hh, hw = kd // 2, kh // 2, kw // 2

        w = self.weight.to(dtype=feats.dtype)
        out = feats.new_zeros((n, self.out_channels))

        # Center tap (0, 0, 0) always matches self -> single GEMM
        out = out + F.linear(feats, w[:, hd, hh, hw, :])

        # Off-center taps: lookup matching neighbors via GPU searchsorted
        for dx in range(-hd, hd + 1):
            for dy in range(-hh, hh + 1):
                for dz in range(-hw, hw + 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    # Neighbor at coords - (dx, dy, dz) contributes to center with kernel(dx+hd, dy+hh, dz+hw)
                    nb_coords = coords.clone()
                    nb_coords[:, 1] -= dx
                    nb_coords[:, 2] -= dy
                    nb_coords[:, 3] -= dz
                    q_keys = self._pack_coords(nb_coords)
                    pos = torch.searchsorted(sorted_keys, q_keys)
                    pos_clamped = pos.clamp(max=max(0, n - 1))
                    valid = (pos < n) & (sorted_keys[pos_clamped] == q_keys)
                    if not valid.any():
                        continue
                    dst_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
                    src_idx = sort_perm[pos_clamped[dst_idx]]
                    w_tap = w[:, dx + hd, dy + hh, dz + hw, :]
                    out[dst_idx] += F.linear(feats[src_idx], w_tap)

        if self.bias is not None:
            out = out + self.bias.to(dtype=feats.dtype)

        return x.replace_feature(out)


def _make_shim_module(name: str, *, is_package: bool = False) -> types.ModuleType:
    """Create a ModuleType with a valid ModuleSpec so importlib.util.find_spec() never raises."""
    mod = types.ModuleType(name)
    mod.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=is_package)
    if is_package:
        mod.__path__ = []
    return mod


def install_unirig_compat_shims() -> None:
    """Register pure-PyTorch shims into sys.modules if native extensions are absent."""
    # 0a. addict.Dict fallback
    if "addict" not in sys.modules:
        try:
            import addict  # noqa: F401
        except ImportError:
            class _AttrDict(dict):
                def __getattr__(self, key: str) -> Any:
                    try:
                        return self[key]
                    except KeyError as exc:
                        raise AttributeError(key) from exc

                def __setattr__(self, key: str, value: Any) -> None:
                    self[key] = value

            ad_mod = _make_shim_module("addict")
            ad_mod.Dict = _AttrDict  # type: ignore[attr-defined]
            sys.modules["addict"] = ad_mod

    # 0b. lightning.pytorch -> pytorch_lightning alias (if only pytorch_lightning is installed)
    if "lightning" not in sys.modules:
        try:
            import lightning  # noqa: F401
        except ImportError:
            try:
                import pytorch_lightning as pl

                l_mod = _make_shim_module("lightning", is_package=True)
                l_mod.pytorch = pl  # type: ignore[attr-defined]
                l_mod.LightningModule = pl.LightningModule  # type: ignore[attr-defined]
                sys.modules["lightning"] = l_mod
                sys.modules["lightning.pytorch"] = pl
            except ImportError:
                pass

    # 1. torch_scatter
    if "torch_scatter" not in sys.modules:
        try:
            import torch_scatter  # noqa: F401
        except ImportError:
            mod = _make_shim_module("torch_scatter")
            mod.segment_csr = _segment_csr  # type: ignore[attr-defined]
            sys.modules["torch_scatter"] = mod

    # 2. torch_cluster
    if "torch_cluster" not in sys.modules:
        try:
            import torch_cluster  # noqa: F401
        except ImportError:
            mod = _make_shim_module("torch_cluster")
            mod.fps = _fps  # type: ignore[attr-defined]
            sys.modules["torch_cluster"] = mod

    # 3. flash_attn + flash_attn.modules.mha
    if "flash_attn" not in sys.modules:
        try:
            import flash_attn  # noqa: F401
        except ImportError:
            fa = _make_shim_module("flash_attn", is_package=True)
            fa.__version__ = "2.6.0"  # type: ignore[attr-defined]
            fa.flash_attn_varlen_qkvpacked_func = _flash_attn_varlen_qkvpacked_func  # type: ignore[attr-defined]
            fa_mods = _make_shim_module("flash_attn.modules", is_package=True)
            fa_mha = _make_shim_module("flash_attn.modules.mha")
            fa_mha.MHA = _SDPAMHA  # type: ignore[attr-defined]
            fa.modules = fa_mods  # type: ignore[attr-defined]
            fa_mods.mha = fa_mha  # type: ignore[attr-defined]
            sys.modules["flash_attn"] = fa
            sys.modules["flash_attn.modules"] = fa_mods
            sys.modules["flash_attn.modules.mha"] = fa_mha

    # 4. spconv + spconv.pytorch + spconv.pytorch.modules
    if "spconv" not in sys.modules:
        try:
            import spconv.pytorch  # noqa: F401
        except ImportError:
            sp = _make_shim_module("spconv", is_package=True)
            sp_pt = _make_shim_module("spconv.pytorch", is_package=True)
            sp_mods = _make_shim_module("spconv.pytorch.modules")
            sp_mods.is_spconv_module = lambda m: isinstance(m, _SparseModule)  # type: ignore[attr-defined]
            sp_pt.SparseConvTensor = _SparseConvTensor  # type: ignore[attr-defined]
            sp_pt.SubMConv3d = _SubMConv3d  # type: ignore[attr-defined]
            sp_pt.SparseModule = _SparseModule  # type: ignore[attr-defined]
            sp_pt.modules = sp_mods  # type: ignore[attr-defined]
            sp.pytorch = sp_pt  # type: ignore[attr-defined]
            sys.modules["spconv"] = sp
            sys.modules["spconv.pytorch"] = sp_pt
            sys.modules["spconv.pytorch.modules"] = sp_mods
