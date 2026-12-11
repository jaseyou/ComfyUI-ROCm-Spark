from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional, Tuple

import torch

_LIB: Optional[ctypes.CDLL] = None
_LIB_LOAD_ERR: Optional[str] = None
_ORDER_CACHE: dict[Tuple[int, int, int, int, tuple], Tuple[torch.Tensor, torch.Tensor]] = {}


def _load_lib() -> ctypes.CDLL:
    global _LIB, _LIB_LOAD_ERR
    if _LIB is not None:
        return _LIB
    so_path = Path(__file__).resolve().parent / "libcomfy_rocm_spark.so"
    if not so_path.is_file():
        _LIB_LOAD_ERR = f"未找到编译产物 {so_path}，请先运行 build.sh 编译双架构共享库。"
        raise RuntimeError(_LIB_LOAD_ERR)
    lib = ctypes.CDLL(str(so_path))

    lib.rocm_spark_last_error.argtypes = []
    lib.rocm_spark_last_error.restype = ctypes.c_char_p

    lib.rocm_spark_workspace_bytes.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.rocm_spark_workspace_bytes.restype = ctypes.c_size_t

    lib.rocm_spark_hilbert_samples.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.rocm_spark_hilbert_samples.restype = ctypes.c_int

    lib.rocm_spark_attend.argtypes = [
        ctypes.c_void_p,  # q
        ctypes.c_void_p,  # k
        ctypes.c_void_p,  # v
        ctypes.c_longlong,  # row_stride
        ctypes.c_longlong,  # head_stride
        ctypes.c_int,  # rows
        ctypes.c_int,  # heads
        ctypes.c_int,  # video_tokens
        ctypes.c_float,  # topk
        ctypes.c_void_p,  # order
        ctypes.c_void_p,  # samples
        ctypes.c_void_p,  # perm_buf
        ctypes.c_int,  # reuse_perm
        ctypes.c_void_p,  # workspace
        ctypes.c_size_t,  # ws_bytes
        ctypes.c_void_p,  # out
        ctypes.c_void_p,  # hip_stream
    ]
    lib.rocm_spark_attend.restype = ctypes.c_int

    _LIB = lib
    return lib


def is_available() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        _load_lib()
        return True
    except Exception:
        return False


def _build_order_and_samples(
    rows: int,
    heads: int,
    video_row_indices: Optional[list[int]],
    grid_3d: Optional[Tuple[int, int, int]],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """构建并缓存 [heads, rows] int32 order 表与 [video_tokens // 64] int32 Hilbert 采样表。"""
    lib = _load_lib()
    if video_row_indices is not None:
        v_raw = len(video_row_indices)
        # 对齐至 64 整块（余数归入全稠密尾段，避免零散小块）
        video_tokens = (v_raw // 64) * 64
        sparse_idx = video_row_indices[:video_tokens]
        sparse_set = set(sparse_idx)
        dense_idx = [i for i in range(rows) if i not in sparse_set]
        order_1d = sparse_idx + dense_idx
        sig = (
            device.index or 0,
            rows,
            heads,
            video_tokens,
            (sparse_idx[0], sparse_idx[-1], grid_3d),
        )
    else:
        video_tokens = (rows // 64) * 64
        order_1d = None
        sig = (device.index or 0, rows, heads, video_tokens, ("linear", grid_3d))

    cached = _ORDER_CACHE.get(sig)
    if cached is not None:
        return cached[0], cached[1], video_tokens

    # 控制缓存上限，防止不同分辨率无限堆积
    if len(_ORDER_CACHE) > 8:
        _ORDER_CACHE.clear()

    if order_1d is not None:
        row_t = torch.tensor(order_1d, dtype=torch.int32, device=device)
    else:
        row_t = torch.arange(rows, dtype=torch.int32, device=device)
    order_gpu = row_t.unsqueeze(0).expand(heads, rows).contiguous()

    n_tiles = video_tokens // 64
    samples_cpu = torch.empty(n_tiles, dtype=torch.int32)
    if grid_3d is not None and (grid_3d[0] * grid_3d[1] * grid_3d[2] == video_tokens):
        gt, gh, gw = grid_3d
    else:
        gt, gh, gw = 1, 1, video_tokens

    rc = lib.rocm_spark_hilbert_samples(gt, gh, gw, samples_cpu.data_ptr(), n_tiles)
    if rc != n_tiles:
        err = lib.rocm_spark_last_error().decode("utf-8", errors="ignore")
        raise RuntimeError(f"rocm_spark_hilbert_samples failed (rc={rc}): {err}")
    samples_gpu = samples_cpu.to(device=device)

    _ORDER_CACHE[sig] = (order_gpu, samples_gpu)
    return order_gpu, samples_gpu, video_tokens


def clear_caches() -> None:
    _ORDER_CACHE.clear()


def spark_attention_bf16(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    topk: float = 0.20,
    video_row_indices: Optional[list[int]] = None,
    grid_3d: Optional[Tuple[int, int, int]] = None,
    cached_perm_cpu: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """在 ROCm (gfx1201/gfx1100) 上执行零拷贝原生 v_wmma Spark 稀疏注意力。

    参数：
        q, k, v: 形状 [B, H, N, 128] 的 BF16 GPU 张量（支持任意外层步距，只要最后一维连续且三者步距相同）。
        topk: 稀疏路由保留的块比例 (0, 1)，典型值 0.20。
        video_row_indices: 若给定（如 MiniMax-H3 视频段），这些行走 Spark 稀疏路由，其余行（文本/音频/参考）走全稠密。
        grid_3d: 视频 3D 网格 (T, H_patch, W_patch)，用于 3D Hilbert 曲线采样。
        cached_perm_cpu: 若提供，则直接复用该 [B, H, video_tokens] int32 置换表跳过 reblock。
    返回：
        (out, perm_cpu_or_gpu): out 形状为 [B, N, H * 128]（BF16），可直接送入 out_proj。
    """
    lib = _load_lib()
    assert q.ndim == 4 and k.ndim == 4 and v.ndim == 4
    bsz, heads, rows, head_dim = q.shape
    assert head_dim == 128, f"ROCm Spark 仅支持 head_dim=128，当前为 {head_dim}"

    # 统一 BF16 与步距检查（MiniMax-H3 的交错 QKV 视图天然满足，零拷贝）
    if q.dtype != torch.bfloat16:
        q = q.to(torch.bfloat16)
    if k.dtype != torch.bfloat16:
        k = k.to(torch.bfloat16)
    if v.dtype != torch.bfloat16:
        v = v.to(torch.bfloat16)

    if not (
        q.stride(3) == 1
        and k.stride(3) == 1
        and v.stride(3) == 1
        and q.stride(2) == k.stride(2) == v.stride(2)
        and q.stride(1) == k.stride(1) == v.stride(1)
    ):
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()

    row_stride = int(q.stride(2))
    head_stride = int(q.stride(1))
    device = q.device

    order_gpu, samples_gpu, video_tokens = _build_order_and_samples(
        rows, heads, video_row_indices, grid_3d, device
    )
    if video_tokens < 128:
        raise ValueError(f"video_tokens={video_tokens} 过小，至少需要 128（2 个 64-token 块）")

    ws_bytes = int(lib.rocm_spark_workspace_bytes(rows, heads, video_tokens))
    if ws_bytes <= 0:
        err = lib.rocm_spark_last_error().decode("utf-8", errors="ignore")
        raise RuntimeError(f"rocm_spark_workspace_bytes failed: {err}")

    # 走 PyTorch 显存池分配，用完自动归还、/free 时 100% 释放
    workspace = torch.empty(ws_bytes, dtype=torch.uint8, device=device)
    out = torch.empty((bsz, rows, heads * head_dim), dtype=torch.bfloat16, device=device)
    stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)

    reuse = cached_perm_cpu is not None and tuple(cached_perm_cpu.shape) == (bsz, heads, video_tokens)
    perm_gpu = torch.empty((heads, video_tokens), dtype=torch.int32, device=device)
    new_perms = None if reuse else torch.empty((bsz, heads, video_tokens), dtype=torch.int32, device="cpu")

    for b in range(bsz):
        qb = q[b]
        kb = k[b]
        vb = v[b]
        ob = out[b]
        if reuse:
            perm_gpu.copy_(cached_perm_cpu[b], non_blocking=False)
        rc = lib.rocm_spark_attend(
            qb.data_ptr(),
            kb.data_ptr(),
            vb.data_ptr(),
            row_stride,
            head_stride,
            rows,
            heads,
            video_tokens,
            float(topk),
            order_gpu.data_ptr(),
            samples_gpu.data_ptr(),
            perm_gpu.data_ptr(),
            1 if reuse else 0,
            workspace.data_ptr(),
            ws_bytes,
            ob.data_ptr(),
            stream_ptr,
        )
        if rc != 0:
            err = lib.rocm_spark_last_error().decode("utf-8", errors="ignore")
            raise RuntimeError(f"rocm_spark_attend failed (rc={rc}): {err}")
        if not reuse:
            new_perms[b].copy_(perm_gpu, non_blocking=False)

    return out, (cached_perm_cpu if reuse else new_perms)
