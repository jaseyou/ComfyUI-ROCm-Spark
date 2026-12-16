from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Optional, Sequence, Tuple

import torch

_LIB: Optional[ctypes.CDLL] = None
_LIB_LOAD_ERR: Optional[str] = None
_ORDER_CACHE: dict[tuple, Tuple[torch.Tensor, torch.Tensor, int]] = {}

# 自动 GPU 缓存阈值：仅在剩余显存充足时将 perm 驻留 GPU，确保绝不挤占 VAE 或触发 OOM
_AUTO_GPU_MIN_FREE_BYTES = int(3.0 * (1024**3))
_AUTO_GPU_MAX_CACHE_BYTES = int(1.0 * (1024**3))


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

    if hasattr(lib, "rocm_spark_dense_workspace_bytes") and hasattr(lib, "rocm_spark_attend_dense"):
        lib.rocm_spark_dense_workspace_bytes.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.rocm_spark_dense_workspace_bytes.restype = ctypes.c_size_t
        lib.rocm_spark_attend_dense.argtypes = [
            ctypes.c_void_p,  # q
            ctypes.c_void_p,  # k
            ctypes.c_void_p,  # v
            ctypes.c_longlong,  # row_stride
            ctypes.c_longlong,  # head_stride
            ctypes.c_int,  # rows
            ctypes.c_int,  # heads
            ctypes.c_void_p,  # workspace
            ctypes.c_size_t,  # ws_bytes
            ctypes.c_void_p,  # out
            ctypes.c_void_p,  # hip_stream
        ]
        lib.rocm_spark_attend_dense.restype = ctypes.c_int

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


def _ranges_from_indices(indices: Sequence[int]) -> Tuple[Tuple[int, int], ...]:
    """将有序索引列表压缩为紧凑区间元组，加速缓存签名与 GPU 向量化构建。"""
    if not indices:
        return ()
    ranges: list[Tuple[int, int]] = []
    start = prev = int(indices[0])
    for idx in indices[1:]:
        v = int(idx)
        if v == prev + 1:
            prev = v
        else:
            ranges.append((start, prev + 1))
            start = prev = v
    ranges.append((start, prev + 1))
    return tuple(ranges)


def _build_order_and_samples(
    rows: int,
    heads: int,
    video_row_ranges: Optional[Tuple[Tuple[int, int], ...]],
    video_row_indices: Optional[Sequence[int]],
    grid_3d: Optional[Tuple[int, int, int]],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """构建并缓存 [heads, rows] int32 order 表与 [video_tokens // 64] int32 Hilbert 采样表。

    相比 v1：直接以轻量区间元组做缓存键并用纯 GPU 向量化构造 order，
    彻底消除每层 7 万元素的 Python list/set 构造成本（查表耗时 < 2 微秒）。
    """
    dev_idx = device.index if device.index is not None else 0

    if video_row_ranges is not None:
        raw_len = sum(stop - start for start, stop in video_row_ranges)
        video_tokens = (raw_len // 64) * 64
        sig = (dev_idx, rows, heads, video_tokens, "ranges", video_row_ranges, grid_3d)
    elif video_row_indices is not None:
        v_raw = len(video_row_indices)
        video_tokens = (v_raw // 64) * 64
        # 仅在首次构造时检查连续性，命中缓存后零开销
        first_v = int(video_row_indices[0]) if v_raw > 0 else -1
        last_v = int(video_row_indices[video_tokens - 1]) if video_tokens > 0 else -1
        is_contig = video_tokens > 0 and (last_v - first_v + 1 == video_tokens)
        if is_contig:
            sig = (dev_idx, rows, heads, video_tokens, "ranges", ((first_v, last_v + 1),), grid_3d)
            video_row_ranges = ((first_v, last_v + 1),)
        else:
            sig = (dev_idx, rows, heads, video_tokens, "idx", first_v, last_v, v_raw, grid_3d)
    else:
        video_tokens = (rows // 64) * 64
        sig = (dev_idx, rows, heads, video_tokens, "linear", grid_3d)

    cached = _ORDER_CACHE.get(sig)
    if cached is not None:
        return cached

    if len(_ORDER_CACHE) >= 8:
        _ORDER_CACHE.clear()

    lib = _load_lib()

    if video_row_ranges is not None:
        # 裁剪到 64 整块对齐的 video_tokens，余数和其它段全部归入全稠密尾段
        sparse_parts: list[torch.Tensor] = []
        dense_parts: list[torch.Tensor] = []
        rem = video_tokens
        cursor = 0
        for start, stop in video_row_ranges:
            if start > cursor:
                dense_parts.append(torch.arange(cursor, start, dtype=torch.int32, device=device))
            take = min(rem, stop - start)
            if take > 0:
                sparse_parts.append(torch.arange(start, start + take, dtype=torch.int32, device=device))
                rem -= take
            if start + take < stop:
                dense_parts.append(torch.arange(start + take, stop, dtype=torch.int32, device=device))
            cursor = max(cursor, stop)
        if cursor < rows:
            dense_parts.append(torch.arange(cursor, rows, dtype=torch.int32, device=device))
        row_t = torch.cat(sparse_parts + dense_parts, dim=0)
    elif video_row_indices is not None:
        sparse_idx = [int(x) for x in video_row_indices[:video_tokens]]
        sparse_set = set(sparse_idx)
        dense_idx = [i for i in range(rows) if i not in sparse_set]
        row_t = torch.tensor(sparse_idx + dense_idx, dtype=torch.int32, device=device)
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
    samples_gpu = samples_cpu.to(device=device, non_blocking=False)

    res = (order_gpu, samples_gpu, video_tokens)
    _ORDER_CACHE[sig] = res
    return res


def clear_caches() -> None:
    _ORDER_CACHE.clear()


def _should_store_perm_on_gpu(
    device: torch.device,
    perm_bytes: int,
    perm_cache_mode: str,
    gpu_cached_bytes: int,
) -> bool:
    if perm_cache_mode == "gpu":
        return True
    if perm_cache_mode == "pinned_cpu":
        return False
    # auto 模式：余量充足（>= 3 GiB）且缓存总量 < 1 GiB 时零拷贝驻留 GPU，否则自动退回锁页主机异步 DMA
    if gpu_cached_bytes + perm_bytes > _AUTO_GPU_MAX_CACHE_BYTES:
        return False
    try:
        free_bytes, _ = torch.cuda.mem_get_info(device)
        return free_bytes >= _AUTO_GPU_MIN_FREE_BYTES + perm_bytes
    except Exception:
        return False


def spark_attention_bf16(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    topk: float = 0.20,
    video_row_indices: Optional[Sequence[int]] = None,
    grid_3d: Optional[Tuple[int, int, int]] = None,
    cached_perm_cpu: Optional[torch.Tensor] = None,
    *,
    video_row_ranges: Optional[Tuple[Tuple[int, int], ...]] = None,
    perm_cache_mode: str = "auto",
    gpu_cached_bytes: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """在 ROCm (gfx1201/gfx1100) 上执行零拷贝原生 v_wmma Spark 稀疏注意力（v2 极速版）。

    参数：
        q, k, v: 形状 [B, H, N, 128] 的 BF16 GPU 张量（支持交错 QKV 非连续视图零拷贝直传）。
        topk: 稀疏路由保留的块比例 (0, 1)，典型值 0.20。
        video_row_indices / video_row_ranges: 若给定，这些行走 Spark 稀疏路由，其余行（文本/音频/参考）走全稠密。
        grid_3d: 视频 3D 网格 (T, H_patch, W_patch)，用于 3D Hilbert 曲线采样。
        cached_perm_cpu: 已缓存的 [B, H, video_tokens] int32 置换表（支持 GPU 零拷贝或锁页主机异步 DMA）。
        perm_cache_mode: "auto"（显存宽裕时驻留 GPU 零拷贝，紧凑时自动锁页主机异步 DMA）/ "pinned_cpu" / "gpu"。
        gpu_cached_bytes: 调用方当前已驻留 GPU 的置换表总字节数，用于 auto 模式限额控制。
    返回：
        (out, perm_cached): out 形状为 [B, N, H * 128]（BF16），可直接送入 out_proj。
    """
    lib = _load_lib()
    assert q.ndim == 4 and k.ndim == 4 and v.ndim == 4
    bsz, heads, rows, head_dim = q.shape
    assert head_dim == 128, f"ROCm Spark 仅支持 head_dim=128，当前为 {head_dim}"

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
        rows, heads, video_row_ranges, video_row_indices, grid_3d, device
    )
    if video_tokens < 128:
        raise ValueError(f"video_tokens={video_tokens} 过小，至少需要 128（2 个 64-token 块）")

    ws_bytes = int(lib.rocm_spark_workspace_bytes(rows, heads, video_tokens))
    if ws_bytes <= 0:
        err = lib.rocm_spark_last_error().decode("utf-8", errors="ignore")
        raise RuntimeError(f"rocm_spark_workspace_bytes failed: {err}")

    workspace = torch.empty(ws_bytes, dtype=torch.uint8, device=device)
    out = torch.empty((bsz, rows, heads * head_dim), dtype=torch.bfloat16, device=device)
    stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)

    reuse = cached_perm_cpu is not None and tuple(cached_perm_cpu.shape) == (bsz, heads, video_tokens)
    perm_bytes = bsz * heads * video_tokens * 4

    if reuse:
        cached_on_gpu = cached_perm_cpu.is_cuda and cached_perm_cpu.device == device and cached_perm_cpu.is_contiguous()
        perm_gpu = None if cached_on_gpu else torch.empty((heads, video_tokens), dtype=torch.int32, device=device)
        new_perms = cached_perm_cpu
    else:
        store_gpu = _should_store_perm_on_gpu(device, perm_bytes, perm_cache_mode, gpu_cached_bytes)
        if store_gpu:
            new_perms = torch.empty((bsz, heads, video_tokens), dtype=torch.int32, device=device)
            perm_gpu = None
        else:
            perm_gpu = torch.empty((heads, video_tokens), dtype=torch.int32, device=device)
            try:
                new_perms = torch.empty((bsz, heads, video_tokens), dtype=torch.int32, device="cpu", pin_memory=True)
            except Exception:
                new_perms = torch.empty((bsz, heads, video_tokens), dtype=torch.int32, device="cpu")
        cached_on_gpu = store_gpu

    for b in range(bsz):
        qb = q[b]
        kb = k[b]
        vb = v[b]
        ob = out[b]
        if reuse:
            if cached_on_gpu:
                cur_perm = cached_perm_cpu[b]
            else:
                # 锁页主机内存走异步 H2D DMA，零主机同步停顿
                perm_gpu.copy_(cached_perm_cpu[b], non_blocking=cached_perm_cpu.is_pinned())
                cur_perm = perm_gpu
        else:
            cur_perm = new_perms[b] if cached_on_gpu else perm_gpu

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
            cur_perm.data_ptr(),
            1 if reuse else 0,
            workspace.data_ptr(),
            ws_bytes,
            ob.data_ptr(),
            stream_ptr,
        )
        if rc != 0:
            err = lib.rocm_spark_last_error().decode("utf-8", errors="ignore")
            raise RuntimeError(f"rocm_spark_attend failed (rc={rc}): {err}")

        if not reuse and not cached_on_gpu:
            # 锁页主机内存异步 D2H 回写，流序内存池保障释放前完成 DMA，零 GPU 排空停顿
            new_perms[b].copy_(cur_perm, non_blocking=new_perms.is_pinned())

    return out, new_perms


def dense_attention_available() -> bool:
    if not is_available():
        return False
    lib = _load_lib()
    return hasattr(lib, "rocm_spark_dense_workspace_bytes") and hasattr(lib, "rocm_spark_attend_dense")


def dense_attention_bf16(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    """在 ROCm (gfx1201/gfx1100/gfx115x) 上执行原生零冲突 v_wmma 全稠密注意力。

    用于未前置 comfy-kitchen 时的 warmup 稠密步，避免掉回慢速且高显存占用的 PyTorch BF16 SDPA。
    输入 q, k, v: [B, H, N, 128] BF16 GPU 张量；返回 out: [B, N, H * 128] BF16 张量。
    """
    lib = _load_lib()
    if not (hasattr(lib, "rocm_spark_dense_workspace_bytes") and hasattr(lib, "rocm_spark_attend_dense")):
        raise RuntimeError("当前 libcomfy_rocm_spark.so 未包含 rocm_spark_attend_dense，请重新运行 build.sh 编译。")
    assert q.ndim == 4 and k.ndim == 4 and v.ndim == 4
    bsz, heads, rows, head_dim = q.shape
    assert head_dim == 128, f"ROCm Spark Dense 仅支持 head_dim=128，当前为 {head_dim}"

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

    ws_bytes = int(lib.rocm_spark_dense_workspace_bytes(rows, heads))
    if ws_bytes <= 0:
        err = lib.rocm_spark_last_error().decode("utf-8", errors="ignore")
        raise RuntimeError(f"rocm_spark_dense_workspace_bytes failed: {err}")

    workspace = torch.empty(ws_bytes, dtype=torch.uint8, device=device)
    out = torch.empty((bsz, rows, heads * head_dim), dtype=torch.bfloat16, device=device)
    stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)

    for b in range(bsz):
        rc = lib.rocm_spark_attend_dense(
            q[b].data_ptr(),
            k[b].data_ptr(),
            v[b].data_ptr(),
            row_stride,
            head_stride,
            rows,
            heads,
            workspace.data_ptr(),
            ws_bytes,
            out[b].data_ptr(),
            stream_ptr,
        )
        if rc != 0:
            err = lib.rocm_spark_last_error().decode("utf-8", errors="ignore")
            raise RuntimeError(f"rocm_spark_attend_dense failed (rc={rc}): {err}")

    return out
