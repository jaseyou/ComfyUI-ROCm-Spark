from __future__ import annotations

import logging
import math
from typing import Any, Optional, Tuple

import torch

from . import spark_ops

logger = logging.getLogger("ComfyUI-ROCm-Spark")

_LAYOUT_PARSE_CACHE: dict[tuple, Tuple[Optional[Tuple[Tuple[int, int], ...]], Optional[Tuple[int, int, int]], int]] = {}


def _extract_minimax_h3_sparse_info(
    layout: Any, total_rows: int
) -> Tuple[Optional[Tuple[Tuple[int, int], ...]], Optional[Tuple[int, int, int]], int]:
    """解析并缓存 ComfyUI MiniMax-H3 的 PackedLayout，以紧凑区间元组切出视频稀疏段与 3D 网格，
    保证文本、音频、参考图、首尾帧条件全部留在全稠密尾段（零 Python 大列表构建，查表 < 2 微秒）。"""
    if layout is None:
        return None, None, (total_rows // 64) * 64
    segments = getattr(layout, "segments", None)
    if not segments:
        return None, None, (total_rows // 64) * 64

    sig_attr = getattr(layout, "signature", None)
    sig_key = tuple(int(x) for x in sig_attr) if sig_attr is not None else None
    try:
        seg_key = tuple(tuple(s) for s in segments)
    except Exception:
        seg_key = None

    cache_key = (total_rows, seg_key, sig_key) if seg_key is not None else None
    if cache_key is not None:
        hit = _LAYOUT_PARSE_CACHE.get(cache_key)
        if hit is not None:
            return hit

    video_ranges: list[Tuple[int, int]] = []
    v_raw = 0
    cursor = 0
    for seg in segments:
        if len(seg) == 3:
            start, stop, kind = int(seg[0]), int(seg[1]), seg[2]
            if kind == "video" and stop > start:
                if video_ranges and video_ranges[-1][1] == start:
                    video_ranges[-1] = (video_ranges[-1][0], stop)
                else:
                    video_ranges.append((start, stop))
                v_raw += stop - start
            cursor = max(cursor, stop)
        elif len(seg) == 2:
            kind, count = seg[0], int(seg[1])
            if kind == "video" and count > 0:
                if video_ranges and video_ranges[-1][1] == cursor:
                    video_ranges[-1] = (video_ranges[-1][0], cursor + count)
                else:
                    video_ranges.append((cursor, cursor + count))
                v_raw += count
            cursor += count
        else:
            return None, None, (total_rows // 64) * 64

    if cursor != total_rows or v_raw < 128:
        return None, None, (total_rows // 64) * 64

    grid_3d = None
    if sig_key is not None and len(sig_key) >= 4:
        _, lat_t, lat_h, lat_w = sig_key[0], sig_key[1], sig_key[2], sig_key[3]
        for ph, pw in ((lat_h // 2, lat_w // 2), ((lat_h + 1) // 2, (lat_w + 1) // 2)):
            if ph > 0 and pw > 0 and lat_t * ph * pw == v_raw:
                grid_3d = (lat_t, ph, pw)
                break

    v_tokens = (v_raw // 64) * 64
    res = (tuple(video_ranges), grid_3d, v_tokens)
    if cache_key is not None:
        if len(_LAYOUT_PARSE_CACHE) >= 32:
            _LAYOUT_PARSE_CACHE.clear()
        _LAYOUT_PARSE_CACHE[cache_key] = res
    return res


class _SparkRuntimeState:
    """每个模型克隆实例独立的运行时步数与置换表缓存。

    v2 宿主优化：
    1) 缓存 sigmas / sample_sigmas CPU 值，将每步 100 次 GPU->CPU 同步压到仅 1 次；
    2) 追踪 GPU 驻留字节数，并在最后一步自动逐层释放 GPU 置换表，确保 VAE 解码前 0 MiB 残留。
    """

    def __init__(self) -> None:
        self.last_sigma: Optional[float] = None
        self.step_idx: int = 0
        self.total_steps: int = 0
        self.last_shape_sig: Optional[tuple] = None
        self.perm_cache: dict[tuple, torch.Tensor] = {}
        self.gpu_cached_bytes: int = 0
        self.stats_sparse: int = 0
        self.stats_dense: int = 0
        self.logged_first_sparse: bool = False
        # 步数同步缓存：避免每层重复 .item() / .cpu().tolist()
        self._cached_sigmas_key: Optional[tuple] = None
        self._cached_sigma_val: float = 0.0
        self._cached_table_key: Optional[tuple] = None
        self._cached_steps_arr: Optional[list[float]] = None

    def clear_perms(self) -> None:
        self.perm_cache.clear()
        self.gpu_cached_bytes = 0

    def reset(self) -> None:
        self.last_sigma = None
        self.step_idx = 0
        self.total_steps = 0
        self.last_shape_sig = None
        self.clear_perms()
        self._cached_sigmas_key = None
        self._cached_table_key = None
        self._cached_steps_arr = None

    def store_perm(self, key: tuple, tensor: torch.Tensor) -> None:
        old = self.perm_cache.get(key)
        if old is not None and old.is_cuda:
            self.gpu_cached_bytes = max(0, self.gpu_cached_bytes - old.numel() * old.element_size())
        self.perm_cache[key] = tensor
        if tensor.is_cuda:
            self.gpu_cached_bytes += tensor.numel() * tensor.element_size()

    def evict_perm(self, key: tuple) -> None:
        old = self.perm_cache.pop(key, None)
        if old is not None and old.is_cuda:
            self.gpu_cached_bytes = max(0, self.gpu_cached_bytes - old.numel() * old.element_size())

    def _read_scalar_cached(self, sigmas: torch.Tensor, blk_idx: int) -> float:
        key = (id(sigmas), sigmas.data_ptr(), sigmas.storage_offset(), sigmas.device.type)
        if blk_idx > 0 and key == self._cached_sigmas_key:
            return self._cached_sigma_val
        val = float(sigmas.reshape(-1)[0].item())
        self._cached_sigmas_key = key
        self._cached_sigma_val = val
        return val

    def _read_table_cached(self, sample_sigmas: torch.Tensor) -> list[float]:
        key = (
            id(sample_sigmas),
            sample_sigmas.data_ptr(),
            sample_sigmas.storage_offset(),
            sample_sigmas.numel(),
            sample_sigmas.device.type,
        )
        if key == self._cached_table_key and self._cached_steps_arr is not None:
            return self._cached_steps_arr
        arr = sample_sigmas[:-1].detach().float().cpu().tolist()
        self._cached_table_key = key
        self._cached_steps_arr = arr
        return arr

    def resolve_step(self, transformer_options: dict, shape_sig: tuple) -> Tuple[int, int]:
        if self.last_shape_sig is not None and self.last_shape_sig != shape_sig:
            self.clear_perms()
        self.last_shape_sig = shape_sig

        sigmas = transformer_options.get("sigmas")
        if sigmas is None:
            return 0, 0
        blk_idx = int(transformer_options.get("block_index", -1))
        cur_sigma = self._read_scalar_cached(sigmas, blk_idx)

        sample_sigmas = transformer_options.get("sample_sigmas")
        if sample_sigmas is not None and sample_sigmas.numel() >= 2:
            steps_arr = self._read_table_cached(sample_sigmas)
            total_steps = len(steps_arr)
            self.total_steps = total_steps
            best_idx = min(range(total_steps), key=lambda i: abs(steps_arr[i] - cur_sigma))
            if best_idx == 0 and self.step_idx > 0:
                self.clear_perms()
                self.logged_first_sparse = False
            self.step_idx = best_idx
            self.last_sigma = cur_sigma
            return best_idx, total_steps

        if self.last_sigma is None or cur_sigma > self.last_sigma + 1e-5:
            self.step_idx = 0
            self.clear_perms()
            self.logged_first_sparse = False
        elif abs(cur_sigma - self.last_sigma) > 1e-5:
            self.step_idx += 1
        self.last_sigma = cur_sigma
        return self.step_idx, 0


class ApplyRocmSparkAttention:
    """零侵入 ComfyUI 节点：为 MiniMax-H3 及任意 head_dim=128 DiT 模型接入 ROCm 原生 v_wmma Spark 稀疏注意力。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "enabled": ("BOOLEAN", {"default": True}),
                "warmup_steps": (
                    "INT",
                    {
                        "default": 1,
                        "min": 0,
                        "max": 50,
                        "step": 1,
                        "tooltip": "前 N 个去噪步走原生全稠密高精度注意力稳住构图，后续步自动切换 ROCm Spark 稀疏加速。",
                    },
                ),
                "topk": (
                    "FLOAT",
                    {
                        "default": 0.20,
                        "min": 0.05,
                        "max": 0.80,
                        "step": 0.05,
                        "tooltip": "每个查询块保留的稀疏关键块比例（0.20 即仅计算 20% 关键块，画质几乎无损、长序列提速 2~3 倍）。",
                    },
                ),
                "min_seq_len": (
                    "INT",
                    {
                        "default": 8192,
                        "min": 256,
                        "max": 262144,
                        "step": 256,
                        "tooltip": "序列长度低于此阈值时自动透传原生全稠密注意力。",
                    },
                ),
                "reuse_reblock": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "首个稀疏步缓存每层重排置换表，后续稀疏步直接复用免重排（最后一步用完即自动释放）。",
                    },
                ),
            },
            "optional": {
                "perm_cache_mode": (
                    ["auto", "pinned_cpu", "gpu"],
                    {
                        "default": "auto",
                        "tooltip": "auto: 显存宽裕时零拷贝驻留 GPU、紧凑时自动退回锁页内存异步 DMA；pinned_cpu: 严格 0 MiB 常驻显存；gpu: 强制零拷贝驻留 GPU。",
                    },
                ),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "model_patches/optimization"

    def apply(
        self,
        model,
        enabled: bool = True,
        warmup_steps: int = 1,
        topk: float = 0.20,
        min_seq_len: int = 8192,
        reuse_reblock: bool = True,
        perm_cache_mode: str = "auto",
    ):
        m = model.clone()
        if not enabled:
            return (m,)
        if not spark_ops.is_available():
            logger.warning("ComfyUI-ROCm-Spark: 共享库未就绪或无 ROCm GPU，保持原生注意力透传。")
            return (m,)

        state = _SparkRuntimeState()

        def spark_override(orig_func, q, k, v, heads, mask=None, attn_precision=None,
                           skip_reshape=False, skip_output_reshape=False, **kwargs):
            transformer_options = kwargs.get("transformer_options") or {}

            if mask is not None or kwargs.get("enable_gqa", False):
                state.stats_dense += 1
                return orig_func(
                    q, k, v, heads, mask=mask, attn_precision=attn_precision,
                    skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs
                )

            if skip_reshape:
                bsz, h_q, seq_q, dim_head = q.shape
                seq_k = k.shape[2]
                q_4d, k_4d, v_4d = q, k, v
            else:
                bsz, seq_q, inner = q.shape
                seq_k = k.shape[1]
                dim_head = inner // heads
                h_q = heads
                q_4d = q.view(bsz, seq_q, heads, dim_head).transpose(1, 2)
                k_4d = k.view(bsz, seq_k, heads, dim_head).transpose(1, 2)
                v_4d = v.view(bsz, seq_k, heads, dim_head).transpose(1, 2)

            if (
                dim_head != 128
                or seq_q != seq_k
                or seq_q < min_seq_len
                or h_q != heads
                or not q.is_cuda
            ):
                state.stats_dense += 1
                return orig_func(
                    q, k, v, heads, mask=mask, attn_precision=attn_precision,
                    skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs
                )

            custom_scale = kwargs.get("scale", None)
            if custom_scale is not None and abs(float(custom_scale) - (1.0 / math.sqrt(128.0))) > 1e-4:
                state.stats_dense += 1
                return orig_func(
                    q, k, v, heads, mask=mask, attn_precision=attn_precision,
                    skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs
                )

            h3_layout = transformer_options.get("minimax_h3_layout")
            video_ranges, grid_3d, v_tokens = _extract_minimax_h3_sparse_info(h3_layout, seq_q)
            if v_tokens < 128:
                state.stats_dense += 1
                return orig_func(
                    q, k, v, heads, mask=mask, attn_precision=attn_precision,
                    skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs
                )

            shape_sig = (bsz, heads, seq_q, v_tokens)
            step_idx, total_steps = state.resolve_step(transformer_options, shape_sig)
            if step_idx < warmup_steps:
                state.stats_dense += 1
                return orig_func(
                    q, k, v, heads, mask=mask, attn_precision=attn_precision,
                    skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs
                )

            blk_idx = int(transformer_options.get("block_index", -1))
            cond_tag = tuple(transformer_options.get("cond_or_uncond", (0,)))
            cache_key = (blk_idx, cond_tag)
            is_last_step = total_steps > 0 and step_idx >= total_steps - 1
            cached_perm = state.perm_cache.get(cache_key) if (reuse_reblock and blk_idx >= 0) else None
            try:
                orig_dtype = q.dtype
                out_3d, perm_out = spark_ops.spark_attention_bf16(
                    q_4d,
                    k_4d,
                    v_4d,
                    topk=topk,
                    video_row_ranges=video_ranges,
                    grid_3d=grid_3d,
                    cached_perm_cpu=cached_perm,
                    perm_cache_mode=perm_cache_mode,
                    gpu_cached_bytes=state.gpu_cached_bytes,
                )
                if reuse_reblock and blk_idx >= 0:
                    if is_last_step:
                        # 最后一步用完立刻逐层回收 GPU/锁页缓存，VAE 解码前自动 0 MiB 残留
                        state.evict_perm(cache_key)
                    elif cached_perm is None:
                        state.store_perm(cache_key, perm_out)

                state.stats_sparse += 1
                if not state.logged_first_sparse:
                    state.logged_first_sparse = True
                    store_loc = "GPU(零拷贝)" if perm_out.is_cuda else ("PinnedCPU(异步DMA)" if perm_out.is_pinned() else "CPU")
                    logger.info(
                        "ComfyUI-ROCm-Spark v2 首次命中稀疏注意力: seq=%d, video_tokens=%d, heads=%d, "
                        "grid_3d=%s, topk=%.2f, step=%d/%d, warmup=%d, reuse=%s, perm=%s",
                        seq_q, v_tokens, heads, grid_3d, topk, step_idx, total_steps, warmup_steps,
                        reuse_reblock, store_loc,
                    )
                if out_3d.dtype != orig_dtype:
                    out_3d = out_3d.to(orig_dtype)
                if skip_output_reshape:
                    return out_3d.view(bsz, seq_q, heads, dim_head).transpose(1, 2)
                return out_3d
            except Exception as e:
                logger.warning("ComfyUI-ROCm-Spark 执行回退至原生注意力: %s", e)
                state.stats_dense += 1
                return orig_func(
                    q, k, v, heads, mask=mask, attn_precision=attn_precision,
                    skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs
                )

        m.model_options.setdefault("transformer_options", {})["optimized_attention_override"] = spark_override
        return (m,)


NODE_CLASS_MAPPINGS = {
    "ApplyRocmSparkAttention": ApplyRocmSparkAttention,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ApplyRocmSparkAttention": "ROCm Spark 稀疏注意力加速 (RDNA4/RDNA3)",
}
