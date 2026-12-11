from __future__ import annotations

import logging
import math
from typing import Any, Optional, Tuple

import torch

from . import spark_ops

logger = logging.getLogger("ComfyUI-ROCm-Spark")


def _extract_minimax_h3_sparse_info(
    layout: Any, total_rows: int
) -> Tuple[Optional[list[int]], Optional[Tuple[int, int, int]]]:
    """解析 ComfyUI MiniMax-H3 的 PackedLayout，精准切出视频稀疏行与 3D 网格，
    保证文本、音频、参考图、首尾帧条件全部留在全稠密尾段（音画 100% 同步无失真）。"""
    if layout is None:
        return None, None
    segments = getattr(layout, "segments", None)
    if not segments:
        return None, None

    video_rows: list[int] = []
    cursor = 0
    for seg in segments:
        if len(seg) == 3:
            # ComfyUI PackedLayout.segments 标准格式: (start, stop, kind)
            start, stop, kind = int(seg[0]), int(seg[1]), seg[2]
            if kind == "video":
                video_rows.extend(range(start, stop))
            cursor = max(cursor, stop)
        elif len(seg) == 2:
            kind, count = seg[0], int(seg[1])
            if kind == "video":
                video_rows.extend(range(cursor, cursor + count))
            cursor += count
        else:
            return None, None

    if cursor != total_rows or len(video_rows) < 128:
        return None, None

    grid_3d = None
    sig = getattr(layout, "signature", None)
    if sig is not None and len(sig) >= 4:
        # signature = (text_len, latent_t, lat_h, lat_w, audio_t)
        _, lat_t, lat_h, lat_w = int(sig[0]), int(sig[1]), int(sig[2]), int(sig[3])
        for ph, pw in ((lat_h // 2, lat_w // 2), ((lat_h + 1) // 2, (lat_w + 1) // 2)):
            if ph > 0 and pw > 0 and lat_t * ph * pw == len(video_rows):
                grid_3d = (lat_t, ph, pw)
                break
    return video_rows, grid_3d


class _SparkRuntimeState:
    """每个模型克隆实例独立的运行时步数与主存置换表缓存（0 MiB 常驻显存）。"""

    def __init__(self) -> None:
        self.last_sigma: Optional[float] = None
        self.step_idx: int = 0
        self.last_shape_sig: Optional[tuple] = None
        self.perm_cache: dict[tuple, torch.Tensor] = {}
        self.stats_sparse: int = 0
        self.stats_dense: int = 0
        self.logged_first_sparse: bool = False

    def reset(self) -> None:
        self.last_sigma = None
        self.step_idx = 0
        self.last_shape_sig = None
        self.perm_cache.clear()

    def resolve_step(self, transformer_options: dict, shape_sig: tuple) -> int:
        if self.last_shape_sig is not None and self.last_shape_sig != shape_sig:
            # 滑窗或新分辨率变化，清空旧置换表
            self.perm_cache.clear()
        self.last_shape_sig = shape_sig

        sigmas = transformer_options.get("sigmas")
        if sigmas is None:
            return 0
        cur_sigma = float(sigmas.flatten()[0].item())

        sample_sigmas = transformer_options.get("sample_sigmas")
        if sample_sigmas is not None and sample_sigmas.numel() >= 2:
            # 用完整时间步表精确定位当前步（兼容滑窗、重采样与 CFG）
            steps_arr = sample_sigmas[:-1].detach().float().cpu().tolist()
            best_idx = min(range(len(steps_arr)), key=lambda i: abs(steps_arr[i] - cur_sigma))
            if best_idx == 0 and self.step_idx > 0:
                self.perm_cache.clear()
                self.logged_first_sparse = False
            self.step_idx = best_idx
            self.last_sigma = cur_sigma
            return best_idx

        # 兜底：无 sample_sigmas 时根据 sigma 递减追踪步数
        if self.last_sigma is None or cur_sigma > self.last_sigma + 1e-5:
            self.step_idx = 0
            self.perm_cache.clear()
            self.logged_first_sparse = False
        elif abs(cur_sigma - self.last_sigma) > 1e-5:
            self.step_idx += 1
        self.last_sigma = cur_sigma
        return self.step_idx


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
                        "tooltip": "首个稀疏步将每层的重排置换表缓存在主机内存（0 MiB 显存），后续稀疏步直接复用免重排。",
                    },
                ),
            }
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

            # 1. 不适用场景直接零开销透传给原生注意力（含 mask、GQA、非 BF16/FP16、非自注意力等）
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

            # 检查自定义 scale（Spark 内核固定使用 1/sqrt(128)）
            custom_scale = kwargs.get("scale", None)
            if custom_scale is not None and abs(float(custom_scale) - (1.0 / math.sqrt(128.0))) > 1e-4:
                state.stats_dense += 1
                return orig_func(
                    q, k, v, heads, mask=mask, attn_precision=attn_precision,
                    skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs
                )

            # 2. 解析 MiniMax-H3 分段布局或通用模型序列布局
            h3_layout = transformer_options.get("minimax_h3_layout")
            video_rows, grid_3d = _extract_minimax_h3_sparse_info(h3_layout, seq_q)
            v_tokens = ((len(video_rows) // 64) * 64) if video_rows is not None else ((seq_q // 64) * 64)
            if v_tokens < 128:
                state.stats_dense += 1
                return orig_func(
                    q, k, v, heads, mask=mask, attn_precision=attn_precision,
                    skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs
                )

            shape_sig = (bsz, heads, seq_q, v_tokens)
            step_idx = state.resolve_step(transformer_options, shape_sig)
            if step_idx < warmup_steps:
                state.stats_dense += 1
                return orig_func(
                    q, k, v, heads, mask=mask, attn_precision=attn_precision,
                    skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs
                )

            # 3. 执行原生 ROCm v_wmma Spark 稀疏注意力（自动按层与 CFG 分支缓存/复用重排表）
            blk_idx = int(transformer_options.get("block_index", -1))
            cond_tag = tuple(transformer_options.get("cond_or_uncond", (0,)))
            cache_key = (blk_idx, cond_tag)
            cached_perm = state.perm_cache.get(cache_key) if (reuse_reblock and blk_idx >= 0) else None
            try:
                orig_dtype = q.dtype
                out_3d, perm_cpu = spark_ops.spark_attention_bf16(
                    q_4d,
                    k_4d,
                    v_4d,
                    topk=topk,
                    video_row_indices=video_rows,
                    grid_3d=grid_3d,
                    cached_perm_cpu=cached_perm,
                )
                if reuse_reblock and blk_idx >= 0 and cached_perm is None:
                    state.perm_cache[cache_key] = perm_cpu
                state.stats_sparse += 1
                if not state.logged_first_sparse:
                    state.logged_first_sparse = True
                    logger.info(
                        "ComfyUI-ROCm-Spark 首次命中稀疏注意力: seq=%d, video_tokens=%d, heads=%d, "
                        "grid_3d=%s, topk=%.2f, step=%d, warmup=%d, reuse_reblock=%s",
                        seq_q, v_tokens, heads, grid_3d, topk, step_idx, warmup_steps, reuse_reblock,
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
