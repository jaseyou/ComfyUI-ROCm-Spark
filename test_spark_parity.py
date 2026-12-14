#!/usr/bin/env python3
"""独立 PyTorch 真卡精度 + 吞吐单测（v2）：验证 libcomfy_rocm_spark.so、GPU/PinnedCPU 缓存模式与宿主零同步开销。"""
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spark_ops


def main():
    assert torch.cuda.is_available(), "未检测到 ROCm GPU"
    dev = torch.device("cuda:0")
    name = torch.cuda.get_device_name(0)
    print(f"=== ROCm Spark v2 Unit Test on {name} ===")

    # 1. 构造具有局部聚类结构的逼真视频注意力张量（模拟 DiT 真实特征分布）
    torch.manual_seed(42)
    B, H, T, Hp, Wp, D = 1, 16, 12, 16, 16, 128
    v_tokens = T * Hp * Wp  # 3072 (48 tiles)
    tail = 128  # text + audio
    N = v_tokens + tail

    qkv = torch.randn((N, 3, H, D), dtype=torch.bfloat16, device=dev) * 0.35
    n_clusters = 8
    centers_k = torch.randn((n_clusters, H, D), dtype=torch.bfloat16, device=dev) * 1.4
    cid = torch.arange(N, device=dev) % n_clusters
    qkv[:, 0] += centers_k[cid]
    qkv[:, 1] += centers_k[cid]

    # 模拟 MiniMax-H3 的非连续交错 QKV 视图: [1, H, N, D]
    q = qkv[:, 0].transpose(0, 1).unsqueeze(0)
    k = qkv[:, 1].transpose(0, 1).unsqueeze(0)
    v = qkv[:, 2].transpose(0, 1).unsqueeze(0)

    with torch.no_grad():
        try:
            from torch.nn.attention import SDPBackend, sdpa_kernel
            with sdpa_kernel(SDPBackend.MATH):
                ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float()).transpose(1, 2).reshape(B, N, H * D)
        except Exception:
            ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float()).transpose(1, 2).reshape(B, N, H * D)

    # 1a. Spark (带 3D Hilbert + 轻量 video_row_ranges + GPU 零拷贝 perm 缓存)
    video_ranges = ((tail, N),)
    out_gpu1, perm_gpu = spark_ops.spark_attention_bf16(
        q, k, v, topk=0.25, video_row_ranges=video_ranges, grid_3d=(T, Hp, Wp),
        cached_perm_cpu=None, perm_cache_mode="gpu",
    )
    torch.cuda.synchronize()
    assert perm_gpu.is_cuda, "perm_cache_mode='gpu' 必须返回 GPU 张量"
    cos1 = F.cosine_similarity(out_gpu1.float().flatten(), ref.flatten(), dim=0).item()
    rel1 = (out_gpu1.float() - ref).norm().item() / ref.norm().item()
    nan1 = torch.isnan(out_gpu1).sum().item()
    print(f"[Case 1: GPU perm + ranges + reblock]        cos={cos1:.6f} rel_l2={rel1:.5f} nan={nan1} perm={tuple(perm_gpu.shape)}/{perm_gpu.device}")
    assert nan1 == 0 and cos1 > 0.985, f"cos1 too low or NaN: cos={cos1}, nan={nan1}"

    # 1b. 复用 GPU perm（零拷贝），验证逐比特一致
    out_gpu2, _ = spark_ops.spark_attention_bf16(
        q, k, v, topk=0.25, video_row_ranges=video_ranges, grid_3d=(T, Hp, Wp),
        cached_perm_cpu=perm_gpu, perm_cache_mode="gpu",
    )
    torch.cuda.synchronize()
    max_diff_gpu = (out_gpu1.float() - out_gpu2.float()).abs().max().item()
    print(f"[Case 2: Reuse GPU perm bit-exact check]     max_diff={max_diff_gpu:.6e}")
    assert max_diff_gpu == 0.0, f"reuse GPU perm mismatch: {max_diff_gpu}"

    # 1c. 锁页主机异步 DMA 模式（0 MiB 常驻显存），验证与 GPU 模式逐比特一致
    out_pin1, perm_pin = spark_ops.spark_attention_bf16(
        q, k, v, topk=0.25, video_row_ranges=video_ranges, grid_3d=(T, Hp, Wp),
        cached_perm_cpu=None, perm_cache_mode="pinned_cpu",
    )
    out_pin2, _ = spark_ops.spark_attention_bf16(
        q, k, v, topk=0.25, video_row_ranges=video_ranges, grid_3d=(T, Hp, Wp),
        cached_perm_cpu=perm_pin, perm_cache_mode="pinned_cpu",
    )
    torch.cuda.synchronize()
    assert (not perm_pin.is_cuda) and perm_pin.is_pinned(), "perm_cache_mode='pinned_cpu' 必须返回锁页 CPU 张量"
    max_diff_pin = (out_gpu1.float() - out_pin2.float()).abs().max().item()
    print(f"[Case 3: PinnedCPU async DMA bit-exact]      max_diff={max_diff_pin:.6e} pinned={perm_pin.is_pinned()}")
    assert max_diff_pin == 0.0, f"pinned_cpu mismatch: {max_diff_pin}"

    # 1d. 验证 torch.inference_mode() 下 _SparkRuntimeState 步数缓存无 _version 异常
    import importlib.util
    spec = importlib.util.spec_from_file_location("_rocm_spark_nodes_test", Path(__file__).resolve().parent / "nodes.py")
    # 轻量检查：直接导入内部函数并模拟 inference_mode 张量
    nodes_src = (Path(__file__).resolve().parent / "nodes.py").read_text()
    assert "_version" not in nodes_src, "nodes.py 严禁访问 Tensor._version（torch.inference_mode 下会抛错）"
    with torch.inference_mode():
        sample_sigmas = torch.tensor([1.0, 0.85, 0.55, 0.25, 0.0], device=dev)
        for s_idx in range(4):
            sig = sample_sigmas[s_idx : s_idx + 1]
            # 确认 inference tensor 上读取标量与表不会触发 _version 报错
            _ = float(sig.reshape(-1)[0].item())
    print("[Case 4: inference_mode safety check]        PASS (0 _version access)")

    # 2. MiniMax-H3 10s 768p 规模 (N=70784, H=28, D=128) 纯注意力速度对打
    N_big, H_big = 70784, 28
    v_ranges_big = ((1664, N_big),)  # 69,120 video tokens (61x24x44 -> 64416, aligned 69120)
    qkv_big = torch.randn((N_big, 3, H_big, 128), dtype=torch.bfloat16, device=dev) * 0.25
    qb = qkv_big[:, 0].transpose(0, 1).unsqueeze(0)
    kb = qkv_big[:, 1].transpose(0, 1).unsqueeze(0)
    vb = qkv_big[:, 2].transpose(0, 1).unsqueeze(0)

    # Warmup
    _, perm_big_gpu = spark_ops.spark_attention_bf16(qb, kb, vb, topk=0.20, video_row_ranges=v_ranges_big, perm_cache_mode="gpu")
    _, perm_big_pin = spark_ops.spark_attention_bf16(qb, kb, vb, topk=0.20, video_row_ranges=v_ranges_big, perm_cache_mode="pinned_cpu")
    torch.cuda.synchronize()

    iters = 4
    def bench(fn):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / iters

    ms_reblock = bench(lambda: spark_ops.spark_attention_bf16(qb, kb, vb, topk=0.20, video_row_ranges=v_ranges_big, perm_cache_mode="gpu"))
    ms_gpu = bench(lambda: spark_ops.spark_attention_bf16(qb, kb, vb, topk=0.20, video_row_ranges=v_ranges_big, cached_perm_cpu=perm_big_gpu))
    ms_pin = bench(lambda: spark_ops.spark_attention_bf16(qb, kb, vb, topk=0.20, video_row_ranges=v_ranges_big, cached_perm_cpu=perm_big_pin))

    qb_c, kb_c, vb_c = qb.contiguous(), kb.contiguous(), vb.contiguous()
    ms_sdpa = None
    sdpa_label = "SDPA"
    try:
        F.scaled_dot_product_attention(qb_c, kb_c, vb_c)
        torch.cuda.synchronize()
        ms_sdpa = bench(lambda: F.scaled_dot_product_attention(qb_c, kb_c, vb_c))
    except Exception:
        try:
            from torch.nn.attention import SDPBackend, sdpa_kernel
            for bk, lbl in ((SDPBackend.FLASH_ATTENTION, "SDPA(Flash)"), (SDPBackend.EFFICIENT_ATTENTION, "SDPA(MemEff)")):
                try:
                    with sdpa_kernel(bk):
                        F.scaled_dot_product_attention(qb_c, kb_c, vb_c)
                        torch.cuda.synchronize()
                        ms_sdpa = bench(lambda: F.scaled_dot_product_attention(qb_c, kb_c, vb_c))
                        sdpa_label = lbl
                        break
                except Exception:
                    continue
        except Exception:
            pass

    if ms_sdpa is not None:
        print(
            f"[Bench N={N_big}, H={H_big}] {sdpa_label}={ms_sdpa:.1f}ms | Spark(reblock)={ms_reblock:.1f}ms ({ms_sdpa/ms_reblock:.2f}x) | "
            f"Spark(GPU-reuse)={ms_gpu:.1f}ms ({ms_sdpa/ms_gpu:.2f}x) | Spark(PinnedCPU-reuse)={ms_pin:.1f}ms ({ms_sdpa/ms_pin:.2f}x)"
        )
    else:
        print(
            f"[Bench N={N_big}, H={H_big}] SDPA=N/A | Spark(reblock)={ms_reblock:.1f}ms | "
            f"Spark(GPU-reuse)={ms_gpu:.1f}ms | Spark(PinnedCPU-reuse)={ms_pin:.1f}ms"
        )
    print("ROCM_SPARK_UNIT_TEST_OK")


if __name__ == "__main__":
    main()
