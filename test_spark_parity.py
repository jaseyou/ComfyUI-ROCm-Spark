#!/usr/bin/env python3
"""独立 PyTorch 真卡精度 + 吞吐单测：验证 libcomfy_rocm_spark.so 与 PyTorch SDPA 对齐。"""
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
    print(f"=== ROCm Spark Unit Test on {name} ===")

    # 1. 构造具有局部聚类结构的逼真视频注意力张量（模拟 DiT 真实特征分布）
    torch.manual_seed(42)
    B, H, T, Hp, Wp, D = 1, 16, 12, 16, 16, 128
    v_tokens = T * Hp * Wp  # 3072 (48 tiles)
    tail = 128  # text + audio
    N = v_tokens + tail

    # 构造带真实空间/语义块结构的 Q/K/V，使稀疏路由可验证高余弦精度
    qkv = torch.randn((N, 3, H, D), dtype=torch.bfloat16, device=dev) * 0.35
    # 注入块相关结构，让 top-k 20% 覆盖主要注意力质量
    n_clusters = 8
    centers_k = torch.randn((n_clusters, H, D), dtype=torch.bfloat16, device=dev) * 1.4
    cid = torch.arange(N, device=dev) % n_clusters
    qkv[:, 0] += centers_k[cid]
    qkv[:, 1] += centers_k[cid]

    # 模拟 MiniMax-H3 的非连续交错 QKV 视图: [1, H, N, D]
    q = qkv[:, 0].transpose(0, 1).unsqueeze(0)
    k = qkv[:, 1].transpose(0, 1).unsqueeze(0)
    v = qkv[:, 2].transpose(0, 1).unsqueeze(0)

    # PyTorch FP32 参照
    with torch.no_grad():
        ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float()).transpose(1, 2).reshape(B, N, H * D)

    # 1a. Spark (带 3D Hilbert + 视频/尾段分离，首次计算 reblock)
    video_rows = list(range(tail, N))
    out1, perm = spark_ops.spark_attention_bf16(
        q, k, v, topk=0.25, video_row_indices=video_rows, grid_3d=(T, Hp, Wp), cached_perm_cpu=None
    )
    torch.cuda.synchronize()
    cos1 = F.cosine_similarity(out1.float().flatten(), ref.flatten(), dim=0).item()
    rel1 = (out1.float() - ref).norm().item() / ref.norm().item()
    print(f"[Case 1: Non-contiguous QKV + reblock]       cos={cos1:.6f} rel_l2={rel1:.5f} perm_shape={tuple(perm.shape)}")
    assert cos1 > 0.985, f"cos1 too low: {cos1}"

    # 1b. 复用 perm（跳过 reblock），验证逐比特一致
    out2, _ = spark_ops.spark_attention_bf16(
        q, k, v, topk=0.25, video_row_indices=video_rows, grid_3d=(T, Hp, Wp), cached_perm_cpu=perm
    )
    torch.cuda.synchronize()
    max_diff = (out1.float() - out2.float()).abs().max().item()
    print(f"[Case 2: Reuse cached perm bit-exact check]  max_diff={max_diff:.6e}")
    assert max_diff == 0.0, f"reuse perm mismatch: {max_diff}"

    # 2. 1080P 规模 (N=32800, H=56, D=128) 纯注意力速度对打：Spark vs PyTorch SDPA
    N_big, H_big = 32800, 56
    qkv_big = torch.randn((N_big, 3, H_big, 128), dtype=torch.bfloat16, device=dev) * 0.2
    qb = qkv_big[:, 0].transpose(0, 1).unsqueeze(0)
    kb = qkv_big[:, 1].transpose(0, 1).unsqueeze(0)
    vb = qkv_big[:, 2].transpose(0, 1).unsqueeze(0)
    v_rows_big = list(range(2200, N_big))  # 30,600 video tokens

    # Warmup
    _, perm_big = spark_ops.spark_attention_bf16(qb, kb, vb, topk=0.20, video_row_indices=v_rows_big)
    torch.cuda.synchronize()

    iters = 3
    t0 = time.perf_counter()
    for _ in range(iters):
        spark_ops.spark_attention_bf16(qb, kb, vb, topk=0.20, video_row_indices=v_rows_big, cached_perm_cpu=None)
    torch.cuda.synchronize()
    ms_spark_full = (time.perf_counter() - t0) * 1000 / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        spark_ops.spark_attention_bf16(qb, kb, vb, topk=0.20, video_row_indices=v_rows_big, cached_perm_cpu=perm_big)
    torch.cuda.synchronize()
    ms_spark_reuse = (time.perf_counter() - t0) * 1000 / iters

    # PyTorch SDPA benchmark
    qb_c, kb_c, vb_c = qb.contiguous(), kb.contiguous(), vb.contiguous()
    F.scaled_dot_product_attention(qb_c, kb_c, vb_c)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        F.scaled_dot_product_attention(qb_c, kb_c, vb_c)
    torch.cuda.synchronize()
    ms_sdpa = (time.perf_counter() - t0) * 1000 / iters

    print(
        f"[Bench N={N_big}, H={H_big}] SDPA={ms_sdpa:.1f}ms | Spark(reblock)={ms_spark_full:.1f}ms ({ms_sdpa/ms_spark_full:.2f}x) | "
        f"Spark(reuse)={ms_spark_reuse:.1f}ms ({ms_sdpa/ms_spark_reuse:.2f}x)"
    )
    try:
        import comfy_kitchen
        comfy_kitchen.int8_attention(qb_c, kb_c, vb_c)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            comfy_kitchen.int8_attention(qb_c, kb_c, vb_c)
        torch.cuda.synchronize()
        ms_ck = (time.perf_counter() - t0) * 1000 / iters
        print(
            f"[Bench vs comfy_kitchen.int8_attention] CK_INT8={ms_ck:.1f}ms | "
            f"Spark(reblock)={ms_ck/ms_spark_full:.2f}x | Spark(reuse)={ms_ck/ms_spark_reuse:.2f}x"
        )
    except Exception as e:
        print(f"[Bench vs comfy_kitchen] skipped: {e}")
    print("ROCM_SPARK_UNIT_TEST_OK")


if __name__ == "__main__":
    main()
