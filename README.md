# ComfyUI-ROCm-Spark

面向 AMD RDNA4 (`gfx1201`) 与 RDNA3 (`gfx1100`) 显卡的零侵入 ComfyUI 稀疏注意力加速插件。

项目将经过深度汇编级优化的原生 `v_wmma` `Spark` 稀疏注意力内核封装为纯 C ABI 共享库（`libcomfy_rocm_spark.so`），通过 Python `ctypes` 直接接入 ComfyUI，不依赖 PyTorch C++ ABI，不修改 ComfyUI 核心源码，克隆后本地 6 秒即可完成编译。

---

## 核心特性（v2.1）

- **链式保留前置后端 + 自研零冲突稠密预热核（v2.1 核心修复）**：
  - 完整链式保留前置稠密加速覆写（例如 `ModelAttentionBackend = comfy-kitchen INT8`），彻底修复旧版在 `warmup_steps >= 1` 时将 `comfy-kitchen` 覆写掉、导致第 1 步退回慢速 PyTorch BF16 SDPA 甚至在 24G 显卡长序列下触发换页变慢的问题；
  - 若工作流未挂前置加速后端，`warmup` 步自动改走内置零冲突 `v_wmma` 稠密核 `rocm_spark_attend_dense`（`N=70,784` 实测 `R9700` **`587.5 ms / 1.49×`**、`7900 XTX` **`868.9 ms / 1.22×`**，`cos = 0.9993–0.9996`），绝不掉回高显存 PyTorch SDPA。
- **双向 `BlockSparseAttention (sol-attn)` 互斥检测与零残留清理（v2.1 新增）**：
  - `ComfyUI-ROCm-Spark` 与 ComfyUI 官方 `BlockSparseAttention (sol-attn)` 均接管注意力层且互斥（`sol-attn` 还会直接替换 MiniMax-H3 全部 50 个 `double_block` 槽位），同时挂载会导致本插件零命中（`spark_hits=0`）；
  - v2.1 在节点挂载与每步 `ON_PREPARE_STATE` 回调中双向检测冲突并立即输出醒目警告，同时在 `ON_CLEANUP` 结束时自动释放缓存并在零命中时提示原因。
- **零侵入挂载**：通过 ComfyUI 标准 `transformer_options["optimized_attention_override"]` 链式挂钩，随时开关，不改动主仓库代码，兼容 `torch.inference_mode()`、双时钟采样器（1D/2D `sample_sigmas`）与动态显存（`aimdo`）。
- **开箱自包含编译（原生适配 ROCm 6.4 / 7.x / 10.2.0）**：仓库内置完整 ROCm 兼容头与 Spark v2.1 内核源码，无外部源码依赖。`build.sh` 自动识别当前 Python 环境内置的 `_rocm_sdk_core`（ROCm 10.2.0 wheel）或系统 `/opt/rocm`，一条 `bash build.sh` 同时编译 `gfx1201` + `gfx1100` 双架构单产物（已补齐 RDNA 3.5 `gfx1150`–`gfx1153` 硬件 `v_wmma` 宏守卫，可按需通过 `ROCM_ARCHS="gfx1151"` 自编）。
- **跨模型通用 + `MiniMax-H3` 专项对齐**：
  - 自动识别 `MiniMax-H3` 的 `PackedLayout`，以紧凑区间元组切出视频段（`video`）走稀疏路由，将文本、音频、参考图、首尾帧条件完整留在全稠密尾段，保证音画同步与参考一致性；
  - 同样适用于任意 `head_dim = 128`、无外部 mask 的 BF16/FP16 自注意力 DiT 模型（如 `Wan`、`LTX` 等）。不满足条件时自动链式回退至前置稠密加速后端或原生注意力。
- **零同步宿主层 + 智能双模置换表缓存（`perm_cache_mode`）**：
  - 宿主步数解析在每步仅于 `block 0` 同步一次标量（每步同步次数从 `100` 次压至 `1` 次），布局解析缓存至 `< 2 μs`；
  - 支持 `auto`（显存宽裕时零拷贝驻留 GPU、紧凑时自动退回锁页内存异步 DMA）、`pinned_cpu`（严格 `0 MiB` 常驻显存）与 `gpu` 三种模式；最后一步用完即逐层回收，VAE 解码前 `0 MiB` 残留。
- **RDNA4 / RDNA3 / RDNA3.5 极限汇编级优化（v2.1 内核）**：
  - **原生 `FP8-PV WMMA`（`gfx1201`）**：`summarize` 硬件 `__builtin_amdgcn_cvt_pk_fp8_f32` 直写 OCP `E4M3FN`，`exact` 走原生 `__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12` 直接累加至 FP32 寄存器，消除 128 条 `v_cvt_f32_i32` + 64 条 `v_add_f32`；
  - **RDNA3 / RDNA3.5（`gfx1100` / `gfx115x`）11.8× 精度修复**：`Spark INT8 PV` 改为每块 `tile_max` 满量程 `[0, 255]` 量化 + `+0.5f` 无偏舍入 + `v_sad_u8` 分子分母同口径对齐，彻底消除 `>200K` 长序列低分块截断偏差；
  - **原生 `v_wmma` 重排投影 + `-ffp-contract=off`（`reblock`）**：寄存器溢出从 `141` 压至 `0`（`vgpr=122/129, priv=0`），`reblock` 耗时直降 `31%` 并消除 Clang HIP FMA 收缩漂移；
  - 消除 RDNA4 上 `__syncthreads()` 诱发的 `global_inv scope:SCOPE_SE` L1 清空，采用精确 LDS 屏障 `s_wait_dscnt + s_barrier`、LDS 行距零体冲突对齐、批处理 `exp2` 与 1 周期 `v_max_num_f32`，GPU/锁页复用与多次运行均逐比特确定性一致（`max_diff = 0.0`）。

---

## 支持硬件与环境要求

| 项目 | 要求 |
| :--- | :--- |
| **操作系统** | Linux（Ubuntu 22.04 / 24.04 等） |
| **支持显卡** | AMD RDNA4 (`gfx1201`，如 Radeon AI PRO R9700 / RX 9070 系列) <br> AMD RDNA3 (`gfx1100`，如 RX 7900 XTX / RX 7900 XT) |
| **ROCm 版本** | ROCm 6.4 / 7.x / 10.x（需包含 `/opt/rocm/lib/llvm/bin/clang++` 与 `libamdhip64.so`） |
| **Python / 框架** | PyTorch（ROCm 版）+ ComfyUI |

---

## 安装说明

### 1. 克隆插件到 ComfyUI 的 `custom_nodes` 目录

```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/jaseyou/ComfyUI-ROCm-Spark.git
cd ComfyUI-ROCm-Spark
```

### 2. 编译原生 ROCm 共享库（约 5~10 秒）

默认一次编译同时包含 `gfx1201`（RDNA4）与 `gfx1100`（RDNA3）的双架构单产物 `libcomfy_rocm_spark.so`：

```bash
bash build.sh
```

按需自定义编译选项：

```bash
# 仅编译 RDNA4（如 R9700 / RX 9070 系列）
ROCM_ARCHS="gfx1201" bash build.sh

# 仅编译 RDNA3（如 RX 7900 XTX / XT）
ROCM_ARCHS="gfx1100" bash build.sh

# 指定自定义 ROCm 安装路径
ROCM_PATH=/opt/rocm-7.2.4 bash build.sh
```

编译成功后，当前目录会生成 `libcomfy_rocm_spark.so`。

### 3. 运行真卡精度与速度自检（推荐）

使用你的 ComfyUI Python 环境运行内置单测，验证与 PyTorch FP32 SDPA 的余弦精度、置换表复用逐比特一致性及 1080P 规模单算子提速：

```bash
python3 test_spark_parity.py
```

看到末尾输出 `ROCM_SPARK_UNIT_TEST_OK` 即表示共享库与当前显卡/ROCm 环境完全就绪。

### 4. 重启 ComfyUI

重启 ComfyUI 后，在节点菜单的 `model_patches/optimization` 分类下即可找到 **`ROCm Spark 稀疏注意力加速 (RDNA4/RDNA3)`** 节点。

---

## 公开使用方法

### 方式一：在 ComfyUI 工作流中使用节点

将节点 **`ROCm Spark 稀疏注意力加速 (RDNA4/RDNA3)`**（节点类名 `ApplyRocmSparkAttention`）串联在模型加载 / SigmaShift / LoRA 之后、采样引导器（`BasicGuider` / `CFGGuider` / `KSampler`）之前：

```text
UNETLoader / DiffusionModelLoader
        │
        ▼
(可选) MiniMaxH3SigmaShift / LoraLoaderModelOnly
        │
        ▼
ROCm Spark 稀疏注意力加速 (RDNA4/RDNA3)   [ApplyRocmSparkAttention]
        │
        ▼
BasicGuider / KSampler / SamplerCustomAdvanced
```

#### 节点参数详解

| 参数 | 默认值 | 说明与调参建议 |
| :--- | :---: | :--- |
| `enabled` | `True` | 总开关。设为 `False` 时完全透传原生注意力，便于快速做画质 A/B 对比。 |
| `warmup_steps` | `1` | 前 N 个去噪步走原生全稠密高精度注意力稳住构图与主体，后续步切入 Spark 稀疏加速。<br>• 4~6 步蒸馏模型（Turbo / Pika Flex 等）：推荐 `1`<br>• 20~50 步原版模型：推荐 `2` 或 `3` |
| `topk` | `0.20` | 每个查询块保留的关键稀疏块比例（范围 `0.05 ~ 0.80`）。<br>• `0.20`：仅算 20% 关键块，画质几乎无损且提速显著（推荐默认）<br>• `0.25 ~ 0.30`：更保守的高保真档<br>• `0.15`：极限提速档 |
| `min_seq_len` | `8192` | 序列总 token 数低于该阈值时自动走原生全稠密注意力，避免短序列（如小图或短视频）引入路由固定开销。 |
| `reuse_reblock` | `True` | 开启后，首个稀疏步缓存每层、每 CFG 分支的重排置换表，后续稀疏步直接复用免重排，最后一步用完自动回收，结果逐比特一致。 |
| `perm_cache_mode`（可选） | `"auto"` | 置换表缓存策略：`auto`（显存余量 `≥ 3 GiB` 时零拷贝驻留 GPU，否则自动退回锁页内存异步 DMA）、`pinned_cpu`（严格 `0 MiB` 常驻显存）、`gpu`（强制零拷贝驻留 GPU）。兼容旧工作流 JSON（不传时默认 `auto`）。 |
| `warmup_dense_backend`（可选） | `"auto"` | 预热稠密步后端策略：`auto`（前置已挂 `comfy-kitchen` 等稠密加速后端时链式沿用，未挂时自动走自研零冲突 `v_wmma` 稠密核）、`native_wmma`（强制走自研稠密核）、`passthrough`（仅链式沿用前置/原生后端）。 |

> [!WARNING]
> **切勿与 ComfyUI 官方 `BlockSparseAttention (sol-attn)` 同时串联：** 两者均接管注意力层且互斥（`sol-attn` 会直接替换 `MiniMax-H3` 全部 50 个 `double_block` 槽位导致本插件零命中），请二选一；与 `ModelAttentionBackend = comfy-kitchen INT8` 搭配时，请将 `ModelAttentionBackend` 放在本节点**之前**，v2.1 会自动链式保留 `comfy-kitchen` 处理预热稠密步与短序列。

#### 日志确认命中

工作流进入第 `warmup_steps` 步后，ComfyUI 控制台会打印类似日志确认插件已生效：

```text
ComfyUI-ROCm-Spark v2.1 首次命中稀疏注意力: seq=73476, video_tokens=72576, heads=56, grid_3d=(72, 24, 42), topk=0.20, step=1/4, warmup=1, reuse=True, perm=GPU(零拷贝)
```

---

### 方式二：在自定义 Python / PyTorch 脚本中直接调用

除 ComfyUI 节点外，开发者也可直接调用 `spark_ops.py` 提供的底层零拷贝接口：

```python
import torch
import spark_ops

# q, k, v: 形状为 [B, H, N, 128] 的 BF16 ROCm GPU 张量（支持交错步距视图，零拷贝）
B, H, N, D = 1, 56, 32800, 128
q = torch.randn((B, H, N, D), dtype=torch.bfloat16, device="cuda")
k = torch.randn((B, H, N, D), dtype=torch.bfloat16, device="cuda")
v = torch.randn((B, H, N, D), dtype=torch.bfloat16, device="cuda")

# 首次计算并获取主机端置换表 perm_cpu（0 MiB 常驻显存）
out, perm_cpu = spark_ops.spark_attention_bf16(
    q, k, v,
    topk=0.20,
    video_row_indices=list(range(2200, N)),  # 可选：指定稀疏区间，其余行全稠密
    grid_3d=(7, 34, 60),                     # 可选：3D 视频网格用于 Hilbert 采样
    cached_perm_cpu=None,
)

# 后续去噪步直接复用 perm_cpu 跳过重排
out_next, _ = spark_ops.spark_attention_bf16(
    q, k, v,
    topk=0.20,
    video_row_indices=list(range(2200, N)),
    grid_3d=(7, 34, 60),
    cached_perm_cpu=perm_cpu,
)
# out 形状为 [B, N, H * 128] (BF16)
```

---

### 方式三：运行端到端 ComfyUI A/B 基准脚本

仓库提供 `bench_comfy_ab.py`，可通过 ComfyUI HTTP API 自动执行同一提示词、同一种子的开启/关闭对照测试，并记录耗时、峰值显存与内核页错增量：

```bash
python3 bench_comfy_ab.py \
  --url http://127.0.0.1:8188 \
  --gpu-idx 0 \
  --comfy-out-dir /path/to/ComfyUI/output \
  --out-dir ./bench_out \
  --unet-fused your_model.safetensors \
  --unet-pika ""
```

---

## 真卡实测数据参考（v2.0，ROCm 10.2.0）

以下为 Linux + `ROCm 10.2.0` 环境下，在 `AMD Radeon AI PRO R9700 (32 GiB, gfx1201)` 与 `AMD Radeon RX 7900 XTX (24 GiB, gfx1100)` 上的实测对照（全组内核 GPU 页错增量为 `0`）：

### 1. 长序列单算子测速（`N = 70,784, H = 28, D = 128, topk = 0.20`，对应 10 秒 768P 规模）

| 显卡（架构） | PyTorch SDPA | ROCm-Spark v2（首步重排） | ROCm-Spark v2（GPU 复用） | ROCm-Spark v2（PinnedCPU 异步 DMA） | 相对 SDPA 提速 | 余弦精度 / 复用一致性 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Radeon AI PRO R9700** (`gfx1201`) | `871.0 ms` | **`176.6 ms`** | **`161.6 ms`** | **`162.6 ms`** | **`5.39×`** | `cos = 0.9908`, `max_diff = 0` |
| **RX 7900 XTX** (`gfx1100`) | — | **`247.3 ms`** | **`234.2 ms`** | **`235.2 ms`** | — | `cos = 0.9898`, `max_diff = 0` |

### 2. ComfyUI `MiniMax-H3` 端到端出片 A/B（`fused` 4 步，同一提示词同种子，`PF_DELTA = 0`）

| 显卡 | 测试场景 | 原生全稠密 SDPA | ROCm-Spark v2（`warmup=1, topk=0.20`） | ROCm-Spark v2（`warmup=0, topk=0.20`） | 端到端提速 | 峰值显存 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **R9700** (`gfx1201`) | `1344×768`, `241` 帧（10s） | `361.72 s` | **`190.62 s`**（构图几乎逐像素复刻稠密真值） | **`154.62 s`** | **`1.90×` / `2.34×`** | `28.32 GiB` |
| **R9700** (`gfx1201`) | `1920×1088`, `121` 帧（5s） | — | — | **`159.10 s`** | — | `28.31 GiB` |
| **RX 7900 XTX** (`gfx1100`) | `1920×1088`, `49` 帧 | `173.54 s` | `129.13 s`（冷启 `--cache-none`） | **`106.58 s`** | **`1.34×` / `1.63×`** | `22.40 GiB` |

> **与 `Sol-Attn (tau=1.6, start=0.0)` 选型参考**：`10s 768p` 下 `Sol-Attn` 仅留约 5% 块可达 `136.59 s`，但首步极高稀疏度会使景别构图相对全稠密真值发生明显漂移；`ROCm-Spark v2`（`topk=0.20` 保留 20% 关键块）在 `warmup=1` 下几乎逐像素忠实复刻全稠密构图（`190.62 s`），`warmup=0` 下兼具 `154.62 s`（`2.34×`）高吞吐与高构图保真，且在 `7900 XTX` 上开箱可用。

---

## 常见问题（FAQ）

1. **提示 `未找到编译产物 libcomfy_rocm_spark.so`**  
   请先进入插件目录执行 `bash build.sh` 完成本地编译，再重启 ComfyUI。
2. **挂了节点但好像没提速？**  
   - 检查分辨率与帧数对应的序列长度是否小于 `min_seq_len`（默认 `8192`，约对应 720P 49 帧或 1080P 25 帧以上）；
   - 检查模型注意力头维度是否为 `head_dim = 128` 且无外部 attention mask；
   - 查看 ComfyUI 启动日志是否打印 `ComfyUI-ROCm-Spark 首次命中稀疏注意力`。
3. **是否支持同时装有多种型号 AMD 显卡的机器？**  
   支持。默认 `bash build.sh` 会把 `gfx1201` 与 `gfx1100` 双目标代码同时打包进单个 `libcomfy_rocm_spark.so`，HIP 运行时会自动选择匹配当前 GPU 的内核。
4. **如何临时卸载或禁用？**  
   将节点 `enabled` 设为 `False` 或移除节点即可，完全不留残留修改。

---

## 目录结构

```text
ComfyUI-ROCm-Spark/
├── __init__.py              # ComfyUI 扩展入口
├── nodes.py                 # ApplyRocmSparkAttention 节点与运行时状态管理
├── spark_ops.py             # ctypes C ABI 绑定与零拷贝 PyTorch 封装
├── build.sh                 # 自包含 ROCm 双架构编译脚本
├── test_spark_parity.py     # 真卡精度、确定性与单算子吞吐自检脚本
├── bench_comfy_ab.py        # ComfyUI 端到端 A/B 对照测试脚本
├── csrc/
│   ├── spark_c_api.cpp      # 纯 C ABI 封装层（免疫 PyTorch C++ ABI）
│   └── spark_rocm/          # 内置 ROCm 兼容层与 RDNA4/RDNA3 Spark 内核源码
└── LICENSE                  # Business Source License 1.1 许可证全文
```

---

## 许可证与致谢

- 本项目 `csrc/spark_rocm/` 中的 Spark 稀疏注意力内核移植并优化自 [Sfumato AI — Tela](https://github.com/sfumato-ai/tela)，完整遵循其 **Business Source License 1.1（BSL 1.1）** 协议（详见根目录 [LICENSE](LICENSE) 与 [csrc/spark_rocm/LICENSE](csrc/spark_rocm/LICENSE)）：
  - 个人非商业使用、高校及非营利科研机构非商业研究、以及总财务规模低于 100 万美元的商业主体均可在协议约定范围内免费生产使用；
  - 协议约定于 `2030-12-07` 自动转为 Apache License 2.0。
- 第三方模型权重与 ComfyUI 主程序分别受其各自许可证约束。
