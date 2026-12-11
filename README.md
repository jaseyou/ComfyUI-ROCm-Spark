# ComfyUI-ROCm-Spark

面向 AMD RDNA4 (`gfx1201`) 与 RDNA3 (`gfx1100`) 显卡的零侵入 ComfyUI 稀疏注意力加速插件。

项目将经过深度汇编级优化的原生 `v_wmma` `Spark` 稀疏注意力内核封装为纯 C ABI 共享库（`libcomfy_rocm_spark.so`），通过 Python `ctypes` 直接接入 ComfyUI，不依赖 PyTorch C++ ABI，不修改 ComfyUI 核心源码，克隆后本地 6 秒即可完成编译。

---

## 核心特性

- **零侵入挂载**：通过 ComfyUI 标准 `transformer_options["optimized_attention_override"]` 挂钩，随时开关，不改动主仓库代码。
- **开箱自包含编译**：仓库内置完整 ROCm 兼容头与 Spark 内核源码，无外部源码依赖，一条 `bash build.sh` 同时编译 `gfx1201` + `gfx1100` 双架构单产物。
- **跨模型通用 + `MiniMax-H3` 专项对齐**：
  - 自动识别 `MiniMax-H3` 的 `PackedLayout`，仅对视频段（`video`）走稀疏路由，将文本、音频、参考图、首尾帧条件完整留在全稠密尾段，保证音画同步与参考一致性；
  - 同样适用于任意 `head_dim = 128`、无外部 mask 的 BF16/FP16 自注意力 DiT 模型（如 `Wan`、`LTX` 等）。不满足条件时自动零开销回退至 ComfyUI 原生注意力。
- **零常驻显存开销**：计算工作区通过 PyTorch 显存池按需申请、随用随还；跨步复用的重排置换表（`reblock`）缓存在主机内存，常驻显存占用 `0 MiB`。
- **RDNA4 / RDNA3 原生深度优化**：
  - 消除 RDNA4 上 `__syncthreads()` 诱发的 `global_inv scope:SCOPE_SE` L1 缓存清空问题，只读 tile 循环改用精确 LDS 屏障 `s_wait_dscnt + s_barrier`；
  - LDS 行距 `+16B` 对齐实现双架构读写零体冲突（`0 bank conflict`）；
  - 使用 `__ocml_native_exp2_f32` 与硬件 `__builtin_amdgcn_cvt_pk_u8_f32` 打包指令，零寄存器溢出（`0 spill`），10 轮连续运行逐比特确定性一致（`max_diff = 0.0`）。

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
| `reuse_reblock` | `True` | 开启后，首个稀疏步将每层、每 CFG 分支的重排置换表缓存到主机内存（`0 MiB` 显存），后续稀疏步直接复用免重排，进一步提速且结果逐比特一致。 |

#### 日志确认命中

工作流进入第 `warmup_steps` 步后，ComfyUI 控制台会打印类似日志确认插件已生效：

```text
ComfyUI-ROCm-Spark 首次命中稀疏注意力: seq=32800, video_tokens=30592, heads=56, grid_3d=(7, 34, 60), topk=0.20, step=1, warmup=1, reuse_reblock=True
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

## 真卡实测数据参考

以下为 Linux + ROCm 环境下，在 `AMD Radeon AI PRO R9700 (32 GiB, gfx1201)` 与 `AMD Radeon RX 7900 XTX (24 GiB, gfx1100)` 上的实测对照（全组内核 GPU 页错增量为 `0`）：

### 1. 1080P 规模单算子测速（`N = 32,800, H = 56, D = 128, topk = 0.20`）

| 显卡（架构） | PyTorch SDPA | `comfy_kitchen` INT8 | ROCm-Spark（首步重排） | ROCm-Spark（复用重排） | 相对 INT8 注意力提速 | 余弦精度 / 10 轮确定性 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Radeon AI PRO R9700** (`gfx1201`) | `437.1 ms` | `183.1 ms` | **`118.4 ms`** | **`99.8 ms`** | **`1.84×`** | `cos = 0.9914`, `max_diff = 0` |
| **RX 7900 XTX** (`gfx1100`) | `455.1 ms` | `355.2 ms` | **`161.4 ms`** | **`144.8 ms`** | **`2.45×`** | `cos = 0.9898`, `max_diff = 0` |

### 2. ComfyUI `MiniMax-H3` 端到端出片 A/B（`49` 帧，`warmup_steps = 1, topk = 0.20, reuse_reblock = True`）

| 显卡 | 测试场景（步数） | 原生 INT8 注意力 | 开启 ROCm-Spark | 端到端提速 | 峰值显存 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **R9700** (`gfx1201`) | 1080P（4 步） | `97.41 s` | **`76.96 s`** | **`1.27×`** | `28.33 GiB` |
| **R9700** (`gfx1201`) | 2K（4 步） | `210.07 s` | **`152.26 s`** | **`1.38×`** | `27.97 GiB` |
| **R9700** (`gfx1201`) | 1080P（6 步） | `131.74 s` | **`101.04 s`** | **`1.30×`** | `28.27 GiB` |
| **RX 7900 XTX** (`gfx1100`) | 1080P（4 步） | `173.54 s` | **`126.42 s`** | **`1.37×`** | `20.13 GiB` |
| **RX 7900 XTX** (`gfx1100`) | 2K（4 步） | `398.54 s` | **`258.57 s`** | **`1.54×`** | `22.91 GiB` |
| **RX 7900 XTX** (`gfx1100`) | 1080P（6 步） | `257.93 s` | **`171.97 s`** | **`1.50×`** | `20.06 GiB` |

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
