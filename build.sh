#!/usr/bin/env bash
set -euo pipefail

# 编译双架构 (默认 RDNA4 gfx1201 + RDNA3 gfx1100) libcomfy_rocm_spark.so
# 同时兼容标准 /opt/rocm (ROCm 7.x) 与 PyTorch ROCm 10.2.0 wheels (_rocm_sdk_core / _rocm_sdk_devel)
# 用法:
#   bash build.sh                              # 自动探测 ROCm 并编译双架构
#   ROCM_ARCHS="gfx1201" bash build.sh         # 仅编译 RDNA4 (R9700 / RX 9070 系列)
#   ROCM_ARCHS="gfx1100" bash build.sh         # 仅编译 RDNA3 (RX 7900 XTX / XT)
#   ROCM_PATH=/opt/rocm-7.2.4 bash build.sh    # 指定自定义 ROCm 安装路径

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPARK_ROOT="${1:-${HERE}/csrc/spark_rocm}"
ROCM_ARCHS="${ROCM_ARCHS:-gfx1201;gfx1100}"
OUT_SO="${HERE}/libcomfy_rocm_spark.so"
BUILD_DIR="${HERE}/.build_objs"

# 自动探测 ROCm SDK（优先显式 ROCM_PATH，其次当前 Python 环境的 PyTorch _rocm_sdk_core 匹配运行期 ABI，最后系统 /opt/rocm）
ROCM_PATH="${ROCM_PATH:-}"
ROCM_INC_EXTRA=""
if [ -z "$ROCM_PATH" ]; then
  PY_SDK="$(python3 - <<'PY' 2>/dev/null || true
import importlib.util, pathlib
for pkg in ("_rocm_sdk_core", "_rocm_sdk_devel"):
    spec = importlib.util.find_spec(pkg)
    if spec and spec.submodule_search_locations:
        p = pathlib.Path(spec.submodule_search_locations[0])
        if (p / "lib/llvm/bin/clang++").is_file():
            print(p)
            break
PY
)"
  if [ -n "$PY_SDK" ]; then
    ROCM_PATH="$PY_SDK"
    DEV_CAND="$(dirname "$PY_SDK")/_rocm_sdk_devel"
    [ -d "$DEV_CAND/include" ] && ROCM_INC_EXTRA="-I${DEV_CAND}/include"
  elif [ -x "/opt/rocm/lib/llvm/bin/clang++" ]; then
    ROCM_PATH="/opt/rocm"
  fi
fi

CXX="${ROCM_PATH}/lib/llvm/bin/clang++"
if [ -z "$ROCM_PATH" ] || [ ! -x "$CXX" ]; then
  echo "错误: 未找到 ROCm clang++ 编译器: $CXX" >&2
  echo "请确认已安装 ROCm 或 PyTorch ROCm SDK，或指定路径: ROCM_PATH=/opt/rocm bash build.sh" >&2
  exit 1
fi
if [ ! -d "${SPARK_ROOT}/src/kernels/attn/spark" ]; then
  echo "错误: 未找到内核源码目录: ${SPARK_ROOT}/src/kernels/attn/spark" >&2
  exit 1
fi

ARCH_FLAGS=()
IFS=';,' read -r -a ARCH_LIST <<< "$ROCM_ARCHS"
for arch in "${ARCH_LIST[@]}"; do
  arch="$(echo "$arch" | xargs)"
  [ -n "$arch" ] && ARCH_FLAGS+=("--offload-arch=${arch}")
done
if [ "${#ARCH_FLAGS[@]}" -eq 0 ]; then
  echo "错误: ROCM_ARCHS 为空，示例: ROCM_ARCHS=\"gfx1201;gfx1100\"" >&2
  exit 1
fi

# 探测 device bitcode 目录（ROCm 10.2 wheels 位于 lib/llvm/amdgcn/bitcode）
BC_FLAG=()
for bc_dir in "${ROCM_PATH}/amdgcn/bitcode" "${ROCM_PATH}/lib/llvm/amdgcn/bitcode"; do
  if [ -f "${bc_dir}/ocml.bc" ]; then
    BC_FLAG=("--rocm-device-lib-path=${bc_dir}")
    break
  fi
done

rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR"

COMMON_INC=(
  "-DTELA_ROCM=1"
  "-D__HIP_PLATFORM_AMD__=1"
  "-I${SPARK_ROOT}/compat/rocm"
  "-I${SPARK_ROOT}/src"
  "-I${ROCM_PATH}/include"
)
[ -n "$ROCM_INC_EXTRA" ] && COMMON_INC+=("$ROCM_INC_EXTRA")

HIP_FLAGS=(
  -x hip
  --rocm-path="${ROCM_PATH}"
  "${BC_FLAG[@]}"
  "${ARCH_FLAGS[@]}"
  -std=c++20
  -O3
  -fPIC
  -fvisibility=default
  -Wno-unused-result
  -Wno-unused-parameter
  -Wno-unused-function
  -Wno-unused-value
  "${COMMON_INC[@]}"
)

CU_SRCS=(
  "${SPARK_ROOT}/src/kernels/attn/spark/quantize.cu"
  "${SPARK_ROOT}/src/kernels/attn/spark/summarize.cu"
  "${SPARK_ROOT}/src/kernels/attn/spark/route.cu"
  "${SPARK_ROOT}/src/kernels/attn/spark/exact.cu"
  "${SPARK_ROOT}/src/kernels/attn/spark/reblock.cu"
  "${SPARK_ROOT}/src/kernels/attn/spark/spark.cu"
)

echo "[INFO] ROCM_PATH=${ROCM_PATH} | ARCHS=${ROCM_ARCHS}"

OBJS=()
PIDS=()
for src in "${CU_SRCS[@]}"; do
  base="$(basename "$src" .cu)"
  obj="${BUILD_DIR}/${base}.o"
  EXTRA_CU_FLAGS=()
  if [ "$base" = "reblock" ]; then
    # 消除 Clang HIP 默认 FMA 收缩在 SMEM/Global 路径间造成的边界索引漂移
    EXTRA_CU_FLAGS+=("-ffp-contract=off")
  fi
  echo "[HIP] 编译 ${base}.cu (${ROCM_ARCHS})..."
  "$CXX" "${HIP_FLAGS[@]}" "${EXTRA_CU_FLAGS[@]}" -c "$src" -o "$obj" &
  PIDS+=("$!")
  OBJS+=("$obj")
done

API_OBJ="${BUILD_DIR}/spark_c_api.o"
echo "[CXX] 编译 spark_c_api.cpp..."
"$CXX" -std=c++20 -O3 -fPIC -Wno-unused-value "${COMMON_INC[@]}" -c "${HERE}/csrc/spark_c_api.cpp" -o "$API_OBJ" &
PIDS+=("$!")
OBJS+=("$API_OBJ")

FAIL=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then
    FAIL=1
  fi
done
if [ "$FAIL" -ne 0 ]; then
  echo "错误: 编译失败，请检查上方报错信息。" >&2
  rm -rf "$BUILD_DIR"
  exit 1
fi

# 兼容仅含 libamdhip64.so.7（无无版本号 .so 软链）的 ROCm 10.2 wheels
LINK_EXTRA_FLAGS=()
LINK_LIB_DIRS=("-L${ROCM_PATH}/lib" "-Wl,-rpath,${ROCM_PATH}/lib")
if [ ! -e "${ROCM_PATH}/lib/libamdhip64.so" ]; then
  HIP_SO="$(ls "${ROCM_PATH}/lib"/libamdhip64.so.* 2>/dev/null | head -n1 || true)"
  if [ -n "$HIP_SO" ]; then
    ln -sf "$HIP_SO" "${BUILD_DIR}/libamdhip64.so"
    LINK_EXTRA_FLAGS+=("-no-hip-rt")
    LINK_LIB_DIRS=("-L${BUILD_DIR}" "-L${ROCM_PATH}/lib" "-Wl,-rpath,${ROCM_PATH}/lib")
  fi
fi

echo "[LINK] 链接生成 ${OUT_SO}..."
"$CXX" --hip-link --rocm-path="${ROCM_PATH}" "${BC_FLAG[@]}" \
  "${ARCH_FLAGS[@]}" \
  "${LINK_EXTRA_FLAGS[@]}" \
  -shared -fPIC -Wl,-z,defs \
  "${OBJS[@]}" \
  "${LINK_LIB_DIRS[@]}" -lamdhip64 \
  -o "$OUT_SO"

rm -rf "$BUILD_DIR"
ls -lh "$OUT_SO"
sha256sum "$OUT_SO"
echo "编译完成: $OUT_SO"
