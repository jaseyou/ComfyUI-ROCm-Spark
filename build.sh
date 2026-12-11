#!/usr/bin/env bash
set -euo pipefail

# 编译双架构 (默认 RDNA4 gfx1201 + RDNA3 gfx1100) libcomfy_rocm_spark.so
# 用法:
#   bash build.sh                              # 使用内置 csrc/spark_rocm 编译双架构
#   ROCM_ARCHS="gfx1201" bash build.sh         # 仅编译 RDNA4 (如 R9700 / RX 9070 系列)
#   ROCM_ARCHS="gfx1100" bash build.sh         # 仅编译 RDNA3 (如 RX 7900 XTX / XT)
#   ROCM_PATH=/opt/rocm-7.2.4 bash build.sh    # 指定自定义 ROCm 安装路径

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPARK_ROOT="${1:-${HERE}/csrc/spark_rocm}"
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
ROCM_ARCHS="${ROCM_ARCHS:-gfx1201;gfx1100}"
CXX="${ROCM_PATH}/lib/llvm/bin/clang++"
OUT_SO="${HERE}/libcomfy_rocm_spark.so"
BUILD_DIR="${HERE}/.build_objs"

if [ ! -x "$CXX" ]; then
  echo "错误: 未找到 ROCm clang++ 编译器: $CXX" >&2
  echo "请确认已安装 ROCm，或通过环境变量指定路径: ROCM_PATH=/opt/rocm bash build.sh" >&2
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

rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR"

COMMON_INC=(
  "-DTELA_ROCM=1"
  "-D__HIP_PLATFORM_AMD__=1"
  "-I${SPARK_ROOT}/compat/rocm"
  "-I${SPARK_ROOT}/src"
  "-I${ROCM_PATH}/include"
)

HIP_FLAGS=(
  -x hip
  --rocm-path="${ROCM_PATH}"
  "${ARCH_FLAGS[@]}"
  -std=c++20
  -O3
  -fPIC
  -fvisibility=default
  -Wno-unused-result
  -Wno-unused-parameter
  -Wno-unused-function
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

OBJS=()
PIDS=()
for src in "${CU_SRCS[@]}"; do
  base="$(basename "$src" .cu)"
  obj="${BUILD_DIR}/${base}.o"
  echo "[HIP] 编译 ${base}.cu (${ROCM_ARCHS})..."
  "$CXX" "${HIP_FLAGS[@]}" -c "$src" -o "$obj" &
  PIDS+=("$!")
  OBJS+=("$obj")
done

API_OBJ="${BUILD_DIR}/spark_c_api.o"
echo "[CXX] 编译 spark_c_api.cpp..."
"$CXX" -std=c++20 -O3 -fPIC "${COMMON_INC[@]}" -c "${HERE}/csrc/spark_c_api.cpp" -o "$API_OBJ" &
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

echo "[LINK] 链接生成 ${OUT_SO}..."
"$CXX" --hip-link --rocm-path="${ROCM_PATH}" \
  "${ARCH_FLAGS[@]}" \
  -shared -fPIC -Wl,-z,defs \
  "${OBJS[@]}" \
  -L"${ROCM_PATH}/lib" -Wl,-rpath,"${ROCM_PATH}/lib" -lamdhip64 \
  -o "$OUT_SO"

rm -rf "$BUILD_DIR"
ls -lh "$OUT_SO"
sha256sum "$OUT_SO"
echo "编译完成: $OUT_SO"
