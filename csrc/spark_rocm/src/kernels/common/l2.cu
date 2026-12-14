#include "kernels/common/l2.h"
#include "kernels/common/l2.cuh"

namespace h3::l2 {

bool hints_enabled() {
  return TELA_L2_HINTS != 0;
}

int cuda_toolkit_version() {
#if defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__)
  return __CUDACC_VER_MAJOR__ * 1000 + __CUDACC_VER_MINOR__ * 10;
#else
  return CUDART_VERSION;
#endif
}

}
