// Extra CUDA device declarations used by helium_decode.cu, force-included (clang -include) by
// scripts/check_cuda.sh on top of the minimal cuda_runtime.h stub. Not used for real builds.
#pragma once
#include "cuda_runtime.h"
__device__ unsigned atomicAdd(unsigned*, unsigned);
__device__ unsigned long long atomicAdd(unsigned long long*, unsigned long long);
__device__ unsigned atomicOr(unsigned*, unsigned);
