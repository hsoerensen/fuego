// Stands in for PyTorch's header: the attention has no dropout, so the state is never used.
#pragma once
#include <cstdint>
#include <tuple>
#include <curand_kernel.h>
namespace at { struct PhiloxCudaState { uint64_t s = 0, o = 0; bool captured_ = false; PhiloxCudaState() = default; __host__ __device__ PhiloxCudaState(uint64_t a, uint64_t b) : s(a), o(b) {} };
namespace cuda::philox { __host__ __device__ inline std::tuple<uint64_t, uint64_t> unpack(PhiloxCudaState p) { return {p.s, p.o}; } } }
