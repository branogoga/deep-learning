#pragma once

#include <cstddef>

/// The blocked matrix product of blocked_matmul_kernel.ipp, compiled twice. See that file.
namespace dl::blocked_kernels {

namespace generic {
std::size_t packed_a_size();
std::size_t packed_b_size();
void multiply(std::size_t m, std::size_t n, std::size_t k, const float* a, const float* b,
              float* out, float* packed_a, float* packed_b, int threads);
} // namespace generic

namespace avx2 {
std::size_t packed_a_size();
std::size_t packed_b_size();
void multiply(std::size_t m, std::size_t n, std::size_t k, const float* a, const float* b,
              float* out, float* packed_a, float* packed_b, int threads);
} // namespace avx2

} // namespace dl::blocked_kernels
