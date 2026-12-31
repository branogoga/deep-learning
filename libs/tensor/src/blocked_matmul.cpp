// The blocked product for plain x86-64: SSE2, 4 floats per instruction, 16 vector registers.
// A tile of 6 x 8 sums fills 12 of them.
#include "blocked_matmul_kernels.hpp"

#define DL_KERNEL_NAMESPACE generic
#define DL_KERNEL_VECTOR_BYTES 16
#define DL_KERNEL_TILE_ROWS 6
#define DL_KERNEL_TILE_VECTORS 2
#include "blocked_matmul_kernel.ipp"
