// The blocked product for AVX2 and FMA: 8 floats per instruction, multiply and add in one.
// A tile of 6 x 16 sums fills 12 of the 16 vector registers. CMakeLists.txt compiles this
// file alone with -mavx2 -mfma -ffp-contract=fast; it runs only where the processor has both.
#include "blocked_matmul_kernels.hpp"

#define DL_KERNEL_NAMESPACE avx2
#define DL_KERNEL_VECTOR_BYTES 32
#define DL_KERNEL_TILE_ROWS 6
#define DL_KERNEL_TILE_VECTORS 2
#include "blocked_matmul_kernel.ipp"
