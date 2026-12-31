#pragma once

#include <span>
#include <string>
#include <string_view>

#include "dl/tensor/tensor.hpp"

namespace dl {

/// The ways matmul(Tensor, Tensor) can compute a dense product. All give the same result up to
/// rounding; reference and blocked give exactly the same floats.
enum class MatmulBackend {
    automatic,    ///< the fastest this computer has: mkl, openblas, blocked_avx2, blocked
    reference,    ///< the plain i-p-j loop of chapter 2.5, for plain x86-64
    blocked,      ///< cache blocks and register tiles, for plain x86-64 (SSE2)
    blocked_avx2, ///< the same, compiled for AVX2 and FMA: needs a processor that has both
    openblas,     ///< OpenBLAS's sgemm, from libopenblas.so.0 if it can be loaded
    mkl,          ///< Intel MKL's sgemm, from libmkl_rt.so.3 (or .so.2) if it can be loaded
};

/// Every backend except automatic, in the order above.
std::span<const MatmulBackend> matmul_backends();

/// "auto", "reference", "blocked", "blocked-avx2", "openblas", "mkl".
std::string_view to_string(MatmulBackend backend);

/// The backend of that name; throws std::invalid_argument for any other name.
MatmulBackend parse_matmul_backend(std::string_view name);

/// Whether the backend can run here: the processor has the instructions, or the library was
/// found. The libraries are looked for (and loaded) on the first call that needs them;
/// $DL_OPENBLAS_LIBRARY and $DL_MKL_LIBRARY name other files to load.
bool is_available(MatmulBackend backend);

/// What the backend is on this computer, e.g. "OpenBLAS 0.3.29 DYNAMIC_ARCH ... Haswell", or
/// why it is not available.
std::string describe(MatmulBackend backend);

/// automatic -> the first available of mkl, openblas, blocked_avx2, blocked; any other backend
/// stays itself.
MatmulBackend resolve(MatmulBackend backend);

/// The backend matmul(a, b) uses, never automatic. Until set_matmul_backend is called it is
/// the one $DL_MATMUL names (throws std::invalid_argument if that is not a backend's name or
/// not available), else automatic.
MatmulBackend matmul_backend();

/// Makes matmul(a, b) use this backend from now on, in every thread. Throws
/// std::invalid_argument if it is not available.
void set_matmul_backend(MatmulBackend backend);

/// Makes matmul(a, b) use `backend` until the end of the scope, then the one before: for
/// tests that need the reference loop's exact floats.
class ScopedMatmulBackend {
public:
    explicit ScopedMatmulBackend(MatmulBackend backend) : previous_(matmul_backend()) {
        set_matmul_backend(backend);
    }
    ~ScopedMatmulBackend() { set_matmul_backend(previous_); }
    ScopedMatmulBackend(const ScopedMatmulBackend&) = delete;
    ScopedMatmulBackend& operator=(const ScopedMatmulBackend&) = delete;

private:
    MatmulBackend previous_;
};

/// How many threads the products may use, dense and sparse. 0 leaves each one its own choice:
/// for OpenBLAS and MKL their defaults (or $OPENBLAS_NUM_THREADS, $MKL_NUM_THREADS), for the
/// blocked loops and the sparse products $OMP_NUM_THREADS or else physical_cores(). The
/// reference loop always uses one thread, and the blocked loops and sparse products use one for
/// products under 128 x 128 x 128 multiply-adds.
void set_matmul_threads(int threads);

/// The physical cores among the processors this process may run on, detected once: Linux's
/// sysfs topology, restricted to the affinity mask (taskset, docker --cpuset-cpus). The two
/// hyperthreads of a core count once, since they share its multiply-add units.
int physical_cores();

/// The threads the blocked loops and the sparse products use for a large product:
/// set_matmul_threads's count if not 0,
/// else $OMP_NUM_THREADS if set, else physical_cores().
int matmul_threads();

/// (m x k) * (k x n) -> (m x n) with the given backend (automatic is resolved first). Throws
/// std::invalid_argument if the shapes don't fit or the backend is not available.
Tensor matmul(const Tensor& a, const Tensor& b, MatmulBackend backend);

} // namespace dl
