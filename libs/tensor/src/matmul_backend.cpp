#include "dl/tensor/matmul_backend.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <climits>
#include <cstdlib>
#include <format>
#include <fstream>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <dlfcn.h>
#include <sched.h>

#include "blocked_matmul_kernels.hpp"
#include "threads.hpp"

namespace dl {

namespace {

constexpr std::array all_backends{MatmulBackend::reference, MatmulBackend::blocked,
                                  MatmulBackend::blocked_avx2, MatmulBackend::openblas,
                                  MatmulBackend::mkl};

/// cblas_sgemm, the same in OpenBLAS and MKL: C = alpha A B + beta C. The three enums are C
/// enums, passed as int: 101 = row-major, 111 = not transposed.
using Sgemm = void (*)(int layout, int transpose_a, int transpose_b, int m, int n, int k,
                       float alpha, const float* a, int lda, const float* b, int ldb, float beta,
                       float* c, int ldc);
using SetThreads = void (*)(int threads);
constexpr int row_major = 101;
constexpr int not_transposed = 111;

/// A BLAS library loaded at run time. Loading it with RTLD_LOCAL keeps its symbols to itself,
/// so OpenBLAS and MKL, which both define cblas_sgemm, can live in one program.
struct Library {
    Sgemm sgemm{};
    SetThreads set_threads{};
    std::string description;
};

template <typename Function>
Function symbol(void* handle, const char* name) {
    return std::bit_cast<Function>(dlsym(handle, name));
}

/// The first of the names that dlopen finds, or the error of the last one.
void* open_library(const char* environment_variable, std::vector<const char*> names,
                   std::string& error) {
    if (const char* chosen = std::getenv(environment_variable); chosen != nullptr) {
        names = {chosen};
    }
    for (const char* name : names) {
        if (void* handle = dlopen(name, RTLD_NOW | RTLD_LOCAL); handle != nullptr) {
            return handle;
        }
        const char* message = dlerror();
        error = message != nullptr ? message : std::format("cannot load {}", name);
    }
    return nullptr;
}

Library load_openblas() {
    Library library;
    void* handle = open_library("DL_OPENBLAS_LIBRARY", {"libopenblas.so.0", "libopenblas.so"},
                                library.description);
    if (handle == nullptr) {
        return library;
    }
    library.sgemm = symbol<Sgemm>(handle, "cblas_sgemm");
    library.set_threads = symbol<SetThreads>(handle, "openblas_set_num_threads");
    const auto config = symbol<const char* (*)()>(handle, "openblas_get_config");
    const auto core = symbol<const char* (*)()>(handle, "openblas_get_corename");
    library.description = std::format("{}; {} kernels", config != nullptr ? config() : "OpenBLAS",
                                      core != nullptr ? core() : "unknown");
    if (library.sgemm == nullptr) {
        library.description = "the OpenBLAS library has no cblas_sgemm";
    }
    return library;
}

/// MKL_Get_Version's result (MKLVersion in mkl_types.h of oneMKL 2026).
struct MklVersion {
    int major{};
    int minor{};
    int update{};
    int patch{};
    const char* product_status{};
    const char* build{};
    const char* processor{};
    const char* platform{};
};

Library load_mkl() {
    // mkl_rt chooses its threading layer when it starts. Its own (Intel OpenMP) is not in the
    // image; GNU OpenMP comes with GCC. Overwrite = 0 leaves a value the user set.
    setenv("MKL_THREADING_LAYER", "GNU", 0);
    Library library;
    void* handle =
        open_library("DL_MKL_LIBRARY", {"libmkl_rt.so.3", "libmkl_rt.so.2", "libmkl_rt.so"},
                     library.description);
    if (handle == nullptr) {
        return library;
    }
    library.sgemm = symbol<Sgemm>(handle, "cblas_sgemm");
    library.set_threads = symbol<SetThreads>(handle, "MKL_Set_Num_Threads");
    std::array<char, 256> text{};
    if (const auto version = symbol<void (*)(char*, int)>(handle, "MKL_Get_Version_String");
        version != nullptr) {
        version(text.data(), static_cast<int>(text.size()));
    }
    library.description = std::string(text.data());
    // Without the " for Intel(R) 64 architecture applications" tail.
    library.description.erase(
        std::min(library.description.find(" for "), library.description.find_last_not_of(' ') + 1));
    if (const auto get_version = symbol<void (*)(MklVersion*)>(handle, "MKL_Get_Version");
        get_version != nullptr) {
        MklVersion version;
        get_version(&version);
        if (version.processor != nullptr) {
            library.description += std::format("; {}", version.processor);
        }
    }
    if (library.sgemm == nullptr) {
        library.description = "the MKL library has no cblas_sgemm";
    }
    return library;
}

/// Each library is loaded on first use only: asking about MKL doesn't load OpenBLAS.
const Library& library(MatmulBackend backend) {
    if (backend == MatmulBackend::openblas) {
        static const Library openblas = load_openblas();
        return openblas;
    }
    static const Library mkl = load_mkl();
    return mkl;
}

/// The count set_matmul_threads asked for, 0 for each implementation's own choice.
std::atomic<int> requested_threads{0};

/// The number in a one-line file such as /sys/.../topology/core_id, or -1.
long read_number(const std::string& path) {
    std::ifstream file(path);
    long value = -1;
    file >> value;
    return file ? value : -1;
}

/// The physical cores among the processors this process may run on (its affinity mask, which
/// taskset and docker --cpuset-cpus restrict). Two hyperthreads of one core share its
/// multiply-add units, so they count once. Linux lists each processor's core and package in
/// sysfs; without that, every processor counts.
int count_physical_cores() {
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof allowed, &allowed) != 0) {
        return static_cast<int>(std::max(1U, std::thread::hardware_concurrency()));
    }
    std::set<std::pair<long, long>> cores;
    for (std::size_t cpu = 0; cpu < static_cast<std::size_t>(CPU_SETSIZE); ++cpu) {
        if (CPU_ISSET(cpu, &allowed) == 0) {
            continue;
        }
        const std::string topology = std::format("/sys/devices/system/cpu/cpu{}/topology/", cpu);
        const long package = read_number(topology + "physical_package_id");
        const long core = read_number(topology + "core_id");
        if (package < 0 || core < 0) {
            return std::max(1, CPU_COUNT(&allowed));
        }
        cores.emplace(package, core);
    }
    return std::max(1, static_cast<int>(cores.size()));
}

/// The count last passed to each library, 0 for none yet.
std::atomic<int> openblas_threads{0};
std::atomic<int> mkl_threads{0};

/// Passes a new thread count on to the library before its next product.
void apply_threads(MatmulBackend backend, const Library& loaded) {
    const int threads = requested_threads.load();
    auto& applied = backend == MatmulBackend::openblas ? openblas_threads : mkl_threads;
    if (threads > 0 && loaded.set_threads != nullptr && applied.exchange(threads) != threads) {
        loaded.set_threads(threads);
    }
}

bool has_avx2_and_fma() {
    static const bool supported = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    }();
    return supported;
}

void reference_product(Index m, Index n, Index k, const Scalar* a, const Scalar* b, Scalar* out) {
    // i-k-j loop order walks b and out row by row (cache friendly for row-major storage).
    for (Index i = 0; i < m; ++i) {
        for (Index p = 0; p < k; ++p) {
            const Scalar a_ip = a[i * k + p];
            for (Index j = 0; j < n; ++j) {
                out[i * n + j] += a_ip * b[p * n + j];
            }
        }
    }
}

/// The blocked product on matmul_threads() threads (one for small products). Each calling
/// thread keeps its own buffers, allocated once and grown when more threads are wanted: a
/// block of A for each worker, one panel of B for all of them.
template <bool avx2>
void blocked_product(Index m, Index n, Index k, const Scalar* a, const Scalar* b, Scalar* out) {
    const int threads = detail::threads_for_product(
        static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k));
    const std::size_t a_size =
        avx2 ? blocked_kernels::avx2::packed_a_size() : blocked_kernels::generic::packed_a_size();
    const std::size_t b_size =
        avx2 ? blocked_kernels::avx2::packed_b_size() : blocked_kernels::generic::packed_b_size();
    thread_local std::vector<float> packed_a;
    thread_local std::vector<float> packed_b;
    if (packed_a.size() < a_size * static_cast<std::size_t>(threads)) {
        packed_a.resize(a_size * static_cast<std::size_t>(threads));
    }
    if (packed_b.size() < b_size) {
        packed_b.resize(b_size);
    }
    if constexpr (avx2) {
        blocked_kernels::avx2::multiply(m, n, k, a, b, out, packed_a.data(), packed_b.data(),
                                        threads);
    } else {
        blocked_kernels::generic::multiply(m, n, k, a, b, out, packed_a.data(), packed_b.data(),
                                           threads);
    }
}

MatmulBackend backend_from_environment() {
    const char* name = std::getenv("DL_MATMUL");
    if (name == nullptr || *name == '\0') {
        return resolve(MatmulBackend::automatic);
    }
    MatmulBackend backend{};
    try {
        backend = resolve(parse_matmul_backend(name));
    } catch (const std::invalid_argument& error) {
        throw std::invalid_argument(std::format("DL_MATMUL: {}", error.what()));
    }
    if (!is_available(backend)) {
        throw std::invalid_argument(
            std::format("DL_MATMUL={}: not available here: {}", name, describe(backend)));
    }
    return backend;
}

/// The backend in use, or -1 before the first use.
std::atomic<int> current_backend{-1};

} // namespace

std::span<const MatmulBackend> matmul_backends() {
    return all_backends;
}

std::string_view to_string(MatmulBackend backend) {
    switch (backend) {
    case MatmulBackend::automatic:
        return "auto";
    case MatmulBackend::reference:
        return "reference";
    case MatmulBackend::blocked:
        return "blocked";
    case MatmulBackend::blocked_avx2:
        return "blocked-avx2";
    case MatmulBackend::openblas:
        return "openblas";
    case MatmulBackend::mkl:
        return "mkl";
    }
    return "unknown";
}

MatmulBackend parse_matmul_backend(std::string_view name) {
    if (name == "auto") {
        return MatmulBackend::automatic;
    }
    for (const MatmulBackend backend : all_backends) {
        if (name == to_string(backend)) {
            return backend;
        }
    }
    throw std::invalid_argument(std::format(
        "unknown matrix product backend '{}' (expected auto, reference, blocked, blocked-avx2, "
        "openblas or mkl)",
        name));
}

bool is_available(MatmulBackend backend) {
    switch (backend) {
    case MatmulBackend::automatic:
    case MatmulBackend::reference:
    case MatmulBackend::blocked:
        return true;
    case MatmulBackend::blocked_avx2:
        return has_avx2_and_fma();
    case MatmulBackend::openblas:
    case MatmulBackend::mkl:
        return library(backend).sgemm != nullptr;
    }
    return false;
}

std::string describe(MatmulBackend backend) {
    switch (backend) {
    case MatmulBackend::automatic:
        return std::format("the fastest here: {}", to_string(resolve(backend)));
    case MatmulBackend::reference:
        return "i-p-j loops, plain x86-64";
    case MatmulBackend::blocked:
        return "cache blocks and 6 x 8 register tiles, plain x86-64 (SSE2)";
    case MatmulBackend::blocked_avx2:
        return has_avx2_and_fma() ? "cache blocks and 6 x 16 register tiles, AVX2 and FMA"
                                  : "this processor has no AVX2 and FMA";
    case MatmulBackend::openblas:
    case MatmulBackend::mkl:
        return library(backend).description;
    }
    return "unknown";
}

MatmulBackend resolve(MatmulBackend backend) {
    if (backend != MatmulBackend::automatic) {
        return backend;
    }
    for (const MatmulBackend fastest :
         {MatmulBackend::mkl, MatmulBackend::openblas, MatmulBackend::blocked_avx2}) {
        if (is_available(fastest)) {
            return fastest;
        }
    }
    return MatmulBackend::blocked;
}

MatmulBackend matmul_backend() {
    if (const int backend = current_backend.load(); backend >= 0) {
        return static_cast<MatmulBackend>(backend);
    }
    int unset = -1;
    current_backend.compare_exchange_strong(unset, static_cast<int>(backend_from_environment()));
    return static_cast<MatmulBackend>(current_backend.load());
}

void set_matmul_backend(MatmulBackend backend) {
    backend = resolve(backend);
    if (!is_available(backend)) {
        throw std::invalid_argument(std::format("matrix product backend {} is not available: {}",
                                                to_string(backend), describe(backend)));
    }
    current_backend.store(static_cast<int>(backend));
}

void set_matmul_threads(int threads) {
    if (threads < 0) {
        throw std::invalid_argument(
            std::format("set_matmul_threads: threads must be 0 or more, got {}", threads));
    }
    // Passed on before the next product; with 0, a library already loaded keeps its count.
    requested_threads.store(threads);
}

int physical_cores() {
    static const int cores = count_physical_cores();
    return cores;
}

namespace detail {

int threads_for_product(double multiply_adds) {
    // Below a 128 x 128 x 128 product, waking the other threads costs more than they save.
    constexpr double smallest_threaded_product = 128.0 * 128.0 * 128.0;
    return multiply_adds < smallest_threaded_product ? 1 : matmul_threads();
}

} // namespace detail

int matmul_threads() {
    if (const int requested = requested_threads.load(); requested > 0) {
        return requested;
    }
    if (const char* text = std::getenv("OMP_NUM_THREADS"); text != nullptr) {
        // The first number of a list such as "4,2" (OpenMP's levels of nesting).
        const int value = std::atoi(text);
        if (value > 0) {
            return value;
        }
    }
    return physical_cores();
}

Tensor matmul(const Tensor& a, const Tensor& b, MatmulBackend backend) {
    if (a.rank() != 2 || b.rank() != 2) {
        throw std::invalid_argument(std::format("matmul: expected two rank-2 tensors, got {} * {}",
                                                to_string(a.shape()), to_string(b.shape())));
    }
    const Index m = a.dim(0);
    const Index k = a.dim(1);
    const Index n = b.dim(1);
    if (b.dim(0) != k) {
        throw std::invalid_argument(std::format("matmul: inner dimensions differ: {} * {}",
                                                to_string(a.shape()), to_string(b.shape())));
    }
    backend = resolve(backend);
    if (!is_available(backend)) {
        throw std::invalid_argument(std::format("matmul: backend {} is not available: {}",
                                                to_string(backend), describe(backend)));
    }

    Tensor out = Tensor::zeros({m, n});
    if (m == 0 || n == 0 || k == 0) {
        return out;
    }
    const Scalar* a_data = a.data().data();
    const Scalar* b_data = b.data().data();
    Scalar* out_data = out.data().data();
    switch (backend) {
    case MatmulBackend::automatic: // resolved above
    case MatmulBackend::reference:
        reference_product(m, n, k, a_data, b_data, out_data);
        break;
    case MatmulBackend::blocked:
        blocked_product<false>(m, n, k, a_data, b_data, out_data);
        break;
    case MatmulBackend::blocked_avx2:
        blocked_product<true>(m, n, k, a_data, b_data, out_data);
        break;
    case MatmulBackend::openblas:
    case MatmulBackend::mkl: {
        if (std::max({m, n, k}) > static_cast<Index>(INT_MAX)) {
            throw std::invalid_argument(std::format("matmul: {} * {} is too large for 32-bit BLAS",
                                                    to_string(a.shape()), to_string(b.shape())));
        }
        const int rows = static_cast<int>(m);
        const int columns = static_cast<int>(n);
        const int depth = static_cast<int>(k);
        const Library& loaded = library(backend);
        apply_threads(backend, loaded);
        loaded.sgemm(row_major, not_transposed, not_transposed, rows, columns, depth, 1.0F, a_data,
                     depth, b_data, columns, 0.0F, out_data, columns);
        break;
    }
    }
    return out;
}

Tensor matmul(const Tensor& a, const Tensor& b) {
    return matmul(a, b, matmul_backend());
}

} // namespace dl
