dl_add_library(tensor
    SOURCES
        src/tensor.cpp
        src/sparse_matrix.cpp
        src/eigen_decomposition.cpp
        src/matmul_backend.cpp
        src/blocked_matmul.cpp
        src/blocked_matmul_avx2.cpp
    DEPS dl::core
    PRIVATE_DEPS ${CMAKE_DL_LIBS} OpenMP::OpenMP_CXX)

# Only this file may use AVX2 and FMA: the program checks the processor before calling it.
# -ffp-contract=fast lets the compiler turn a * b + c into one fused multiply-add.
set_source_files_properties(src/blocked_matmul_avx2.cpp PROPERTIES
    COMPILE_OPTIONS "-mavx2;-mfma;-ffp-contract=fast")
