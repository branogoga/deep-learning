dl_add_library(tensor
    SOURCES src/tensor.cpp src/sparse_matrix.cpp src/eigen_decomposition.cpp
    DEPS dl::core)
