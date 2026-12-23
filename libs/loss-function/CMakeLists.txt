dl_add_library(loss-function
    SOURCES src/mean_squared_error.cpp src/binary_cross_entropy.cpp
    DEPS dl::tensor)
