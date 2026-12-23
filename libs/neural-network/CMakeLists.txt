dl_add_library(neural-network
    SOURCES src/dense.cpp src/sigmoid.cpp
    DEPS dl::core dl::tensor
    TEST_DEPS dl::loss-function) # gradient checks measure a real loss
