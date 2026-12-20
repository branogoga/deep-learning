dl_add_library(nn
    SOURCES src/neuron.cpp
    DEPS dl::core dl::tensor
    TEST_DEPS dl::loss) # gradient checks measure a real loss
