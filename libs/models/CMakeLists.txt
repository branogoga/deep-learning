dl_add_library(models
    SOURCES src/single_neuron.cpp
    DEPS dl::core dl::nn dl::loss dl::optim dl::data)
