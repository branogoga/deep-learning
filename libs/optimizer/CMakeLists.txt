dl_add_library(optimizer
    SOURCES src/stochastic_gradient_descent.cpp
    DEPS dl::core dl::neural-network)
