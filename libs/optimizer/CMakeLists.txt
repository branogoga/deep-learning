dl_add_library(optimizer
    SOURCES src/stochastic_gradient_descent.cpp src/optimizer.cpp src/lbfgs.cpp
    DEPS dl::core dl::neural-network)
