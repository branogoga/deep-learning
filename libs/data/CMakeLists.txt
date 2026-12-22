dl_add_library(data
    SOURCES src/synthetic.cpp src/standardization.cpp src/polynomial_features.cpp
    DEPS dl::core dl::tensor)
