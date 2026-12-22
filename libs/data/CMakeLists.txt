dl_add_library(data
    SOURCES
        src/synthetic.cpp
        src/standardization.cpp
        src/polynomial_features.cpp
        src/csv.cpp
        src/california_housing.cpp
        src/split.cpp
    DEPS dl::core dl::tensor)
