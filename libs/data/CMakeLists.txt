dl_add_library(data
    SOURCES
        src/synthetic.cpp
        src/standardization.cpp
        src/polynomial_features.cpp
        src/csv.cpp
        src/california_housing.cpp
        src/split.cpp
        src/logic_gates.cpp
        src/clusters.cpp
        src/iris.cpp
        src/breast_cancer.cpp
        src/correlation.cpp
        src/movie_reviews.cpp
        src/shapes.cpp
    DEPS dl::core dl::tensor)
