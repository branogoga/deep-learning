dl_add_library(models
    SOURCES
        src/checkpoint.cpp
        src/dense_regression.cpp
        src/dense_io.cpp
        src/least_squares.cpp
        src/polynomial_regression.cpp
        src/regression_metrics.cpp
        src/solver.cpp
        src/linear_regression.cpp
        src/logistic_regression.cpp
        src/logistic_optimization.cpp
        src/classification_metrics.cpp
        src/sentiment.cpp
        src/spoken_word.cpp
        src/eigenfaces.cpp
    DEPS dl::core dl::neural-network dl::loss-function dl::optimizer dl::data dl::text dl::audio dl::image dl::serialization dl::onnx
    TEST_DEPS onnxruntime::onnxruntime) # runs exported ONNX models to verify them
