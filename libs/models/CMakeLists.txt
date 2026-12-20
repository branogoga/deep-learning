dl_add_library(models
    SOURCES
        src/single_neuron.cpp
        src/single_neuron_io.cpp
    DEPS dl::core dl::neural-network dl::loss-function dl::optimizer dl::data dl::serialization dl::onnx
    TEST_DEPS onnxruntime::onnxruntime) # runs exported ONNX models to verify them
