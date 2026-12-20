dl_add_library(onnx
    SOURCES src/model_builder.cpp
    DEPS dl::tensor
    PRIVATE_DEPS ONNX::onnx
    TEST_DEPS ONNX::onnx) # tests parse the generated protobuf
