dl_add_library(serialization
    SOURCES src/safetensors.cpp
    DEPS dl::tensor
    PRIVATE_DEPS nlohmann_json::nlohmann_json
    TEST_DEPS nlohmann_json::nlohmann_json) # tests inspect the JSON header
