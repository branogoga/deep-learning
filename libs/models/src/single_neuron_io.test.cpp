#include "dl/models/single_neuron_io.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>
#include <onnxruntime_cxx_api.h>

namespace dl::models {
namespace {

std::filesystem::path temp_path(const char* name) {
    return std::filesystem::path(::testing::TempDir()) / name;
}

TEST(SingleNeuronIo, StateUsesDenseLayerLayout) {
    const serialization::TensorMap state = single_neuron_state(neural_network::Neuron{2.0F, 1.0F});
    EXPECT_EQ(state.at("weight"), Tensor({1, 1}, {2.0F}));
    EXPECT_EQ(state.at("bias"), Tensor({1}, {1.0F}));
}

TEST(SingleNeuronIo, FromStateRejectsBadState) {
    EXPECT_THROW((void)single_neuron_from_state({}), std::runtime_error);
    EXPECT_THROW((void)single_neuron_from_state(
                     {{"weight", Tensor({2}, {1, 2})}, {"bias", Tensor({1}, {0})}}),
                 std::runtime_error);
}

TEST(SingleNeuronIo, SafetensorsRoundTrip) {
    const auto path = temp_path("dl_neuron_test.safetensors");
    save_single_neuron(path, neural_network::Neuron{-0.75F, 3.25F});

    const neural_network::Neuron loaded = load_single_neuron(path);
    EXPECT_FLOAT_EQ(loaded.weight().value, -0.75F);
    EXPECT_FLOAT_EQ(loaded.bias().value, 3.25F);
    std::filesystem::remove(path);
}

TEST(SingleNeuronIo, LoadRejectsOtherModels) {
    const auto path = temp_path("dl_not_a_neuron.safetensors");
    serialization::save_safetensors(path, single_neuron_state(neural_network::Neuron{}),
                                    {{"model", "mlp"}});
    EXPECT_THROW((void)load_single_neuron(path), std::runtime_error);
    std::filesystem::remove(path);
}

TEST(SingleNeuronIo, OnnxModelPassesTheChecker) {
    EXPECT_NO_THROW(single_neuron_to_onnx(neural_network::Neuron{2.0F, 1.0F}).check());
}

// The real interoperability test: ONNX Runtime (an independent implementation) must
// compute exactly what our own forward() computes.
TEST(SingleNeuronIo, OnnxRuntimeMatchesForward) {
    const neural_network::Neuron neuron{2.5F, -0.5F};
    const auto path = temp_path("dl_neuron_test.onnx");
    export_single_neuron_onnx(path, neuron);

    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "dl-test"};
    Ort::SessionOptions options;
    Ort::Session session{env, path.c_str(), options};

    std::vector<float> x{-2.0F, 0.0F, 1.0F, 3.5F};
    const std::array<std::int64_t, 2> shape{static_cast<std::int64_t>(x.size()), 1};
    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input =
        Ort::Value::CreateTensor<float>(memory, x.data(), x.size(), shape.data(), shape.size());

    const std::array<const char*, 1> input_names{"x"};
    const std::array<const char*, 1> output_names{"y"};
    auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names.data(), &input, 1,
                               output_names.data(), 1);

    ASSERT_EQ(outputs.size(), 1U);
    const auto type_and_shape = outputs[0].GetTensorTypeAndShapeInfo();
    ASSERT_EQ(type_and_shape.GetShape(), (std::vector<std::int64_t>{4, 1}));
    const float* y = outputs[0].GetTensorData<float>();
    for (std::size_t i = 0; i < x.size(); ++i) {
        EXPECT_FLOAT_EQ(y[i], neuron.forward(x[i])) << "x = " << x[i];
    }
    std::filesystem::remove(path);
}

} // namespace
} // namespace dl::models
