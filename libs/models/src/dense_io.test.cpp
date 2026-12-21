#include "dl/models/dense_io.hpp"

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

neural_network::Dense plane_layer() {
    // z = 3x - 2y + 1
    return neural_network::Dense{Tensor({1, 2}, {3.0F, -2.0F}), Tensor({1}, {1.0F})};
}

TEST(DenseIo, StateHoldsWeightAndBias) {
    const serialization::TensorMap state = dense_state(plane_layer());
    EXPECT_EQ(state.at("weight"), Tensor({1, 2}, {3.0F, -2.0F}));
    EXPECT_EQ(state.at("bias"), Tensor({1}, {1.0F}));
}

TEST(DenseIo, FromStateRejectsBadState) {
    EXPECT_THROW((void)dense_from_state({}), std::runtime_error);
    EXPECT_THROW((void)dense_from_state({{"weight", Tensor({1, 2})}}), std::runtime_error);
    EXPECT_THROW((void)dense_from_state({{"weight", Tensor({2, 3})}, {"bias", Tensor({3})}}),
                 std::runtime_error); // bias must be [outputs] = [2]
}

TEST(DenseIo, SafetensorsRoundTrip) {
    const neural_network::Dense layer{Tensor({2, 3}, {1.0F, -2.0F, 0.5F, 0.0F, 4.0F, -0.25F}),
                                      Tensor({2}, {0.125F, -7.0F})};
    const auto path = temp_path("dl_dense_test.safetensors");
    save_dense(path, layer);

    const neural_network::Dense loaded = load_dense(path);
    EXPECT_EQ(loaded.weight().value, layer.weight().value);
    EXPECT_EQ(loaded.bias().value, layer.bias().value);
    std::filesystem::remove(path);
}

TEST(DenseIo, LoadRejectsOtherModels) {
    const auto path = temp_path("dl_not_dense.safetensors");
    serialization::save_safetensors(path, dense_state(plane_layer()),
                                    {{"model", "mlp"}, {"format_version", "1"}});
    EXPECT_THROW((void)load_dense(path), std::runtime_error);
    serialization::save_safetensors(path, dense_state(plane_layer()), {});
    EXPECT_THROW((void)load_dense(path), std::runtime_error);
    std::filesystem::remove(path);
}

TEST(DenseIo, OnnxModelPassesTheChecker) {
    EXPECT_NO_THROW(dense_to_onnx(plane_layer()).check());
}

// ONNX Runtime, an independent implementation, must compute what our forward() computes.
TEST(DenseIo, OnnxRuntimeMatchesForward) {
    const neural_network::Dense layer{Tensor({2, 3}, {1.0F, -2.0F, 0.5F, 0.0F, 4.0F, -0.25F}),
                                      Tensor({2}, {0.125F, -7.0F})};
    const auto path = temp_path("dl_dense_test.onnx");
    export_dense_onnx(path, layer);

    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "dl-test"};
    Ort::SessionOptions options;
    Ort::Session session{env, path.c_str(), options};

    Tensor inputs({4, 3},
                  {-2.0F, 0.0F, 1.0F, 3.5F, 1.0F, -1.0F, 0.25F, 0.5F, 0.75F, 0.0F, 0.0F, 0.0F});
    const std::array<std::int64_t, 2> shape{4, 3};
    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input = Ort::Value::CreateTensor<float>(memory, inputs.data().data(), inputs.size(),
                                                       shape.data(), shape.size());

    const std::array<const char*, 1> input_names{"x"};
    const std::array<const char*, 1> output_names{"y"};
    auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names.data(), &input, 1,
                               output_names.data(), 1);

    ASSERT_EQ(outputs.size(), 1U);
    ASSERT_EQ(outputs[0].GetTensorTypeAndShapeInfo().GetShape(), (std::vector<std::int64_t>{4, 2}));
    const float* y = outputs[0].GetTensorData<float>();
    const Tensor expected = layer.forward(inputs);
    for (Index i = 0; i < expected.size(); ++i) {
        EXPECT_FLOAT_EQ(y[i], expected[i]) << "element " << i;
    }
    std::filesystem::remove(path);
}

} // namespace
} // namespace dl::models
