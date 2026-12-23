#include "dl/neural-network/sigmoid.hpp"

#include <cmath>
#include <stdexcept>

#include <gtest/gtest.h>

#include "dl/loss-function/mean_squared_error.hpp"
#include "dl/testing/gradient_check.hpp"

namespace dl::neural_network {
namespace {

TEST(Sigmoid, KnownValuesAndSymmetry) {
    EXPECT_FLOAT_EQ(sigmoid(0.0F), 0.5F);
    EXPECT_NEAR(sigmoid(1.0F), 0.7310586F, 1e-6);
    EXPECT_NEAR(sigmoid(-2.0F), 0.1192029F, 1e-6);
    for (const Scalar z : {-7.0F, -1.5F, 0.3F, 4.0F}) {
        EXPECT_NEAR(sigmoid(-z), 1.0F - sigmoid(z), 1e-6) << "z = " << z;
    }
}

TEST(Sigmoid, StaysFiniteForHugeInputs) {
    // The naive 1 / (1 + exp(-z)) computes exp(1000) = inf for z = -1000.
    EXPECT_EQ(sigmoid(-1000.0F), 0.0F);
    EXPECT_EQ(sigmoid(1000.0F), 1.0F);
    EXPECT_FALSE(std::isnan(sigmoid_derivative(-1000.0F)));
    EXPECT_EQ(sigmoid_derivative(1000.0F), 0.0F);
}

TEST(Sigmoid, DerivativeIsSigmoidTimesOneMinusSigmoid) {
    EXPECT_FLOAT_EQ(sigmoid_derivative(0.0F), 0.25F); // the largest slope
    for (const Scalar z : {-6.0F, -2.0F, -0.5F, 0.0F, 0.7F, 3.0F}) {
        float value = z;
        const Scalar numerical =
            testing::numerical_gradient([&] { return sigmoid(value); }, value, 1e-3F);
        EXPECT_NEAR(sigmoid_derivative(z), numerical, 1e-4) << "z = " << z;
    }
    // Saturation: at |z| = 10 the slope is below 5e-5, so almost no gradient flows back.
    EXPECT_LT(sigmoid_derivative(10.0F), 5e-5F);
}

TEST(Sigmoid, LayerForwardAndBackward) {
    const Sigmoid layer;
    const Tensor inputs({2, 2}, {0.0F, 1.0F, -2.0F, 3.0F});
    const Tensor outputs = layer.forward(inputs);
    ASSERT_EQ(outputs.shape(), inputs.shape());
    for (Index i = 0; i < inputs.size(); ++i) {
        EXPECT_FLOAT_EQ(outputs[i], sigmoid(inputs[i]));
    }

    const Tensor output_gradient({2, 2}, {1.0F, 2.0F, -1.0F, 0.5F});
    const Tensor input_gradient = layer.backward(outputs, output_gradient);
    for (Index i = 0; i < inputs.size(); ++i) {
        EXPECT_NEAR(input_gradient[i], output_gradient[i] * sigmoid_derivative(inputs[i]), 1e-7);
    }
}

TEST(Sigmoid, BackwardMatchesNumericalGradientOfALoss) {
    const Sigmoid layer;
    Tensor inputs({3, 1}, {-1.0F, 0.2F, 2.5F});
    const Tensor targets({3, 1}, {1.0F, 0.0F, 1.0F});
    const auto loss = [&] {
        return loss_function::mean_squared_error(layer.forward(inputs), targets);
    };
    const Tensor outputs = layer.forward(inputs);
    const Tensor input_gradient =
        layer.backward(outputs, loss_function::mean_squared_error_gradient(outputs, targets));
    for (Index i = 0; i < inputs.size(); ++i) {
        EXPECT_NEAR(input_gradient[i], testing::numerical_gradient(loss, inputs[i], 1e-3F), 1e-4)
            << "element " << i;
    }
}

TEST(Sigmoid, BackwardRejectsShapeMismatch) {
    const Sigmoid layer;
    EXPECT_THROW((void)layer.backward(Tensor({2, 1}), Tensor({1, 2})), std::invalid_argument);
}

} // namespace
} // namespace dl::neural_network
