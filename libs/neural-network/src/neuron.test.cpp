#include "dl/neural-network/neuron.hpp"

#include <array>
#include <vector>

#include <gtest/gtest.h>

#include "dl/loss-function/mean_squared_error.hpp"
#include "dl/testing/gradient_check.hpp"

namespace dl::neural_network {
namespace {

TEST(Neuron, ForwardIsAffine) {
    const Neuron neuron{2.0F, 1.0F};
    EXPECT_FLOAT_EQ(neuron.forward(0.0F), 1.0F);
    EXPECT_FLOAT_EQ(neuron.forward(3.0F), 7.0F);
    EXPECT_FLOAT_EQ(neuron.forward(-1.0F), -1.0F);
}

TEST(Neuron, BackwardAccumulatesGradients) {
    Neuron neuron{2.0F, 1.0F};
    const Scalar dx = neuron.backward(3.0F, 0.5F);
    EXPECT_FLOAT_EQ(neuron.weight().gradient, 1.5F); // g * x
    EXPECT_FLOAT_EQ(neuron.bias().gradient, 0.5F);   // g
    EXPECT_FLOAT_EQ(dx, 1.0F);                       // g * w

    neuron.backward(1.0F, 1.0F);
    EXPECT_FLOAT_EQ(neuron.weight().gradient, 2.5F);
    EXPECT_FLOAT_EQ(neuron.bias().gradient, 1.5F);

    neuron.zero_gradient();
    EXPECT_FLOAT_EQ(neuron.weight().gradient, 0.0F);
    EXPECT_FLOAT_EQ(neuron.bias().gradient, 0.0F);
}

TEST(Neuron, ParametersExposeWeightAndBias) {
    Neuron neuron{2.0F, 1.0F};
    const auto parameters = neuron.parameters();
    EXPECT_EQ(&parameters[0].get(), &neuron.weight());
    EXPECT_EQ(&parameters[1].get(), &neuron.bias());

    parameters[0].get().value = 5.0F; // references, not copies
    EXPECT_FLOAT_EQ(neuron.weight().value, 5.0F);
}

// Analytic gradients from backward() must match finite differences of the full loss.
TEST(Neuron, GradientMatchesNumericalEstimate) {
    Neuron neuron{0.7F, -0.3F};
    const std::vector<Scalar> xs{-1.0F, -0.2F, 0.4F, 1.3F};
    const std::vector<Scalar> ys{-1.5F, 0.6F, 1.7F, 3.4F};

    const auto loss = [&] {
        std::vector<Scalar> predictions;
        for (const Scalar x : xs) {
            predictions.push_back(neuron.forward(x));
        }
        return loss_function::mean_squared_error(predictions, ys);
    };

    std::vector<Scalar> predictions;
    for (const Scalar x : xs) {
        predictions.push_back(neuron.forward(x));
    }
    const std::vector<Scalar> gradient =
        loss_function::mean_squared_error_gradient(predictions, ys);
    neuron.zero_gradient();
    for (std::size_t i = 0; i < xs.size(); ++i) {
        neuron.backward(xs[i], gradient[i]);
    }

    EXPECT_NEAR(neuron.weight().gradient, testing::numerical_gradient(loss, neuron.weight().value),
                1e-3);
    EXPECT_NEAR(neuron.bias().gradient, testing::numerical_gradient(loss, neuron.bias().value),
                1e-3);
}

} // namespace
} // namespace dl::neural_network
