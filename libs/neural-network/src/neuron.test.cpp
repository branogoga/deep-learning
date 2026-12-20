#include "dl/neural-network/neuron.hpp"

#include <array>
#include <vector>

#include <gtest/gtest.h>

#include "dl/loss-function/mse.hpp"
#include "dl/testing/gradient_check.hpp"

namespace dl::neural_network {
namespace {

TEST(Neuron, ForwardIsAffine) {
    const Neuron n{2.0F, 1.0F};
    EXPECT_FLOAT_EQ(n.forward(0.0F), 1.0F);
    EXPECT_FLOAT_EQ(n.forward(3.0F), 7.0F);
    EXPECT_FLOAT_EQ(n.forward(-1.0F), -1.0F);
}

TEST(Neuron, BackwardAccumulatesGradients) {
    Neuron n{2.0F, 1.0F};
    const Scalar dx = n.backward(3.0F, 0.5F);
    EXPECT_FLOAT_EQ(n.weight().grad, 1.5F); // g * x
    EXPECT_FLOAT_EQ(n.bias().grad, 0.5F);   // g
    EXPECT_FLOAT_EQ(dx, 1.0F);              // g * w

    n.backward(1.0F, 1.0F);
    EXPECT_FLOAT_EQ(n.weight().grad, 2.5F);
    EXPECT_FLOAT_EQ(n.bias().grad, 1.5F);

    n.zero_grad();
    EXPECT_FLOAT_EQ(n.weight().grad, 0.0F);
    EXPECT_FLOAT_EQ(n.bias().grad, 0.0F);
}

TEST(Neuron, ParametersExposeWeightAndBias) {
    Neuron n{2.0F, 1.0F};
    const auto params = n.parameters();
    EXPECT_EQ(params[0], &n.weight());
    EXPECT_EQ(params[1], &n.bias());
}

// Analytic gradients from backward() must match finite differences of the full loss.
TEST(Neuron, GradientMatchesNumericalEstimate) {
    Neuron n{0.7F, -0.3F};
    const std::vector<Scalar> xs{-1.0F, -0.2F, 0.4F, 1.3F};
    const std::vector<Scalar> ys{-1.5F, 0.6F, 1.7F, 3.4F};

    const auto loss = [&] {
        std::vector<Scalar> pred;
        for (const Scalar x : xs) {
            pred.push_back(n.forward(x));
        }
        return loss_function::mse(pred, ys);
    };

    std::vector<Scalar> pred;
    for (const Scalar x : xs) {
        pred.push_back(n.forward(x));
    }
    const std::vector<Scalar> grad = loss_function::mse_grad(pred, ys);
    n.zero_grad();
    for (std::size_t i = 0; i < xs.size(); ++i) {
        n.backward(xs[i], grad[i]);
    }

    EXPECT_NEAR(n.weight().grad, testing::numerical_gradient(loss, n.weight().value), 1e-3);
    EXPECT_NEAR(n.bias().grad, testing::numerical_gradient(loss, n.bias().value), 1e-3);
}

} // namespace
} // namespace dl::neural_network
