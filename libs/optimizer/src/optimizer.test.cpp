#include "dl/optimizer/optimizer.hpp"

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "dl/optimizer/lbfgs.hpp"
#include "dl/optimizer/stochastic_gradient_descent.hpp"

namespace dl::optimizer {
namespace {

using neural_network::Parameter;
using neural_network::ParameterReference;

/// Two steps of the optimizer on one weight w = 1 whose gradient is always 2.
std::array<float, 2> two_steps(Optimizer& optimizer) {
    Parameter weight{Tensor({1}, {1.0F})};
    const std::array<ParameterReference, 1> parameters{weight};
    std::array<float, 2> values{};
    for (float& value : values) {
        weight.gradient[0] = 2;
        optimizer.step(parameters);
        value = weight.value[0];
    }
    return values;
}

// The first steps worked out by hand, with learning rate 0.1.
TEST(Optimizers, FirstStepsByHand) {
    // Momentum 0.9: v = 2, w = 1 - 0.1 * 2 = 0.8; then v = 0.9 * 2 + 2 = 3.8, w = 0.8 - 0.38.
    Momentum momentum{0.1F};
    EXPECT_NEAR(two_steps(momentum)[0], 0.8F, 1e-6);
    Momentum again{0.1F};
    EXPECT_NEAR(two_steps(again)[1], 0.42F, 1e-6);

    // Nesterov: v = 2, w = 1 - 0.1 * (2 + 0.9 * 2) = 0.62.
    Momentum nesterov{0.1F, 0.9F, true};
    EXPECT_NEAR(two_steps(nesterov)[0], 0.62F, 1e-6);

    // AdaGrad: s = 4, w = 1 - 0.1 * 2 / 2 = 0.9; then s = 8, w = 0.9 - 0.1 * 2 / sqrt(8).
    AdaGrad adagrad{0.1F};
    const auto adagrad_values = two_steps(adagrad);
    EXPECT_NEAR(adagrad_values[0], 0.9F, 1e-6);
    EXPECT_NEAR(adagrad_values[1], 0.9F - 0.2F / std::sqrt(8.0F), 1e-6);

    // RMSProp 0.9: s = 0.1 * 4 = 0.4, w = 1 - 0.1 * 2 / sqrt(0.4).
    RmsProp rmsprop{0.1F};
    EXPECT_NEAR(two_steps(rmsprop)[0], 1.0F - 0.2F / std::sqrt(0.4F), 1e-6);

    // Adam: after the corrections m-hat = 2 and v-hat = 4, so the first step is exactly the
    // learning rate, whatever the size of the gradient; with a constant gradient so is every one.
    Adam adam{0.1F};
    const auto adam_values = two_steps(adam);
    EXPECT_NEAR(adam_values[0], 0.9F, 1e-6);
    EXPECT_NEAR(adam_values[1], 0.8F, 1e-6);

    // AdamW also shrinks w by learning_rate * weight_decay * w: 0.9 - 0.1 * 0.5 * 1 = 0.85.
    Adam adamw{0.1F, 0.9F, 0.999F, 1e-8F, 0.5F};
    EXPECT_NEAR(two_steps(adamw)[0], 0.85F, 1e-6);
    EXPECT_EQ(adamw.name(), "AdamW");
}

// Every optimizer by name brings f = (x^2 + 10 y^2) / 2 from (1, 1) close to its minimum (0, 0).
TEST(Optimizers, EveryOneMinimizesAQuadratic) {
    for (const std::string_view name : optimizer_names) {
        // RMSProp and Adam take steps of about the learning rate, so a small one lands close;
        // AdaGrad's steps shrink as it goes, so it needs a large one to get there at all.
        const Scalar learning_rate = name == "adagrad"                     ? 0.5F
                                     : name == "rmsprop" || name == "adam" ? 0.01F
                                                                           : 0.05F;
        const auto optimizer = make_optimizer(name, learning_rate);
        Parameter point{Tensor({2}, {1.0F, 1.0F})};
        const std::array<ParameterReference, 1> parameters{point};
        for (int step = 0; step < 2000; ++step) {
            point.gradient[0] = point.value[0];
            point.gradient[1] = 10 * point.value[1];
            optimizer->step(parameters);
        }
        EXPECT_LT(std::hypot(point.value[0], point.value[1]), 0.02) << name;
    }
}

// Gradient descent on f = (x^2 + 50 y^2) / 2 from (-9, 1.5) with learning rate 10^-1.5: each
// step multiplies x by 1 - 0.0316 = 0.9684 and y by 1 - 50 * 0.0316 = -0.581, so y dies out
// first and f is soon 81 / 2 * 0.9684^(2k). That drops below 1e-6 when
//     k >= ln(1e-6 / 40.5) / (2 ln 0.9684) = 272.6,
// so at step 273: the count in chapter 2.9's table.
TEST(Optimizers, GradientDescentStepsOnTheValleyAsPredicted) {
    StochasticGradientDescent gradient_descent{static_cast<Scalar>(std::pow(10.0, -1.5))};
    Parameter point{Tensor({2}, {-9.0F, 1.5F})};
    const std::array<ParameterReference, 1> parameters{point};
    const auto value = [&] {
        const double x = point.value[0];
        const double y = point.value[1];
        return (x * x + 50 * y * y) / 2;
    };
    int steps = 0;
    while (value() > 1e-6 && steps < 1000) {
        point.gradient[0] = point.value[0];
        point.gradient[1] = 50 * point.value[1];
        gradient_descent.step(parameters);
        ++steps;
    }
    EXPECT_EQ(steps, 273);
}

TEST(Optimizers, RejectWrongSettingsAndChangedParameters) {
    EXPECT_THROW((void)make_optimizer("newton", 0.1F), std::invalid_argument);
    EXPECT_THROW((void)make_optimizer("adam", 0), std::invalid_argument);
    EXPECT_THROW(Momentum(0.1F, 1.0F), std::invalid_argument);
    EXPECT_THROW(RmsProp(0.1F, -0.1F), std::invalid_argument);

    Adam adam{0.1F};
    Parameter one{Tensor({1}, {1.0F})};
    Parameter two{Tensor({2}, {1.0F, 1.0F})};
    adam.step(std::array<ParameterReference, 1>{one});
    EXPECT_THROW(adam.step(std::array<ParameterReference, 1>{two}), std::invalid_argument)
        << "another shape";
    EXPECT_THROW(adam.step(std::array<ParameterReference, 2>{one, two}), std::invalid_argument)
        << "another count";
}

// L-BFGS finds the minimum (1, 1) of Rosenbrock's banana-shaped valley
// f = (1 - x)^2 + 100 (y - x^2)^2 from the classic start (-1.2, 1).
TEST(Lbfgs, FindsTheBottomOfRosenbrocksValley) {
    const Objective rosenbrock = [](std::span<const double> x, std::span<double> gradient) {
        const double a = 1 - x[0];
        const double b = x[1] - x[0] * x[0];
        gradient[0] = -2 * a - 400 * x[0] * b;
        gradient[1] = 200 * b;
        return a * a + 100 * b * b;
    };
    Index iterations = 0;
    const std::vector<double> x =
        minimize_lbfgs(rosenbrock, {-1.2, 1.0}, {.iterations = 200},
                       [&](const LbfgsReport& report) { iterations = report.iteration; });
    EXPECT_NEAR(x[0], 1.0, 1e-6);
    EXPECT_NEAR(x[1], 1.0, 1e-6);
    EXPECT_LT(iterations, 100);
}

// On a quadratic in 50 dimensions with curvatures 1 to 1000 it needs far fewer steps than
// gradient descent, whose error shrinks by at most 1 - 1/1000 per step: about 18,000 steps to
// get from 1 to 1e-8.
TEST(Lbfgs, SolvesAnIllConditionedQuadratic) {
    constexpr Index n = 50;
    const Objective quadratic = [](std::span<const double> x, std::span<double> gradient) {
        double value = 0;
        for (Index i = 0; i < n; ++i) {
            const double curvature = std::pow(1000.0, static_cast<double>(i) / (n - 1));
            gradient[i] = curvature * (x[i] - 1);
            value += 0.5 * curvature * (x[i] - 1) * (x[i] - 1);
        }
        return value;
    };
    Index iterations = 0;
    const std::vector<double> x =
        minimize_lbfgs(quadratic, std::vector<double>(n, 0.0), {.iterations = 500},
                       [&](const LbfgsReport& report) { iterations = report.iteration; });
    for (const double component : x) {
        EXPECT_NEAR(component, 1.0, 1e-6);
    }
    EXPECT_LT(iterations, 500);
    EXPECT_THROW((void)minimize_lbfgs(quadratic, {}), std::invalid_argument);
}

} // namespace
} // namespace dl::optimizer
