#include "dl/data/synthetic.hpp"

#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>

#include <gtest/gtest.h>

namespace dl::data {
namespace {

TEST(MakeLinear, NoiselessPlanePointsLieOnThePlane) {
    RandomNumberGenerator random_number_generator{3};
    const LinearSpecification specification{.weight = Tensor({1, 2}, {3.0F, -2.0F}),
                                            .bias = Tensor({1}, {1.0F}),
                                            .input_min = -4,
                                            .input_max = 4};
    const Dataset dataset = make_linear(40, specification, random_number_generator);

    ASSERT_EQ(dataset.inputs.shape(), (Tensor::Shape{40, 2}));
    ASSERT_EQ(dataset.targets.shape(), (Tensor::Shape{40, 1}));
    EXPECT_EQ(dataset.size(), 40U);
    EXPECT_EQ(dataset.features(), 2U);
    EXPECT_EQ(dataset.outputs(), 1U);
    for (Index i = 0; i < dataset.size(); ++i) {
        const Scalar x = dataset.inputs(i, 0);
        const Scalar y = dataset.inputs(i, 1);
        EXPECT_GE(x, -4.0F);
        EXPECT_LT(y, 4.0F);
        EXPECT_NEAR(dataset.targets(i, 0), 3.0F * x - 2.0F * y + 1.0F, 1e-5);
    }
}

TEST(MakeLinear, SeveralOutputsUseOneWeightRowEach) {
    RandomNumberGenerator random_number_generator{4};
    const LinearSpecification specification{
        .weight = Tensor({2, 3}, {1.0F, 0.0F, 0.0F, 0.0F, 2.0F, -1.0F}),
        .bias = Tensor({2}, {0.0F, 5.0F})};
    const Dataset dataset = make_linear(10, specification, random_number_generator);

    ASSERT_EQ(dataset.targets.shape(), (Tensor::Shape{10, 2}));
    for (Index i = 0; i < dataset.size(); ++i) {
        EXPECT_FLOAT_EQ(dataset.targets(i, 0), dataset.inputs(i, 0));
        EXPECT_NEAR(dataset.targets(i, 1),
                    2.0F * dataset.inputs(i, 1) - dataset.inputs(i, 2) + 5.0F, 1e-5);
    }
}

TEST(MakeLinear, NoiseHasRequestedSpread) {
    RandomNumberGenerator random_number_generator{5};
    const LinearSpecification specification{.weight = Tensor({1, 2}, {0.0F, 0.0F}),
                                            .bias = Tensor({1}, {0.0F}),
                                            .noise_standard_deviation = 0.5F};
    const Dataset dataset = make_linear(4000, specification, random_number_generator);
    double sum_of_squares = 0.0;
    for (const Scalar target : dataset.targets.data()) {
        sum_of_squares += static_cast<double>(target) * static_cast<double>(target);
    }
    EXPECT_NEAR(std::sqrt(sum_of_squares / 4000.0), 0.5, 0.02);
}

TEST(MakeLinear, SameSeedGivesSameData) {
    const LinearSpecification specification{.weight = Tensor({1, 2}, {1.0F, -1.0F}),
                                            .bias = Tensor({1}, {0.5F}),
                                            .noise_standard_deviation = 0.5F};
    RandomNumberGenerator first{7};
    RandomNumberGenerator second{7};
    const Dataset a = make_linear(20, specification, first);
    const Dataset b = make_linear(20, specification, second);
    EXPECT_EQ(a.inputs, b.inputs);
    EXPECT_EQ(a.targets, b.targets);
}

TEST(MakeLinear, RejectsInvalidSpecification) {
    RandomNumberGenerator random_number_generator;
    const Tensor weight({1, 2}, 1.0F);
    const Tensor bias({1});
    EXPECT_THROW((void)make_linear(0, {.weight = weight, .bias = bias}, random_number_generator),
                 std::invalid_argument);
    EXPECT_THROW(
        (void)make_linear(5, {.weight = Tensor({2}), .bias = bias}, random_number_generator),
        std::invalid_argument);
    EXPECT_THROW(
        (void)make_linear(5, {.weight = weight, .bias = Tensor({2})}, random_number_generator),
        std::invalid_argument);
    EXPECT_THROW((void)make_linear(5,
                                   {.weight = weight, .bias = bias, .input_min = 1, .input_max = 1},
                                   random_number_generator),
                 std::invalid_argument);
    EXPECT_THROW((void)make_linear(5,
                                   {.weight = weight, .bias = bias, .noise_standard_deviation = -1},
                                   random_number_generator),
                 std::invalid_argument);
}

TEST(MakeSine, EvenlySpacedNoiselessPointsLieOnTheSine) {
    RandomNumberGenerator random_number_generator;
    const Dataset dataset = make_sine(5, {.noise_standard_deviation = 0, .evenly_spaced = true},
                                      random_number_generator);

    ASSERT_EQ(dataset.inputs.shape(), (Tensor::Shape{5, 1}));
    ASSERT_EQ(dataset.targets.shape(), (Tensor::Shape{5, 1}));
    const std::array<float, 5> expected_x{0.0F, 0.25F, 0.5F, 0.75F, 1.0F};
    const std::array<float, 5> expected_t{0.0F, 1.0F, 0.0F, -1.0F, 0.0F};
    for (Index i = 0; i < 5; ++i) {
        EXPECT_FLOAT_EQ(dataset.inputs[i], expected_x[i]);
        EXPECT_NEAR(dataset.targets[i], expected_t[i], 1e-6);
    }
}

TEST(MakeSine, RandomInputsStayInRangeAndNoiseHasRequestedSpread) {
    RandomNumberGenerator random_number_generator{9};
    const Dataset dataset =
        make_sine(4000, {.noise_standard_deviation = 0.3F}, random_number_generator);
    double sum_of_squares = 0;
    for (Index i = 0; i < dataset.size(); ++i) {
        EXPECT_GE(dataset.inputs[i], 0.0F);
        EXPECT_LT(dataset.inputs[i], 1.0F);
        const double residual =
            dataset.targets[i] - std::sin(2 * std::numbers::pi * dataset.inputs[i]);
        sum_of_squares += residual * residual;
    }
    EXPECT_NEAR(std::sqrt(sum_of_squares / 4000.0), 0.3, 0.015);
}

TEST(MakeSine, RejectsInvalidSpecification) {
    RandomNumberGenerator random_number_generator;
    EXPECT_THROW((void)make_sine(0, {}, random_number_generator), std::invalid_argument);
    EXPECT_THROW((void)make_sine(5, {.input_min = 1, .input_max = 0}, random_number_generator),
                 std::invalid_argument);
    EXPECT_THROW((void)make_sine(5, {.noise_standard_deviation = -1}, random_number_generator),
                 std::invalid_argument);
}

} // namespace
} // namespace dl::data
