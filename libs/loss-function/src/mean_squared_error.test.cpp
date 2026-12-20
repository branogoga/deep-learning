#include "dl/loss-function/mean_squared_error.hpp"

#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "dl/testing/gradient_check.hpp"

namespace dl::loss_function {
namespace {

TEST(MeanSquaredError, ZeroForPerfectPrediction) {
    const std::vector<Scalar> v{1, 2, 3};
    EXPECT_FLOAT_EQ(mean_squared_error(v, v), 0.0F);
}

TEST(MeanSquaredError, KnownValue) {
    const std::vector<Scalar> predictions{1, 2, 3};
    const std::vector<Scalar> targets{2, 2, 5};
    EXPECT_FLOAT_EQ(mean_squared_error(predictions, targets), (1.0F + 0.0F + 4.0F) / 3.0F);
}

TEST(MeanSquaredError, RejectsBadSizes) {
    const std::vector<Scalar> a{1, 2};
    const std::vector<Scalar> b{1};
    const std::vector<Scalar> empty;
    EXPECT_THROW((void)mean_squared_error(a, b), std::invalid_argument);
    EXPECT_THROW((void)mean_squared_error(empty, empty), std::invalid_argument);
    EXPECT_THROW((void)mean_squared_error_gradient(a, b), std::invalid_argument);
}

TEST(MeanSquaredError, GradientMatchesNumericalEstimate) {
    std::vector<Scalar> predictions{0.5F, -1.0F, 2.0F};
    const std::vector<Scalar> targets{1.0F, 0.0F, 1.5F};
    const std::vector<Scalar> gradient = mean_squared_error_gradient(predictions, targets);
    for (std::size_t i = 0; i < predictions.size(); ++i) {
        const Scalar numeric = testing::numerical_gradient(
            [&] { return mean_squared_error(predictions, targets); }, predictions[i]);
        EXPECT_NEAR(gradient[i], numeric, 1e-3) << "element " << i;
    }
}

} // namespace
} // namespace dl::loss_function
