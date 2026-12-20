#include "dl/loss-function/mse.hpp"

#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "dl/testing/gradient_check.hpp"

namespace dl::loss_function {
namespace {

TEST(Mse, ZeroForPerfectPrediction) {
    const std::vector<Scalar> v{1, 2, 3};
    EXPECT_FLOAT_EQ(mse(v, v), 0.0F);
}

TEST(Mse, KnownValue) {
    const std::vector<Scalar> predictions{1, 2, 3};
    const std::vector<Scalar> targets{2, 2, 5};
    EXPECT_FLOAT_EQ(mse(predictions, targets), (1.0F + 0.0F + 4.0F) / 3.0F);
}

TEST(Mse, RejectsBadSizes) {
    const std::vector<Scalar> a{1, 2};
    const std::vector<Scalar> b{1};
    const std::vector<Scalar> empty;
    EXPECT_THROW((void)mse(a, b), std::invalid_argument);
    EXPECT_THROW((void)mse(empty, empty), std::invalid_argument);
    EXPECT_THROW((void)mse_gradient(a, b), std::invalid_argument);
}

TEST(Mse, GradientMatchesNumericalEstimate) {
    std::vector<Scalar> predictions{0.5F, -1.0F, 2.0F};
    const std::vector<Scalar> targets{1.0F, 0.0F, 1.5F};
    const std::vector<Scalar> gradient = mse_gradient(predictions, targets);
    for (std::size_t i = 0; i < predictions.size(); ++i) {
        const Scalar numeric =
            testing::numerical_gradient([&] { return mse(predictions, targets); }, predictions[i]);
        EXPECT_NEAR(gradient[i], numeric, 1e-3) << "element " << i;
    }
}

} // namespace
} // namespace dl::loss_function
