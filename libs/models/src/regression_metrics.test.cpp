#include "dl/models/regression_metrics.hpp"

#include <cmath>
#include <stdexcept>

#include <gtest/gtest.h>

namespace dl::models {
namespace {

TEST(RegressionMetrics, WorkedExample) {
    // Targets 1, 2, 3, 6 (mean 3); errors +1, -1, 0, +2.
    const Tensor targets({4, 1}, {1, 2, 3, 6});
    const Tensor predictions({4, 1}, {2, 1, 3, 8});
    const RegressionMetrics metrics = regression_metrics(predictions, targets);
    EXPECT_FLOAT_EQ(metrics.root_mean_squared_error, std::sqrt(6.0F / 4)); // (1 + 1 + 0 + 4) / 4
    EXPECT_FLOAT_EQ(metrics.mean_absolute_error, 1.0F);                    // (1 + 1 + 0 + 2) / 4
    // Squared deviations from the mean: 4 + 1 + 0 + 9 = 14, squared errors 6.
    EXPECT_FLOAT_EQ(metrics.r_squared, 1 - 6.0F / 14);
}

TEST(RegressionMetrics, PerfectIsOneAndTheMeanIsZero) {
    const Tensor targets({3, 1}, {1, 2, 6});
    EXPECT_FLOAT_EQ(regression_metrics(targets, targets).r_squared, 1.0F);
    EXPECT_FLOAT_EQ(regression_metrics(targets, targets).root_mean_squared_error, 0.0F);
    EXPECT_NEAR(regression_metrics(Tensor({3, 1}, 3.0F), targets).r_squared, 0.0F, 1e-6);
    EXPECT_LT(regression_metrics(Tensor({3, 1}, 10.0F), targets).r_squared, 0.0F)
        << "worse than the mean";
}

TEST(RegressionMetrics, AveragesRSquaredOverOutputs) {
    // Output 0 perfect (1), output 1 predicts its mean (0).
    const Tensor targets({2, 2}, {1, 4, 3, 8});
    const Tensor predictions({2, 2}, {1, 6, 3, 6});
    EXPECT_FLOAT_EQ(regression_metrics(predictions, targets).r_squared, 0.5F);
}

TEST(RegressionMetrics, RejectsMismatchedShapes) {
    EXPECT_THROW((void)regression_metrics(Tensor({2, 1}), Tensor({3, 1})), std::invalid_argument);
    EXPECT_THROW((void)regression_metrics(Tensor({0, 1}), Tensor({0, 1})), std::invalid_argument);
}

} // namespace
} // namespace dl::models
