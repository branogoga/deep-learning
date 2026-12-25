#include "dl/data/clusters.hpp"

#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>

#include <gtest/gtest.h>

namespace dl::data {
namespace {

TEST(Clusters, MeansSitOnEitherSideOfTheCenter) {
    const ClusterSpecification specification{.distance = 2, .spread = 1, .center = {1, -1}};
    const auto m0 = cluster_mean(specification, 0);
    const auto m1 = cluster_mean(specification, 1);
    EXPECT_FLOAT_EQ(m0[0], 0.2F); // 1 - 0.8
    EXPECT_FLOAT_EQ(m0[1], -1.6F);
    EXPECT_FLOAT_EQ(m1[0], 1.8F);
    EXPECT_FLOAT_EQ(m1[1], -0.4F);
}

TEST(Clusters, SamplesHaveTheRequestedClassesMeansAndSpread) {
    RandomNumberGenerator random_number_generator{3};
    const ClusterSpecification specification{
        .distance = 4, .spread = 0.5F, .positive_fraction = 0.25F};
    const Dataset dataset = make_gaussian_clusters(20000, specification, random_number_generator);
    ASSERT_EQ(dataset.inputs.shape(), (Tensor::Shape{20000, 2}));
    ASSERT_EQ(dataset.targets.shape(), (Tensor::Shape{20000, 1}));

    double positives = 0;
    double sum_x = 0;
    double sum_squares_x = 0;
    for (Index row = 0; row < dataset.size(); ++row) {
        if (dataset.targets(row, 0) == 1.0F) {
            ++positives;
            sum_x += dataset.inputs(row, 0);
            sum_squares_x += dataset.inputs(row, 0) * dataset.inputs(row, 0);
        }
    }
    EXPECT_EQ(positives, 5000);
    const double mean = sum_x / positives;
    EXPECT_NEAR(mean, 1.6, 0.02); // 4 / 2 * 0.8
    EXPECT_NEAR(std::sqrt(sum_squares_x / positives - mean * mean), 0.5, 0.02);
}

TEST(Clusters, BayesBoundaryFormula) {
    // Balanced and centered: w = (m1 - m0) / spread^2 = 2 * (0.8, 0.6), b = 0.
    const LogisticBoundary balanced = bayes_boundary({.distance = 2, .spread = 1});
    EXPECT_FLOAT_EQ(balanced.weight[0], 1.6F);
    EXPECT_FLOAT_EQ(balanced.weight[1], 1.2F);
    EXPECT_NEAR(balanced.bias, 0.0F, 1e-6);

    // 10% in class 1: the bias moves by ln(0.1 / 0.9) = -ln 9, the weights don't change.
    const LogisticBoundary unbalanced =
        bayes_boundary({.distance = 2, .spread = 1, .positive_fraction = 0.1F});
    EXPECT_FLOAT_EQ(unbalanced.weight[0], 1.6F);
    EXPECT_NEAR(unbalanced.bias, -std::log(9.0), 1e-5);

    // Moving the clouds to center c adds -(m1 - m0) . c / spread^2 = -w . c.
    const LogisticBoundary shifted =
        bayes_boundary({.distance = 2, .spread = 1, .center = {10, 10}});
    EXPECT_NEAR(shifted.bias, -(1.6 * 10 + 1.2 * 10), 1e-4);

    // A wider spread flattens the weights by spread^2.
    EXPECT_FLOAT_EQ(bayes_boundary({.distance = 2, .spread = 2}).weight[0], 0.4F);
}

// The worked example of the chapter: at x = (0.5, 0) the log-odds computed from the two Gaussian
// densities, ln p(x | 1) - ln p(x | 0) = (|x - m0|^2 - |x - m1|^2) / 2, equal w . x + b = 0.8.
TEST(Clusters, BayesLogOddsMatchTheDensities) {
    const ClusterSpecification specification{.distance = 2, .spread = 1};
    const auto m0 = cluster_mean(specification, 0);
    const auto m1 = cluster_mean(specification, 1);
    const std::array<double, 2> x{0.5, 0.0};
    const auto squared_distance = [&](const std::array<Scalar, 2>& mean) {
        return (x[0] - mean[0]) * (x[0] - mean[0]) + (x[1] - mean[1]) * (x[1] - mean[1]);
    };
    EXPECT_NEAR(squared_distance(m1), 0.45, 1e-6);
    EXPECT_NEAR(squared_distance(m0), 2.05, 1e-6);
    const double from_densities = (squared_distance(m0) - squared_distance(m1)) / 2;
    const LogisticBoundary boundary = bayes_boundary(specification);
    EXPECT_NEAR(from_densities, 0.8, 1e-6);
    EXPECT_NEAR(boundary.weight[0] * x[0] + boundary.weight[1] * x[1] + boundary.bias,
                from_densities, 1e-6);
}

TEST(Clusters, BayesAccuracy) {
    // Balanced: Phi(distance / (2 spread)); Phi(1) = 0.8413.
    EXPECT_NEAR(bayes_accuracy({.distance = 2, .spread = 1}), 0.841345, 1e-5);
    EXPECT_NEAR(bayes_accuracy({.distance = 0, .spread = 1}), 0.5, 1e-6);
    EXPECT_GT(bayes_accuracy({.distance = 8, .spread = 1}), 0.9999);
    // Unbalanced data is easier: always answering 0 would already be right 90% of the time.
    EXPECT_GT(bayes_accuracy({.distance = 2, .spread = 1, .positive_fraction = 0.1F}), 0.9);
}

TEST(Clusters, RejectsBadSpecifications) {
    RandomNumberGenerator random_number_generator{1};
    EXPECT_THROW((void)make_gaussian_clusters(10, {.spread = 0}, random_number_generator),
                 std::invalid_argument);
    EXPECT_THROW((void)make_gaussian_clusters(0, {}, random_number_generator),
                 std::invalid_argument);
    EXPECT_THROW((void)bayes_boundary({.positive_fraction = 1}), std::invalid_argument);
}

} // namespace
} // namespace dl::data
