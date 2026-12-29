#include "dl/data/shapes.hpp"

#include <cmath>
#include <stdexcept>

#include <gtest/gtest.h>

namespace dl::data {
namespace {

TEST(Shapes, RingIsADiscInsideARing) {
    RandomNumberGenerator random_number_generator{1};
    const Dataset ring = make_shape(Shape::ring, 2001, 0, random_number_generator);
    ASSERT_EQ(ring.inputs.shape(), (Tensor::Shape{2001, 2}));
    double ones = 0;
    double inner_area = 0; // points of the disc within radius 1/sqrt(2): half its area
    for (Index row = 0; row < ring.size(); ++row) {
        const double radius = std::hypot(ring.inputs(row, 0), ring.inputs(row, 1));
        if (ring.targets(row, 0) == 1.0F) {
            ++ones;
            EXPECT_LE(radius, 1.0 + 1e-6);
            inner_area += radius <= 1 / std::sqrt(2.0) ? 1 : 0;
        } else {
            EXPECT_GE(radius, 1.5 - 1e-6);
            EXPECT_LE(radius, 2.5 + 1e-6);
        }
    }
    EXPECT_EQ(ones, 1000.0) << "half, rounded down, class 1 first";
    EXPECT_EQ(ring.targets(0, 0), 1.0F);
    EXPECT_NEAR(inner_area / ones, 0.5, 0.05) << "uniform in area, not in radius";
}

TEST(Shapes, MoonsAreTwoHalfCircles) {
    RandomNumberGenerator random_number_generator{2};
    const Dataset moons = make_shape(Shape::moons, 1000, 0, random_number_generator);
    for (Index row = 0; row < moons.size(); ++row) {
        const double x = moons.inputs(row, 0);
        const double y = moons.inputs(row, 1);
        if (moons.targets(row, 0) == 1.0F) {
            EXPECT_NEAR(std::hypot(x - 1, y - 0.5), 1.0, 1e-5) << "centered at (1, 0.5)";
            EXPECT_LE(y, 0.5 + 1e-6) << "the lower half";
        } else {
            EXPECT_NEAR(std::hypot(x, y), 1.0, 1e-5);
            EXPECT_GE(y, -1e-6) << "the upper half";
        }
    }
    EXPECT_EQ(parse_shape("moons"), Shape::moons);
    EXPECT_THROW((void)parse_shape("spiral"), std::invalid_argument);
    EXPECT_THROW((void)make_shape(Shape::ring, 1, 0, random_number_generator),
                 std::invalid_argument);
    EXPECT_THROW((void)make_shape(Shape::ring, 10, -1, random_number_generator),
                 std::invalid_argument);
}

TEST(Shapes, QuadraticFeatures) {
    const Tensor features = quadratic_features(Tensor({1, 2}, {2.0F, 3.0F}));
    EXPECT_EQ(features, Tensor({1, 5}, {2.0F, 3.0F, 4.0F, 6.0F, 9.0F}))
        << "x1, x2, x1^2, x1 x2, x2^2";
    EXPECT_EQ(quadratic_features(Tensor({2, 3})).shape(), (Tensor::Shape{2, 9}));
}

} // namespace
} // namespace dl::data
