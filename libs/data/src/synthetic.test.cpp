#include "dl/data/synthetic.hpp"

#include <stdexcept>

#include <gtest/gtest.h>

namespace dl::data {
namespace {

TEST(MakeLinear, NoiselessSamplesLieOnTheLine) {
    RandomNumberGenerator random_number_generator{1};
    const LinearSpecification specification{
        .slope = 3, .intercept = -2, .noise_standard_deviation = 0, .x_min = -5, .x_max = 5};
    const Dataset1D dataset = make_linear(50, specification, random_number_generator);

    ASSERT_EQ(dataset.size(), 50U);
    ASSERT_EQ(dataset.y.size(), 50U);
    for (Index i = 0; i < dataset.size(); ++i) {
        EXPECT_GE(dataset.x[i], -5.0F);
        EXPECT_LT(dataset.x[i], 5.0F);
        EXPECT_FLOAT_EQ(dataset.y[i], 3.0F * dataset.x[i] - 2.0F);
    }
}

TEST(MakeLinear, SameSeedGivesSameData) {
    const LinearSpecification specification{.noise_standard_deviation = 0.5F};
    RandomNumberGenerator a{7};
    RandomNumberGenerator b{7};
    const Dataset1D da = make_linear(20, specification, a);
    const Dataset1D db = make_linear(20, specification, b);
    EXPECT_EQ(da.x, db.x);
    EXPECT_EQ(da.y, db.y);
}

TEST(MakeLinear, RejectsInvalidSpecs) {
    RandomNumberGenerator random_number_generator;
    EXPECT_THROW((void)make_linear(0, {}, random_number_generator), std::invalid_argument);
    EXPECT_THROW((void)make_linear(10, {.x_min = 1, .x_max = 1}, random_number_generator),
                 std::invalid_argument);
    EXPECT_THROW((void)make_linear(10, {.noise_standard_deviation = -1}, random_number_generator),
                 std::invalid_argument);
}

} // namespace
} // namespace dl::data
