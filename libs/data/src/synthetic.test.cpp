#include "dl/data/synthetic.hpp"

#include <stdexcept>

#include <gtest/gtest.h>

namespace dl::data {
namespace {

TEST(MakeLinear, NoiselessSamplesLieOnTheLine) {
    Rng rng{1};
    const LinearSpec spec{.slope = 3, .intercept = -2, .noise_stddev = 0, .x_min = -5, .x_max = 5};
    const Dataset1D ds = make_linear(50, spec, rng);

    ASSERT_EQ(ds.size(), 50U);
    ASSERT_EQ(ds.y.size(), 50U);
    for (Index i = 0; i < ds.size(); ++i) {
        EXPECT_GE(ds.x[i], -5.0F);
        EXPECT_LT(ds.x[i], 5.0F);
        EXPECT_FLOAT_EQ(ds.y[i], 3.0F * ds.x[i] - 2.0F);
    }
}

TEST(MakeLinear, SameSeedGivesSameData) {
    const LinearSpec spec{.noise_stddev = 0.5F};
    Rng a{7};
    Rng b{7};
    const Dataset1D da = make_linear(20, spec, a);
    const Dataset1D db = make_linear(20, spec, b);
    EXPECT_EQ(da.x, db.x);
    EXPECT_EQ(da.y, db.y);
}

TEST(MakeLinear, RejectsInvalidSpecs) {
    Rng rng;
    EXPECT_THROW((void)make_linear(0, {}, rng), std::invalid_argument);
    EXPECT_THROW((void)make_linear(10, {.x_min = 1, .x_max = 1}, rng), std::invalid_argument);
    EXPECT_THROW((void)make_linear(10, {.noise_stddev = -1}, rng), std::invalid_argument);
}

} // namespace
} // namespace dl::data
