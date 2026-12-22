#include "dl/data/california_housing.hpp"

#include <array>
#include <stdexcept>

#include <gtest/gtest.h>

#include "dl/data/csv.hpp"

namespace dl::data {
namespace {

// The first district of cal_housing.data (Berkeley hills).
constexpr const char* kFirstDistrict =
    "-122.230000,37.880000,41.000000,880.000000,129.000000,322.000000,126.000000,8.325200,"
    "452600.000000\n";

TEST(CaliforniaHousing, DerivesPerHouseholdFeaturesLikeScikitLearn) {
    const Dataset dataset = california_housing_from_columns(parse_numeric_csv(kFirstDistrict));
    ASSERT_EQ(dataset.inputs.shape(), (Tensor::Shape{1, 8}));
    ASSERT_EQ(dataset.targets.shape(), (Tensor::Shape{1, 1}));
    // scikit-learn: MedInc 8.3252, HouseAge 41, AveRooms 6.984127, AveBedrms 1.023810,
    // Population 322, AveOccup 2.555556, Latitude 37.88, Longitude -122.23; target 4.526.
    const std::array<float, 8> expected{8.3252F, 41.0F,     6.984127F, 1.023810F,
                                        322.0F,  2.555556F, 37.88F,    -122.23F};
    for (Index i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(dataset.inputs[i], expected[i], 1e-4) << california_housing_features[i].name;
    }
    EXPECT_NEAR(dataset.targets[0], 4.526F, 1e-5);
}

TEST(CaliforniaHousing, RejectsWrongColumnsAndEmptyDistricts) {
    EXPECT_THROW((void)california_housing_from_columns(Tensor({2, 8})), std::invalid_argument);
    EXPECT_THROW((void)california_housing_from_columns(
                     parse_numeric_csv("-122,37,41,880,129,322,0,8.3,452600\n")),
                 std::invalid_argument);
}

} // namespace
} // namespace dl::data
