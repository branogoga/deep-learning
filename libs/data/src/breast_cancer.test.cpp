#include "dl/data/breast_cancer.hpp"

#include <format>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

namespace dl::data {
namespace {

/// A wdbc.data line: ID, diagnosis, then features 1, 2, ..., 30 (so feature i holds i + 1).
std::string tumor_line(const char* diagnosis) {
    std::string line = std::format("842302,{}", diagnosis);
    for (int feature = 1; feature <= 30; ++feature) {
        line += std::format(",{}", feature);
    }
    return line + "\n";
}

TEST(BreastCancer, FeatureNamesFollowTheFileOrder) {
    EXPECT_EQ(breast_cancer_feature_name(0), "radius (mean)");
    EXPECT_EQ(breast_cancer_feature_name(13), "area (standard error)");
    EXPECT_EQ(breast_cancer_feature_name(27), "concave points (worst)");
    EXPECT_THROW((void)breast_cancer_feature_name(30), std::out_of_range);
}

TEST(BreastCancer, MalignantIsOne) {
    const Dataset dataset = breast_cancer_from_rows(parse_csv(tumor_line("M") + tumor_line("B")));
    ASSERT_EQ(dataset.inputs.shape(), (Tensor::Shape{2, 30}));
    EXPECT_EQ(dataset.targets, Tensor({2, 1}, {1, 0}));
    EXPECT_FLOAT_EQ(dataset.inputs(0, 0), 1.0F); // the ID is not a feature
    EXPECT_FLOAT_EQ(dataset.inputs(1, 29), 30.0F);
}

TEST(BreastCancer, RejectsBadRows) {
    EXPECT_THROW((void)breast_cancer_from_rows(parse_csv(tumor_line("X"))), std::invalid_argument);
    EXPECT_THROW((void)breast_cancer_from_rows(parse_csv("842302,M,1,2\n")), std::invalid_argument);
}

} // namespace
} // namespace dl::data
