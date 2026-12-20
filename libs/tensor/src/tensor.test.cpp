#include "dl/tensor/tensor.hpp"

#include <stdexcept>

#include <gtest/gtest.h>

namespace dl {
namespace {

TEST(Tensor, ConstructsWithShapeAndFill) {
    const Tensor tensor({2, 3}, 1.5F);
    EXPECT_EQ(tensor.rank(), 2U);
    EXPECT_EQ(tensor.size(), 6U);
    EXPECT_EQ(tensor.dim(0), 2U);
    EXPECT_EQ(tensor.dim(1), 3U);
    for (const Scalar v : tensor.data()) {
        EXPECT_FLOAT_EQ(v, 1.5F);
    }
}

TEST(Tensor, RankZeroIsAScalar) {
    const Tensor tensor(Tensor::Shape{}, 7.0F);
    EXPECT_EQ(tensor.rank(), 0U);
    EXPECT_EQ(tensor.size(), 1U);
    EXPECT_FLOAT_EQ(tensor[0], 7.0F);
}

TEST(Tensor, RejectsDataOfWrongSize) {
    EXPECT_THROW(Tensor({2, 2}, std::vector<Scalar>{1, 2, 3}), std::invalid_argument);
}

TEST(Tensor, IndexingIsRowMajor) {
    const Tensor tensor({2, 3}, {0, 1, 2, 3, 4, 5});
    EXPECT_FLOAT_EQ(tensor(0, 0), 0.0F);
    EXPECT_FLOAT_EQ(tensor(0, 2), 2.0F);
    EXPECT_FLOAT_EQ(tensor(1, 0), 3.0F);
    EXPECT_FLOAT_EQ(tensor(1, 2), 5.0F);
}

TEST(Tensor, AtChecksBounds) {
    Tensor tensor({2, 3});
    tensor.at({1, 2}) = 9.0F;
    EXPECT_FLOAT_EQ(tensor(1, 2), 9.0F);
    EXPECT_THROW((void)tensor.at({2, 0}), std::out_of_range);
    EXPECT_THROW((void)tensor.at({0}), std::invalid_argument);
    EXPECT_THROW((void)tensor.dim(2), std::out_of_range);
}

TEST(Tensor, ReshapeKeepsData) {
    const Tensor tensor({2, 3}, {0, 1, 2, 3, 4, 5});
    const Tensor reshaped = tensor.reshape({3, 2});
    EXPECT_EQ(reshaped.shape(), (Tensor::Shape{3, 2}));
    EXPECT_FLOAT_EQ(reshaped(2, 1), 5.0F);
    EXPECT_THROW((void)tensor.reshape({4, 2}), std::invalid_argument);
}

TEST(Tensor, ElementwiseArithmetic) {
    const Tensor a({2}, {1, 2});
    const Tensor b({2}, {3, 5});
    EXPECT_EQ(a + b, Tensor({2}, {4, 7}));
    EXPECT_EQ(b - a, Tensor({2}, {2, 3}));
    EXPECT_EQ(a * b, Tensor({2}, {3, 10}));
    EXPECT_EQ(a * 2.0F, Tensor({2}, {2, 4}));
    EXPECT_EQ(2.0F * a, Tensor({2}, {2, 4}));
}

TEST(Tensor, ElementwiseRejectsShapeMismatch) {
    const Tensor a({2});
    const Tensor b({3});
    EXPECT_THROW((void)(a + b), std::invalid_argument);
}

TEST(Tensor, MatmulComputesProduct) {
    // [1 2 3]   [ 7  8]   [ 58  64]
    // [4 5 6] x [ 9 10] = [139 154]
    //           [11 12]
    const Tensor a({2, 3}, {1, 2, 3, 4, 5, 6});
    const Tensor b({3, 2}, {7, 8, 9, 10, 11, 12});
    EXPECT_EQ(matmul(a, b), Tensor({2, 2}, {58, 64, 139, 154}));
}

TEST(Tensor, MatmulRejectsBadShapes) {
    EXPECT_THROW((void)matmul(Tensor({2, 3}), Tensor({2, 3})), std::invalid_argument);
    EXPECT_THROW((void)matmul(Tensor({3}), Tensor({3, 1})), std::invalid_argument);
}

TEST(Tensor, Transpose) {
    const Tensor a({2, 3}, {1, 2, 3, 4, 5, 6});
    EXPECT_EQ(transpose(a), Tensor({3, 2}, {1, 4, 2, 5, 3, 6}));
}

TEST(Tensor, ToString) {
    EXPECT_EQ(to_string(Tensor({2}, {1, 2.5F})), "Tensor(shape=[2], data=[1, 2.5])");
}

} // namespace
} // namespace dl
