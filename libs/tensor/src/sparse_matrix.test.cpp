#include "dl/tensor/sparse_matrix.hpp"

#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "dl/core/random_number_generator.hpp"
#include "dl/tensor/input_batch.hpp"
#include "dl/tensor/matmul_backend.hpp"

namespace dl {
namespace {

// The example from the header:
//     [ 0  2  0  0 ]
//     [ 0  0  0  0 ]
//     [ 1  0  0  3 ]
const Tensor kDense({3, 4}, {0, 2, 0, 0, 0, 0, 0, 0, 1, 0, 0, 3});

/// A rows x columns matrix where about `density` of the values are not 0.
Tensor random_sparse_dense(Index rows, Index columns, Scalar density,
                           RandomNumberGenerator& random_number_generator) {
    Tensor matrix({rows, columns});
    for (Scalar& value : matrix.data()) {
        if (random_number_generator.uniform(0, 1) < density) {
            value = random_number_generator.uniform(-2, 2);
        }
    }
    return matrix;
}

Tensor random_dense(Index rows, Index columns, RandomNumberGenerator& random_number_generator) {
    return random_sparse_dense(rows, columns, 1.0F, random_number_generator);
}

TEST(SparseMatrix, StoresOnlyTheNonZeros) {
    const SparseMatrix matrix = SparseMatrix::from_dense(kDense);
    EXPECT_EQ(matrix.shape(), (Tensor::Shape{3, 4}));
    EXPECT_EQ(matrix.rank(), 2U);
    EXPECT_EQ(matrix.non_zeros(), 3U);
    EXPECT_DOUBLE_EQ(matrix.density(), 0.25);
    EXPECT_FLOAT_EQ(matrix(0, 1), 2);
    EXPECT_FLOAT_EQ(matrix(2, 0), 1);
    EXPECT_FLOAT_EQ(matrix(2, 3), 3);
    EXPECT_FLOAT_EQ(matrix(0, 0), 0);
    EXPECT_FLOAT_EQ(matrix(1, 2), 0);
    // Row 1 is empty, row 2 holds columns 0 and 3.
    EXPECT_TRUE(matrix.row_columns(1).empty());
    EXPECT_EQ(std::vector<Index>(matrix.row_columns(2).begin(), matrix.row_columns(2).end()),
              (std::vector<Index>{0, 3}));
    EXPECT_EQ(matrix.to_dense(), kDense);
    EXPECT_EQ(to_string(matrix), "sparse [3, 4], 3 non-zeros: (0, 1) 2, (2, 0) 1, (2, 3) 3");
}

TEST(SparseMatrix, EntriesInAnyOrderAreSortedAndAddedUp) {
    const SparseMatrix matrix = SparseMatrix::from_entries(3, 4,
                                                           {{.row = 2, .column = 3, .value = 1},
                                                            {.row = 0, .column = 1, .value = 2},
                                                            {.row = 2, .column = 0, .value = 1},
                                                            {.row = 2, .column = 3, .value = 2},
                                                            {.row = 1, .column = 1, .value = 5},
                                                            {.row = 1, .column = 1, .value = -5}});
    // (2, 3) adds up to 3; (1, 1) adds up to 0 and isn't stored.
    EXPECT_EQ(matrix, SparseMatrix::from_dense(kDense));
    EXPECT_THROW((void)SparseMatrix::from_entries(3, 4, {{.row = 3, .column = 0, .value = 1}}),
                 std::out_of_range);
    EXPECT_THROW((void)SparseMatrix::from_entries(3, 4, {{.row = 0, .column = 4, .value = 1}}),
                 std::out_of_range);
}

TEST(SparseMatrix, FromCompressedRowsTakesTheArraysAsTheyAre) {
    // The header's example: values 2 1 3, columns 1 0 3, row offsets 0 1 1 3.
    const SparseMatrix matrix =
        SparseMatrix::from_compressed_rows(3, 4, {0, 1, 1, 3}, {1, 0, 3}, {2, 1, 3});
    EXPECT_EQ(matrix, SparseMatrix::from_dense(kDense));
    // Wrong number of offsets, offsets not ending at the value count, columns not rising,
    // a column out of range.
    EXPECT_THROW((void)SparseMatrix::from_compressed_rows(3, 4, {0, 1, 3}, {1, 0, 3}, {2, 1, 3}),
                 std::invalid_argument);
    EXPECT_THROW((void)SparseMatrix::from_compressed_rows(3, 4, {0, 1, 1, 2}, {1, 0, 3}, {2, 1, 3}),
                 std::invalid_argument);
    EXPECT_THROW((void)SparseMatrix::from_compressed_rows(3, 4, {0, 1, 1, 3}, {1, 3, 0}, {2, 1, 3}),
                 std::invalid_argument);
    EXPECT_THROW((void)SparseMatrix::from_compressed_rows(3, 4, {0, 1, 1, 3}, {1, 0, 4}, {2, 1, 3}),
                 std::invalid_argument);
}

TEST(SparseMatrix, EmptyShapesWork) {
    const SparseMatrix zeros(2, 5);
    EXPECT_EQ(zeros.non_zeros(), 0U);
    EXPECT_EQ(zeros.to_dense(), Tensor({2, 5}));
    const SparseMatrix no_rows(0, 3);
    EXPECT_EQ(matmul(no_rows, Tensor({3, 2})).shape(), (Tensor::Shape{0, 2}));
    EXPECT_DOUBLE_EQ(SparseMatrix{}.density(), 0.0);
    EXPECT_THROW((void)SparseMatrix::from_dense(Tensor({2, 2, 2})), std::invalid_argument);
}

TEST(SparseMatrix, ProductsEqualTheDenseOnesBitForBit) {
    RandomNumberGenerator random_number_generator{7};
    const Tensor sparse_as_dense = random_sparse_dense(20, 30, 0.1F, random_number_generator);
    const SparseMatrix sparse = SparseMatrix::from_dense(sparse_as_dense);
    const Tensor right = random_dense(30, 4, random_number_generator);
    const Tensor left = random_dense(5, 20, random_number_generator);
    // EXPECT_EQ, not EXPECT_NEAR: the same products are added in the same order as in the
    // reference loop (and the blocked one). The libraries add them in other orders.
    for (const MatmulBackend backend : {MatmulBackend::reference, MatmulBackend::blocked}) {
        EXPECT_EQ(matmul(sparse, right), matmul(sparse_as_dense, right, backend));
        EXPECT_EQ(matmul(left, sparse), matmul(left, sparse_as_dense, backend));
    }
}

/// Runs `product` on 1 thread, then on 2, 6 and 7, and requires the same floats every time;
/// returns the one-thread result.
template <typename Product>
auto same_on_every_number_of_threads(const Product& product) {
    set_matmul_threads(1);
    const auto one_thread = product();
    for (const int threads : {2, 6, 7}) {
        set_matmul_threads(threads);
        EXPECT_EQ(product(), one_thread) << threads << " threads";
    }
    set_matmul_threads(0);
    return one_thread;
}

TEST(SparseMatrix, ProductsGiveTheSameFloatsOnAnyNumberOfThreads) {
    RandomNumberGenerator random_number_generator{11};
    // Large enough to be shared between threads (over 128^3 multiply-adds).
    const Tensor a_dense = random_sparse_dense(3000, 3000, 0.3F, random_number_generator);
    const SparseMatrix a = SparseMatrix::from_dense(a_dense);
    const Tensor right = random_dense(3000, 8, random_number_generator);
    const Tensor vector = random_dense(3000, 1, random_number_generator);
    // Sparse times dense, by rows: also the reference loop's floats.
    EXPECT_EQ(same_on_every_number_of_threads([&] { return matmul(a, right); }),
              matmul(a_dense, right, MatmulBackend::reference));
    EXPECT_EQ(same_on_every_number_of_threads([&] { return matmul(a, vector); }),
              matmul(a_dense, vector, MatmulBackend::reference));

    // Dense times sparse, by rows: with fewer rows than threads, with one row (on one thread)
    // and with many.
    const Tensor b_dense = random_sparse_dense(4000, 3000, 0.1F, random_number_generator);
    const SparseMatrix b = SparseMatrix::from_dense(b_dense);
    for (const Index rows : {Index{1}, Index{3}}) {
        const Tensor left = random_dense(rows, 4000, random_number_generator);
        EXPECT_EQ(same_on_every_number_of_threads([&] { return matmul(left, b); }),
                  matmul(left, b_dense, MatmulBackend::reference));
    }
    const Tensor tall = random_dense(64, 4000, random_number_generator);
    EXPECT_EQ(same_on_every_number_of_threads([&] { return matmul(tall, b); }),
              matmul(tall, b_dense, MatmulBackend::reference));

    // Sparse times sparse: ranges of rows built apart, then joined.
    const Tensor c_dense = random_sparse_dense(1500, 1500, 0.03F, random_number_generator);
    const Tensor d_dense = random_sparse_dense(1500, 1500, 0.03F, random_number_generator);
    const SparseMatrix product = same_on_every_number_of_threads([&] {
        return matmul(SparseMatrix::from_dense(c_dense), SparseMatrix::from_dense(d_dense));
    });
    EXPECT_EQ(product.to_dense(), matmul(c_dense, d_dense, MatmulBackend::reference));
}

TEST(SparseMatrix, ProductsRejectMismatchedShapes) {
    const SparseMatrix sparse = SparseMatrix::from_dense(kDense); // [3, 4]
    EXPECT_THROW((void)matmul(sparse, Tensor({3, 2})), std::invalid_argument);
    EXPECT_THROW((void)matmul(Tensor({2, 4}), sparse), std::invalid_argument);
    EXPECT_THROW((void)matmul(sparse, Tensor({4})), std::invalid_argument);
}

TEST(SparseMatrix, TransposeAndSelectRowsMatchTheDenseOnes) {
    RandomNumberGenerator random_number_generator{11};
    const Tensor dense = random_sparse_dense(8, 6, 0.3F, random_number_generator);
    const SparseMatrix sparse = SparseMatrix::from_dense(dense);
    EXPECT_EQ(transpose(sparse).to_dense(), transpose(dense));

    const std::vector<Index> rows{5, 0, 5, 7};
    EXPECT_EQ(select_rows(sparse, rows).to_dense(), select_rows(dense, rows));
    const std::vector<Index> past_the_end{8};
    EXPECT_THROW((void)select_rows(sparse, past_the_end), std::out_of_range);
    EXPECT_THROW((void)select_rows(dense, past_the_end), std::out_of_range);
}

TEST(SparseMatrix, HandlesSizesADenseTensorCouldNot) {
    // 20,000 x 100,000 is 2 billion positions (8 GB as floats). With 50 values per row the
    // sparse matrix holds a million, and a product with a weight column is quick.
    constexpr Index rows = 20'000;
    constexpr Index columns = 100'000;
    std::vector<SparseEntry> entries;
    for (Index row = 0; row < rows; ++row) {
        for (Index k = 0; k < 50; ++k) {
            entries.push_back(
                {.row = row, .column = (row * 7919 + k * 1999) % columns, .value = 1});
        }
    }
    const SparseMatrix matrix = SparseMatrix::from_entries(rows, columns, std::move(entries));
    EXPECT_EQ(matrix.non_zeros(), rows * 50);
    const Tensor sums = matmul(matrix, Tensor({columns, 1}, 1.0F));
    EXPECT_FLOAT_EQ(sums(0, 0), 50);
    EXPECT_FLOAT_EQ(sums(rows - 1, 0), 50);
}

TEST(InputBatch, AcceptsDenseAndSparseMatricesOnly) {
    // Checked when compiling; the test exists so the rule is written down next to the others.
    static_assert(InputBatch<Tensor>);
    static_assert(InputBatch<SparseMatrix>);
    static_assert(!InputBatch<Tensor::Shape>); // no matmul with a Tensor
    static_assert(!InputBatch<Scalar>);
    SUCCEED();
}

TEST(SparseMatrix, SparseTimesSparse) {
    // The matrix of the header's comment times a 4 x 2 one. Row 0 is 2 x row 1 of B, row 1 is
    // empty, row 2 is 1 x row 0 of B + 3 x row 3 of B.
    const SparseMatrix a =
        SparseMatrix::from_dense(Tensor({3, 4}, {0, 2, 0, 0, 0, 0, 0, 0, 1, 0, 0, 3}));
    const SparseMatrix b = SparseMatrix::from_dense(Tensor({4, 2}, {1, 0, 0, 4, 5, 0, 0, -1}));
    const SparseMatrix product = matmul(a, b);
    EXPECT_EQ(product.to_dense(), Tensor({3, 2}, {0, 8, 0, 0, 1, -3}));
    EXPECT_EQ(product.non_zeros(), 3U) << "the 0 at (0, 0) is never touched";
    EXPECT_EQ(product.row_columns(2)[0], 0U) << "columns stored in order";

    // 1 x 1 + 1 x (-1) adds up to exactly 0: touched, but not stored.
    const SparseMatrix cancelling = matmul(SparseMatrix::from_dense(Tensor({1, 2}, {1, 1})),
                                           SparseMatrix::from_dense(Tensor({2, 1}, {1, -1})));
    EXPECT_EQ(cancelling.non_zeros(), 0U);

    EXPECT_THROW((void)matmul(a, a), std::invalid_argument);
}

TEST(SparseMatrix, SparseTimesSparseEqualsDenseBitForBit) {
    RandomNumberGenerator random_number_generator{7};
    Tensor a({40, 30});
    Tensor b({30, 50});
    for (Tensor* matrix : {&a, &b}) {
        for (Scalar& value : matrix->data()) {
            value = random_number_generator.uniform(0, 1) < 0.15F
                        ? random_number_generator.uniform(-2, 2)
                        : Scalar{0};
        }
    }
    const SparseMatrix product = matmul(SparseMatrix::from_dense(a), SparseMatrix::from_dense(b));
    const Tensor dense_product = matmul(a, b, MatmulBackend::reference);
    EXPECT_EQ(product.to_dense(), dense_product);
    EXPECT_EQ(product, SparseMatrix::from_dense(dense_product));
}

} // namespace
} // namespace dl
