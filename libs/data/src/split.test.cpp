#include "dl/data/split.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

namespace dl::data {
namespace {

/// Sample i has input i and target 10 * i, so every row can be traced back.
Dataset numbered(Index samples) {
    Dataset dataset{.inputs = Tensor({samples, 1}), .targets = Tensor({samples, 1})};
    for (Index i = 0; i < samples; ++i) {
        dataset.inputs[i] = static_cast<Scalar>(i);
        dataset.targets[i] = static_cast<Scalar>(10 * i);
    }
    return dataset;
}

std::vector<Scalar> inputs_of(const Dataset& dataset) {
    return {dataset.inputs.data().begin(), dataset.inputs.data().end()};
}

TEST(SplitDataset, PartsHaveTheRightSizesAndTogetherHoldEverySampleOnce) {
    RandomNumberGenerator random_number_generator{1};
    const DatasetSplit split = split_dataset(numbered(100), 0.2F, random_number_generator);
    ASSERT_EQ(split.test.size(), 20U);
    ASSERT_EQ(split.training.size(), 80U);

    std::vector<Scalar> all = inputs_of(split.training);
    const std::vector<Scalar> test = inputs_of(split.test);
    all.insert(all.end(), test.begin(), test.end());
    std::ranges::sort(all);
    for (Index i = 0; i < all.size(); ++i) {
        EXPECT_EQ(all[i], static_cast<Scalar>(i));
    }
    for (Index i = 0; i < split.test.size(); ++i) {
        EXPECT_EQ(split.test.targets[i], 10 * split.test.inputs[i]) << "rows stay together";
    }
}

TEST(SplitDataset, RecordsWhereEveryRowCameFrom) {
    RandomNumberGenerator random_number_generator{2};
    const DatasetSplit split = split_dataset(numbered(30), 0.3F, random_number_generator);
    ASSERT_EQ(split.training_indices.size(), split.training.size());
    ASSERT_EQ(split.test_indices.size(), split.test.size());
    for (Index i = 0; i < split.test.size(); ++i) {
        EXPECT_EQ(split.test.inputs[i], static_cast<Scalar>(split.test_indices[i]));
    }
    for (Index i = 0; i < split.training.size(); ++i) {
        EXPECT_EQ(split.training.inputs[i], static_cast<Scalar>(split.training_indices[i]));
    }
}

TEST(SplitDataset, ShufflesDeterministically) {
    RandomNumberGenerator first{7};
    RandomNumberGenerator second{7};
    const std::vector<Scalar> test = inputs_of(split_dataset(numbered(50), 0.5F, first).test);
    EXPECT_EQ(test, inputs_of(split_dataset(numbered(50), 0.5F, second).test));
    EXPECT_FALSE(std::ranges::is_sorted(test)) << "a sorted file must not stay sorted";
}

TEST(SplitDataset, RejectsFractionsThatLeaveAPartEmpty) {
    RandomNumberGenerator random_number_generator{1};
    EXPECT_THROW((void)split_dataset(numbered(10), 0.0F, random_number_generator),
                 std::invalid_argument);
    EXPECT_THROW((void)split_dataset(numbered(10), 1.0F, random_number_generator),
                 std::invalid_argument);
    EXPECT_THROW((void)split_dataset(numbered(10), 0.01F, random_number_generator),
                 std::invalid_argument);
}

TEST(SelectSamples, PicksRowsInOrder) {
    const std::vector<Index> indices{3, 0};
    const Dataset selected = select_samples(numbered(5), indices);
    EXPECT_EQ(inputs_of(selected), (std::vector<Scalar>{3, 0}));
    const std::vector<Index> past_the_end{5};
    EXPECT_THROW((void)select_samples(numbered(5), past_the_end), std::out_of_range);
}

TEST(SplitDataset, SparseInputsSplitExactlyLikeDenseOnes) {
    const Dataset dense = numbered(40); // sample 0's input is 0, so it stores nothing
    const SparseDataset sparse{.inputs = SparseMatrix::from_dense(dense.inputs),
                               .targets = dense.targets};
    RandomNumberGenerator first{9};
    RandomNumberGenerator second{9};
    const DatasetSplit dense_split = split_dataset(dense, 0.25F, first);
    const SparseDatasetSplit sparse_split = split_dataset(sparse, 0.25F, second);
    EXPECT_EQ(sparse_split.test_indices, dense_split.test_indices);
    EXPECT_EQ(sparse_split.training.inputs.to_dense(), dense_split.training.inputs);
    EXPECT_EQ(sparse_split.test.inputs.to_dense(), dense_split.test.inputs);
    EXPECT_EQ(sparse_split.test.targets, dense_split.test.targets);
    const std::vector<Index> past_the_end{40};
    EXPECT_THROW((void)select_samples(sparse, past_the_end), std::out_of_range);
}

} // namespace
} // namespace dl::data
