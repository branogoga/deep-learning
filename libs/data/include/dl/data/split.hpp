#pragma once

#include <span>
#include <vector>

#include "dl/core/random_number_generator.hpp"
#include "dl/data/dataset.hpp"

namespace dl::data {

// The functions here are compiled for Dataset and SparseDataset (split.cpp). Another kind of
// batch also needs a select_rows() overload and one line per function at the end of split.cpp.

/// The samples at the given row indices, in that order.
/// Throws std::out_of_range for an index past the end.
template <InputBatch Batch>
[[nodiscard]] BasicDataset<Batch> select_samples(const BasicDataset<Batch>& dataset,
                                                 std::span<const Index> indices);

template <InputBatch Batch>
struct BasicDatasetSplit {
    BasicDataset<Batch> training;
    BasicDataset<Batch> test;
    /// Which rows of the original dataset went where, in the order of the parts' samples.
    std::vector<Index> training_indices{};
    std::vector<Index> test_indices{};
};

using DatasetSplit = BasicDatasetSplit<Tensor>;
using SparseDatasetSplit = BasicDatasetSplit<SparseMatrix>;

/// Shuffles the samples, then puts round(test_fraction * samples) of them into the test set and
/// the rest into the training set. Shuffling matters: real data files are often sorted (by
/// region, by date, by class), and the last rows would otherwise all land in the test set.
/// Throws std::invalid_argument unless 0 < test_fraction < 1 and both parts get a sample.
/// The same seed gives the same split for a Dataset and a SparseDataset of the same size.
template <InputBatch Batch>
[[nodiscard]] BasicDatasetSplit<Batch>
split_dataset(const BasicDataset<Batch>& dataset, Scalar test_fraction,
              RandomNumberGenerator& random_number_generator);

} // namespace dl::data
