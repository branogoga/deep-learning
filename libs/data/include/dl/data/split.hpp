#pragma once

#include <span>

#include "dl/core/random_number_generator.hpp"
#include "dl/data/dataset.hpp"

namespace dl::data {

/// The samples at the given row indices, in that order.
/// Throws std::out_of_range for an index past the end.
[[nodiscard]] Dataset select_samples(const Dataset& dataset, std::span<const Index> indices);

struct DatasetSplit {
    Dataset training;
    Dataset test;
};

/// Shuffles the samples, then puts round(test_fraction * samples) of them into the test set and
/// the rest into the training set. Shuffling matters: real data files are often sorted (by
/// region, by date, by class), and the last rows would otherwise all land in the test set.
/// Throws std::invalid_argument unless 0 < test_fraction < 1 and both parts get a sample.
[[nodiscard]] DatasetSplit split_dataset(const Dataset& dataset, Scalar test_fraction,
                                         RandomNumberGenerator& random_number_generator);

} // namespace dl::data
