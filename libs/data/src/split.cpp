#include "dl/data/split.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace dl::data {

namespace {

template <typename InputMatrix>
BasicDataset<InputMatrix> select(const BasicDataset<InputMatrix>& dataset,
                                 std::span<const Index> indices) {
    try {
        return {.inputs = select_rows(dataset.inputs, indices),
                .targets = select_rows(dataset.targets, indices)};
    } catch (const std::out_of_range&) {
        throw std::out_of_range(
            std::format("select_samples: an index past the {} samples", dataset.size()));
    }
}

template <typename InputMatrix>
BasicDatasetSplit<InputMatrix> split(const BasicDataset<InputMatrix>& dataset, Scalar test_fraction,
                                     RandomNumberGenerator& random_number_generator) {
    if (!(test_fraction > 0 && test_fraction < 1)) {
        throw std::invalid_argument(
            std::format("split_dataset: test fraction must be in (0, 1), got {}", test_fraction));
    }
    const Index samples = dataset.size();
    const auto test_samples = static_cast<Index>(
        std::lround(static_cast<double>(test_fraction) * static_cast<double>(samples)));
    if (test_samples == 0 || test_samples == samples) {
        throw std::invalid_argument(
            std::format("split_dataset: {} samples and test fraction {} leave one part empty",
                        samples, test_fraction));
    }

    std::vector<Index> order(samples);
    std::iota(order.begin(), order.end(), Index{0});
    std::ranges::shuffle(order, random_number_generator.engine());
    const std::span<const Index> all{order};
    const std::span<const Index> training = all.subspan(test_samples);
    const std::span<const Index> test = all.first(test_samples);
    return {.training = select(dataset, training),
            .test = select(dataset, test),
            .training_indices = {training.begin(), training.end()},
            .test_indices = {test.begin(), test.end()}};
}

} // namespace

Dataset select_samples(const Dataset& dataset, std::span<const Index> indices) {
    return select(dataset, indices);
}

SparseDataset select_samples(const SparseDataset& dataset, std::span<const Index> indices) {
    return select(dataset, indices);
}

DatasetSplit split_dataset(const Dataset& dataset, Scalar test_fraction,
                           RandomNumberGenerator& random_number_generator) {
    return split(dataset, test_fraction, random_number_generator);
}

SparseDatasetSplit split_dataset(const SparseDataset& dataset, Scalar test_fraction,
                                 RandomNumberGenerator& random_number_generator) {
    return split(dataset, test_fraction, random_number_generator);
}

} // namespace dl::data
