#include "dl/data/split.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace dl::data {

namespace {

Tensor select_rows(const Tensor& matrix, std::span<const Index> indices) {
    const Index columns = matrix.dim(1);
    Tensor result({indices.size(), columns});
    for (Index row = 0; row < indices.size(); ++row) {
        if (indices[row] >= matrix.dim(0)) {
            throw std::out_of_range(std::format("select_samples: index {} with only {} samples",
                                                indices[row], matrix.dim(0)));
        }
        for (Index column = 0; column < columns; ++column) {
            result(row, column) = matrix(indices[row], column);
        }
    }
    return result;
}

} // namespace

Dataset select_samples(const Dataset& dataset, std::span<const Index> indices) {
    return {.inputs = select_rows(dataset.inputs, indices),
            .targets = select_rows(dataset.targets, indices)};
}

DatasetSplit split_dataset(const Dataset& dataset, Scalar test_fraction,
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
    return {.training = select_samples(dataset, training),
            .test = select_samples(dataset, test),
            .training_indices = {training.begin(), training.end()},
            .test_indices = {test.begin(), test.end()}};
}

} // namespace dl::data
