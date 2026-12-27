#pragma once

// Private to dl::models: checks shared by the training recipes.

#include <format>
#include <stdexcept>

#include "dl/data/dataset.hpp"
#include "dl/neural-network/dense.hpp"

namespace dl::models::detail {

/// Throws std::invalid_argument if the dataset is empty, its inputs and targets disagree on the
/// number of samples, or it doesn't have the layer's numbers of inputs and outputs. `caller`
/// starts the message. For dense and sparse inputs alike.
template <typename InputMatrix>
void require_matching(const neural_network::Dense& layer,
                      const data::BasicDataset<InputMatrix>& data, const char* caller) {
    if (data.size() == 0 || data.targets.rank() != 2 || data.targets.dim(0) != data.size()) {
        throw std::invalid_argument(
            std::format("{}: dataset is empty or inputs {} and targets {} disagree", caller,
                        to_string(data.inputs.shape()), to_string(data.targets.shape())));
    }
    if (data.features() != layer.inputs() || data.outputs() != layer.outputs()) {
        throw std::invalid_argument(
            std::format("{}: dataset has {} features and {} outputs, layer expects {} and {}",
                        caller, data.features(), data.outputs(), layer.inputs(), layer.outputs()));
    }
}

} // namespace dl::models::detail
