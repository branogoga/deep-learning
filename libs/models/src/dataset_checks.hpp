#pragma once

// Private to dl::models: checks shared by the training recipes.

#include "dl/data/dataset.hpp"
#include "dl/neural-network/dense.hpp"

namespace dl::models::detail {

/// Throws std::invalid_argument if the dataset is empty, its inputs and targets disagree on the
/// number of samples, or it doesn't have the layer's numbers of inputs and outputs. `caller`
/// starts the message.
void require_matching(const neural_network::Dense& layer, const data::Dataset& data,
                      const char* caller);

} // namespace dl::models::detail
