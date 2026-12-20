#pragma once

#include <functional>

#include "dl/core/types.hpp"

namespace dl::models {

/// Hyper-parameters shared by the training recipes.
struct TrainingConfiguration {
    Index epochs{200};
    Scalar learning_rate{0.1F};
};

/// Reported after every epoch (after the optimizer step).
struct EpochReport {
    Index epoch; ///< 1-based
    Scalar loss; ///< loss measured during this epoch's forward pass
};

using EpochCallback = std::function<void(const EpochReport&)>;

struct TrainResult {
    Scalar final_loss;
};

} // namespace dl::models
