#pragma once

#include <functional>
#include <optional>

#include "dl/core/types.hpp"

namespace dl::models {

/// Hyper-parameters shared by the training recipes.
struct TrainingConfiguration {
    Index epochs{200};
    Scalar learning_rate{0.1F};
    /// L2 regularization (ridge, weight decay): training minimizes
    ///     loss + l2_regularization * (sum of squared weights)
    /// so every weight gets 2 * l2_regularization * w added to its gradient. Biases are not
    /// penalized: shifting all targets by a constant should not cost anything.
    Scalar l2_regularization{0};
};

/// Reported after every epoch (after the optimizer step).
struct EpochReport {
    Index epoch; ///< 1-based
    /// The recipe's loss on this epoch's forward pass (mean squared error for regression), without
    /// the regularization term, so it stays comparable across regularization strengths.
    Scalar loss;
    /// Classification only: the fraction of samples this epoch's forward pass put in the right
    /// class (probability >= 0.5 for class 1). Empty for regression.
    std::optional<Scalar> accuracy;
};

using EpochCallback = std::function<void(const EpochReport&)>;

struct TrainResult {
    Scalar final_loss;
};

} // namespace dl::models
