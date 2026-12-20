#pragma once

#include "dl/data/synthetic.hpp"
#include "dl/models/training.hpp"
#include "dl/neural-network/neuron.hpp"

namespace dl::models {

/// Stage 1 recipe: full-batch gradient descent of a single Neuron with mean squared error loss.
///
/// Each epoch: forward all samples -> mean squared error -> dL/dy per sample -> Neuron::backward
/// accumulates dL/dw, dL/db -> one stochastic gradient descent step.
TrainResult train_single_neuron(neural_network::Neuron& neuron, const data::Dataset1D& data,
                                const TrainingConfiguration& configuration,
                                const EpochCallback& on_epoch = {});

/// Mean squared error of the neuron's predictions on the dataset.
[[nodiscard]] Scalar evaluate_single_neuron(const neural_network::Neuron& neuron,
                                            const data::Dataset1D& data);

} // namespace dl::models
