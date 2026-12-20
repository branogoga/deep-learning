#include "dl/models/single_neuron.hpp"

#include <stdexcept>
#include <vector>

#include "dl/loss-function/mse.hpp"
#include "dl/optimizer/sgd.hpp"

namespace dl::models {

namespace {

std::vector<Scalar> predict_all(const neural_network::Neuron& neuron, const data::Dataset1D& data) {
    std::vector<Scalar> pred(data.size());
    for (Index i = 0; i < data.size(); ++i) {
        pred[i] = neuron.forward(data.x[i]);
    }
    return pred;
}

} // namespace

TrainResult train_single_neuron(neural_network::Neuron& neuron, const data::Dataset1D& data,
                                const TrainConfig& config, const EpochCallback& on_epoch) {
    if (data.size() == 0 || data.x.size() != data.y.size()) {
        throw std::invalid_argument("train_single_neuron: dataset is empty or inconsistent");
    }
    if (config.epochs == 0) {
        throw std::invalid_argument("train_single_neuron: epochs must be > 0");
    }

    const optimizer::Sgd sgd{config.learning_rate};
    Scalar loss_value = 0;

    for (Index epoch = 1; epoch <= config.epochs; ++epoch) {
        // Forward
        const std::vector<Scalar> pred = predict_all(neuron, data);
        loss_value = loss_function::mse(pred, data.y);

        // Backward
        const std::vector<Scalar> grad = loss_function::mse_grad(pred, data.y);
        neuron.zero_grad();
        for (Index i = 0; i < data.size(); ++i) {
            neuron.backward(data.x[i], grad[i]);
        }

        // Update
        sgd.step(neuron.parameters());

        if (on_epoch) {
            on_epoch(EpochReport{epoch, loss_value});
        }
    }
    return TrainResult{loss_value};
}

Scalar evaluate_single_neuron(const neural_network::Neuron& neuron, const data::Dataset1D& data) {
    return loss_function::mse(predict_all(neuron, data), data.y);
}

} // namespace dl::models
