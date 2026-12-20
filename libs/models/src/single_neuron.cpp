#include "dl/models/single_neuron.hpp"

#include <stdexcept>
#include <vector>

#include "dl/loss-function/mean_squared_error.hpp"
#include "dl/optimizer/stochastic_gradient_descent.hpp"

namespace dl::models {

namespace {

std::vector<Scalar> predict_all(const neural_network::Neuron& neuron, const data::Dataset1D& data) {
    std::vector<Scalar> predictions(data.size());
    for (Index i = 0; i < data.size(); ++i) {
        predictions[i] = neuron.forward(data.x[i]);
    }
    return predictions;
}

} // namespace

TrainResult train_single_neuron(neural_network::Neuron& neuron, const data::Dataset1D& data,
                                const TrainingConfiguration& configuration,
                                const EpochCallback& on_epoch) {
    if (data.size() == 0 || data.x.size() != data.y.size()) {
        throw std::invalid_argument("train_single_neuron: dataset is empty or inconsistent");
    }
    if (configuration.epochs == 0) {
        throw std::invalid_argument("train_single_neuron: epochs must be > 0");
    }

    const optimizer::StochasticGradientDescent stochastic_gradient_descent{
        configuration.learning_rate};
    Scalar loss_value = 0;

    for (Index epoch = 1; epoch <= configuration.epochs; ++epoch) {
        // Forward
        const std::vector<Scalar> predictions = predict_all(neuron, data);
        loss_value = loss_function::mean_squared_error(predictions, data.y);

        // Backward
        const std::vector<Scalar> gradient =
            loss_function::mean_squared_error_gradient(predictions, data.y);
        neuron.zero_gradient();
        for (Index i = 0; i < data.size(); ++i) {
            neuron.backward(data.x[i], gradient[i]);
        }

        // Update
        stochastic_gradient_descent.step(neuron.parameters());

        if (on_epoch) {
            on_epoch(EpochReport{epoch, loss_value});
        }
    }
    return TrainResult{loss_value};
}

Scalar evaluate_single_neuron(const neural_network::Neuron& neuron, const data::Dataset1D& data) {
    return loss_function::mean_squared_error(predict_all(neuron, data), data.y);
}

} // namespace dl::models
