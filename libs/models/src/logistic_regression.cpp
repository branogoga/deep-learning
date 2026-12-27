#include "dl/models/logistic_regression.hpp"

#include <algorithm>
#include <cstdint>
#include <format>
#include <stdexcept>
#include <string>

#include "checkpoint.hpp"
#include "dataset_checks.hpp"
#include "dl/loss-function/binary_cross_entropy.hpp"
#include "dl/loss-function/mean_squared_error.hpp"
#include "dl/models/dense_io.hpp"
#include "dl/neural-network/sigmoid.hpp"
#include "dl/optimizer/stochastic_gradient_descent.hpp"

namespace dl::models {

namespace {

constexpr const char* kModelName = "logistic";
constexpr const char* kFormatVersion = "1";

void require_probability_targets(const Tensor& targets, const char* caller) {
    for (const Scalar target : targets.data()) {
        if (!(target >= Scalar{0} && target <= Scalar{1})) {
            throw std::invalid_argument(
                std::format("{}: targets must lie in [0, 1], got {}", caller, target));
        }
    }
}

/// The loss of logits Z and probabilities P = sigmoid(Z) against targets T.
Scalar loss_value(ClassificationLoss loss, const Tensor& logits, const Tensor& probabilities,
                  const Tensor& targets) {
    switch (loss) {
    case ClassificationLoss::cross_entropy:
        return loss_function::binary_cross_entropy_with_logits(logits, targets);
    case ClassificationLoss::squared_error:
        return loss_function::mean_squared_error(probabilities, targets);
    }
    return Scalar{0};
}

} // namespace

std::string_view classification_loss_name(ClassificationLoss loss) {
    switch (loss) {
    case ClassificationLoss::cross_entropy:
        return "cross-entropy";
    case ClassificationLoss::squared_error:
        return "squared-error";
    }
    return "unknown";
}

ClassificationLoss parse_classification_loss(std::string_view name) {
    for (const ClassificationLoss loss :
         {ClassificationLoss::cross_entropy, ClassificationLoss::squared_error}) {
        if (name == classification_loss_name(loss)) {
            return loss;
        }
    }
    throw std::invalid_argument(std::format(
        "unknown loss '{}' (expected cross-entropy or squared-error)", std::string{name}));
}

namespace {

/// The training loop, the same for dense and sparse inputs.
template <typename InputMatrix>
TrainResult train(neural_network::Dense& layer, const data::BasicDataset<InputMatrix>& data,
                  const TrainingConfiguration& configuration, ClassificationLoss loss,
                  const EpochCallback& on_epoch) {
    detail::require_matching(layer, data, "train_logistic_regression");
    require_probability_targets(data.targets, "train_logistic_regression");
    if (configuration.epochs == 0) {
        throw std::invalid_argument("train_logistic_regression: epochs must be > 0");
    }
    if (configuration.l2_regularization < Scalar{0}) {
        throw std::invalid_argument("train_logistic_regression: l2_regularization must be >= 0");
    }

    const neural_network::Sigmoid sigmoid;
    const optimizer::StochasticGradientDescent stochastic_gradient_descent{
        configuration.learning_rate};
    Scalar current_loss = 0;

    for (Index epoch = 1; epoch <= configuration.epochs; ++epoch) {
        // Forward
        const Tensor logits = layer.forward(data.inputs);
        const Tensor probabilities = sigmoid.forward(logits);
        current_loss = loss_value(loss, logits, probabilities, data.targets);
        const Scalar accuracy = classification_accuracy(probabilities, data.targets);

        // Backward: dL/dZ, then through the dense layer.
        const Tensor logit_gradient =
            loss == ClassificationLoss::cross_entropy
                // p - t directly: the sigmoid's derivative cancels against the loss's.
                ? loss_function::binary_cross_entropy_with_logits_gradient(logits, data.targets)
                // The chain rule step by step: dL/dP, then times P (1 - P).
                : sigmoid.backward(probabilities, loss_function::mean_squared_error_gradient(
                                                      probabilities, data.targets));
        layer.zero_gradient();
        // Only dL/dW and dL/db: nothing comes before this layer, so dL/dX isn't needed.
        layer.accumulate_gradients(data.inputs, logit_gradient);
        if (configuration.l2_regularization > Scalar{0}) {
            layer.weight().gradient +=
                (Scalar{2} * configuration.l2_regularization) * layer.weight().value;
        }

        // Update
        stochastic_gradient_descent.step(layer.parameters());

        if (on_epoch) {
            on_epoch(EpochReport{.epoch = epoch, .loss = current_loss, .accuracy = accuracy});
        }
    }
    return TrainResult{current_loss};
}

template <typename InputMatrix>
Scalar evaluate(const neural_network::Dense& layer, const data::BasicDataset<InputMatrix>& data,
                ClassificationLoss loss) {
    detail::require_matching(layer, data, "evaluate_logistic_regression");
    const Tensor logits = layer.forward(data.inputs);
    return loss_value(loss, logits, neural_network::Sigmoid{}.forward(logits), data.targets);
}

} // namespace

TrainResult train_logistic_regression(neural_network::Dense& layer, const data::Dataset& data,
                                      const TrainingConfiguration& configuration,
                                      ClassificationLoss loss, const EpochCallback& on_epoch) {
    return train(layer, data, configuration, loss, on_epoch);
}

TrainResult train_logistic_regression(neural_network::Dense& layer, const data::SparseDataset& data,
                                      const TrainingConfiguration& configuration,
                                      ClassificationLoss loss, const EpochCallback& on_epoch) {
    return train(layer, data, configuration, loss, on_epoch);
}

Tensor predict_probabilities(const neural_network::Dense& layer, const Tensor& inputs) {
    return neural_network::Sigmoid{}.forward(layer.forward(inputs));
}

Tensor predict_probabilities(const neural_network::Dense& layer, const SparseMatrix& inputs) {
    return neural_network::Sigmoid{}.forward(layer.forward(inputs));
}

Scalar evaluate_logistic_regression(const neural_network::Dense& layer, const data::Dataset& data,
                                    ClassificationLoss loss) {
    return evaluate(layer, data, loss);
}

Scalar evaluate_logistic_regression(const neural_network::Dense& layer,
                                    const data::SparseDataset& data, ClassificationLoss loss) {
    return evaluate(layer, data, loss);
}

Scalar classification_accuracy(const Tensor& probabilities, const Tensor& targets,
                               Scalar threshold) {
    if (probabilities.size() == 0 || probabilities.shape() != targets.shape()) {
        throw std::invalid_argument(std::format(
            "classification_accuracy: need equal, non-empty shapes (probabilities={}, targets={})",
            to_string(probabilities.shape()), to_string(targets.shape())));
    }
    Index correct = 0;
    for (Index i = 0; i < probabilities.size(); ++i) {
        if ((probabilities[i] >= threshold) == (targets[i] >= Scalar{0.5F})) {
            ++correct;
        }
    }
    return static_cast<Scalar>(correct) / static_cast<Scalar>(probabilities.size());
}

std::vector<CalibrationBin> calibration_bins(const Tensor& probabilities, const Tensor& targets,
                                             Index bins) {
    if (bins == 0 || probabilities.size() == 0 || probabilities.shape() != targets.shape()) {
        throw std::invalid_argument(std::format(
            "calibration_bins: need bins > 0 and equal, non-empty shapes (probabilities={}, "
            "targets={})",
            to_string(probabilities.shape()), to_string(targets.shape())));
    }
    std::vector<double> probability_sums(bins, 0.0);
    std::vector<double> positives(bins, 0.0);
    std::vector<Index> counts(bins, 0);
    for (Index i = 0; i < probabilities.size(); ++i) {
        const double probability = probabilities[i];
        const auto bin =
            std::min(bins - 1, static_cast<Index>(probability * static_cast<double>(bins)));
        probability_sums[bin] += probability;
        positives[bin] += targets[i] >= Scalar{0.5F} ? 1.0 : 0.0;
        ++counts[bin];
    }
    std::vector<CalibrationBin> result;
    for (Index bin = 0; bin < bins; ++bin) {
        const double count = static_cast<double>(counts[bin]);
        result.push_back(
            {.lower = static_cast<Scalar>(static_cast<double>(bin) / static_cast<double>(bins)),
             .upper = static_cast<Scalar>(static_cast<double>(bin + 1) / static_cast<double>(bins)),
             .count = counts[bin],
             .mean_probability =
                 counts[bin] == 0 ? Scalar{0} : static_cast<Scalar>(probability_sums[bin] / count),
             .fraction_positive =
                 counts[bin] == 0 ? Scalar{0} : static_cast<Scalar>(positives[bin] / count)});
    }
    return result;
}

void save_logistic(const std::filesystem::path& path, const neural_network::Dense& layer) {
    detail::save_checkpoint(path, dense_state(layer), kModelName, kFormatVersion);
}

neural_network::Dense load_logistic(const std::filesystem::path& path) {
    return dense_from_state(detail::load_checkpoint(path, kModelName, kFormatVersion).tensors);
}

onnx::ModelBuilder logistic_to_onnx(const neural_network::Dense& layer) {
    const serialization::TensorMap state = dense_state(layer);
    onnx::ModelBuilder builder{kModelName};
    builder.set_doc_string("Logistic regression P = sigmoid(X * W^T + b)");
    builder.add_input("x", {std::string{"batch"}, static_cast<std::int64_t>(layer.inputs())});
    builder.add_initializer("weight", state.at("weight"));
    builder.add_initializer("bias", state.at("bias"));
    builder.add_node("Gemm", {"x", "weight", "bias"}, {"logit"}, {{"transB", std::int64_t{1}}});
    builder.add_node("Sigmoid", {"logit"}, {"probability"});
    builder.add_output("probability",
                       {std::string{"batch"}, static_cast<std::int64_t>(layer.outputs())});
    return builder;
}

void export_logistic_onnx(const std::filesystem::path& path, const neural_network::Dense& layer) {
    logistic_to_onnx(layer).save(path);
}

} // namespace dl::models
