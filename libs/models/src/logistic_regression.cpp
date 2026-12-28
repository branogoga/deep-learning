#include "dl/models/logistic_regression.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <stdexcept>
#include <string>
#include <utility>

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

template <InputBatch Batch>
TrainResult train_logistic_regression(neural_network::Dense& layer,
                                      const data::BasicDataset<Batch>& data,
                                      const TrainingConfiguration& configuration,
                                      ClassificationLoss loss, const EpochCallback& on_epoch) {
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

template <InputBatch Batch>
Tensor predict_probabilities(const neural_network::Dense& layer, const Batch& inputs) {
    return neural_network::Sigmoid{}.forward(layer.forward(inputs));
}

template <InputBatch Batch>
Scalar evaluate_logistic_regression(const neural_network::Dense& layer,
                                    const data::BasicDataset<Batch>& data,
                                    ClassificationLoss loss) {
    detail::require_matching(layer, data, "evaluate_logistic_regression");
    const Tensor logits = layer.forward(data.inputs);
    return loss_value(loss, logits, neural_network::Sigmoid{}.forward(logits), data.targets);
}

template <InputBatch Batch>
double largest_input_eigenvalue(const Batch& inputs, Index iterations) {
    const Index samples = inputs.shape()[0];
    const Index features = inputs.shape()[1];
    if (samples == 0) {
        throw std::invalid_argument("largest_input_eigenvalue: no samples");
    }
    // v = (weights part, bias part), starting from all ones (not perpendicular to the top
    // eigenvector, whose components for data like ours all have one sign).
    Tensor weights({features, 1}, 1.0F);
    double bias = 1;
    double eigenvalue = 0;
    for (Index iteration = 0; iteration < iterations; ++iteration) {
        // u = [X 1] v
        Tensor u = matmul(inputs, weights);
        for (Scalar& value : u.data()) {
            value += static_cast<Scalar>(bias);
        }
        // w = [X 1]^T u / N
        Tensor next = transpose(matmul(transpose(u), inputs)); // [features, 1]
        double next_bias = 0;
        for (const Scalar value : u.data()) {
            next_bias += value;
        }
        const auto n = static_cast<double>(samples);
        double squares = (next_bias / n) * (next_bias / n);
        for (Scalar& value : next.data()) {
            value = static_cast<Scalar>(value / n);
            squares += static_cast<double>(value) * static_cast<double>(value);
        }
        // v had length 1 (after the first step), so the new length is the growth: the eigenvalue.
        eigenvalue = std::sqrt(squares);
        if (eigenvalue == 0) {
            return 0;
        }
        // Stop once the direction has settled (a step moves it by less than 1e-5): the
        // eigenvalue is then good to far more digits than a learning rate needs.
        const double next_bias_unit = next_bias / n / eigenvalue;
        double change = (next_bias_unit - bias) * (next_bias_unit - bias);
        for (Index i = 0; i < next.size(); ++i) {
            next[i] = static_cast<Scalar>(next[i] / eigenvalue);
            const double difference =
                static_cast<double>(next[i]) - static_cast<double>(weights[i]);
            change += difference * difference;
        }
        weights = std::move(next);
        bias = next_bias_unit;
        if (iteration > 0 && std::sqrt(change) < 1e-5) {
            break;
        }
    }
    return eigenvalue;
}

// The kinds of batch these are compiled for. Another InputBatch needs one line each here.
template TrainResult train_logistic_regression(neural_network::Dense&, const data::Dataset&,
                                               const TrainingConfiguration&, ClassificationLoss,
                                               const EpochCallback&);
template TrainResult train_logistic_regression(neural_network::Dense&, const data::SparseDataset&,
                                               const TrainingConfiguration&, ClassificationLoss,
                                               const EpochCallback&);
template Tensor predict_probabilities(const neural_network::Dense&, const Tensor&);
template Tensor predict_probabilities(const neural_network::Dense&, const SparseMatrix&);
template Scalar evaluate_logistic_regression(const neural_network::Dense&, const data::Dataset&,
                                             ClassificationLoss);
template Scalar evaluate_logistic_regression(const neural_network::Dense&,
                                             const data::SparseDataset&, ClassificationLoss);
template double largest_input_eigenvalue(const Tensor&, Index);
template double largest_input_eigenvalue(const SparseMatrix&, Index);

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
