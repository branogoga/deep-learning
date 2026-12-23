#include "commands/logistic.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <format>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "commands/formatting.hpp"
#include "dl/core/random_number_generator.hpp"
#include "dl/data/logic_gates.hpp"
#include "dl/models/logistic_regression.hpp"
#include "dl/neural-network/dense.hpp"

namespace dl::cli {

namespace {

struct TrainOptions {
    std::string gate{"and"};
    std::string loss{"cross-entropy"};
    models::TrainingConfiguration training{.epochs = 1000, .learning_rate = 1.0F};
    std::vector<Scalar> initial_weights; ///< empty: small random weights
    Scalar initial_bias{0};
    std::uint64_t seed{42};
    Index log_every{100};
    std::string output;
};

struct PredictOptions {
    std::string model;
    std::vector<std::string> samples;
};

struct ExportOptions {
    std::string model;
    std::string output;
};

std::string upper_case(std::string_view text) {
    std::string result{text};
    std::ranges::transform(result, result.begin(), [](unsigned char letter) {
        return static_cast<char>(std::toupper(letter));
    });
    return result;
}

std::string percent(Scalar fraction) {
    return std::format("{:.0f}%", 100.0F * fraction);
}

/// Where p = 0.5 (z = 0): a point for one input, a line for two (described by where it crosses
/// the axes), or none when z doesn't depend on the inputs at all.
std::string decision_boundary(const neural_network::Dense& layer) {
    const Scalar bias = layer.bias().value[0];
    const auto weight = [&](Index input) { return layer.weight().value(0, input); };
    const auto is_zero = [](Scalar value) { return std::abs(value) < Scalar{1e-4F}; };
    const auto crossing = [&](Index input) { return -bias / weight(input); };
    if (layer.inputs() == 1) {
        return is_zero(weight(0)) ? std::string{"none (z doesn't depend on x)"}
                                  : std::format("x = {:.4f}", crossing(0));
    }
    if (is_zero(weight(0)) && is_zero(weight(1))) {
        return "none (z doesn't depend on x, every p is the same)";
    }
    if (is_zero(weight(1))) {
        return std::format("the vertical line x1 = {:.4f}", crossing(0));
    }
    if (is_zero(weight(0))) {
        return std::format("the horizontal line x2 = {:.4f}", crossing(1));
    }
    return std::format("the line crossing x1 at {:.4f} and x2 at {:.4f}", crossing(0), crossing(1));
}

/// The truth table with the model's probability and its 0/1 answer for every row.
void print_truth_table(const neural_network::Dense& layer, const data::Dataset& dataset) {
    const Tensor probabilities = models::predict_probabilities(layer, dataset.inputs);
    std::cout << (dataset.features() == 1 ? "   x" : "  x1  x2")
              << "  target  probability  output\n";
    for (Index row = 0; row < dataset.size(); ++row) {
        std::string line;
        for (Index input = 0; input < dataset.features(); ++input) {
            line += std::format("{:>4}", dataset.inputs(row, input));
        }
        const Scalar probability = probabilities(row, 0);
        const bool output = probability >= Scalar{0.5F};
        const bool correct = output == (dataset.targets(row, 0) >= Scalar{0.5F});
        std::cout << std::format("{}  {:>6}  {:>11.4f}  {:>6}{}\n", line, dataset.targets(row, 0),
                                 probability, output ? 1 : 0, correct ? "" : "  wrong");
    }
}

void run_train(const TrainOptions& options) {
    const data::LogicGate gate = data::parse_logic_gate(options.gate);
    const models::ClassificationLoss loss = models::parse_classification_loss(options.loss);
    const data::Dataset dataset = data::make_logic_gate(gate);
    const Index inputs = dataset.features();

    RandomNumberGenerator random_number_generator{options.seed};
    neural_network::Dense layer = neural_network::Dense::random(inputs, 1, random_number_generator);
    if (!options.initial_weights.empty()) {
        if (options.initial_weights.size() != inputs) {
            throw std::invalid_argument(std::format("--initial-weights needs {} value{} for {}",
                                                    inputs, inputs == 1 ? "" : "s",
                                                    upper_case(options.gate)));
        }
        layer = neural_network::Dense{Tensor({1, inputs}, options.initial_weights),
                                      Tensor({1}, {options.initial_bias})};
    }

    std::cout << std::format("Logistic regression, {}: p = sigmoid(z), {}\n",
                             upper_case(options.gate),
                             inputs == 1 ? "z = w*x + b" : "z = w1*x1 + w2*x2 + b");
    std::cout << std::format("  loss {}, learning rate {}, {} epochs{}\n", options.loss,
                             options.training.learning_rate, options.training.epochs,
                             options.training.l2_regularization > Scalar{0}
                                 ? std::format(", L2 {}", options.training.l2_regularization)
                                 : std::string{});
    std::cout << std::format("  init:{}\n", equations(layer, "    ", "z"));

    const auto log = [&](const models::EpochReport& report) {
        if (report.epoch == 1 || report.epoch % options.log_every == 0 ||
            report.epoch == options.training.epochs) {
            std::cout << std::format("  epoch {:>5}  loss {:.6f}  accuracy {:>4}\n", report.epoch,
                                     report.loss, percent(report.accuracy.value_or(0)));
        }
    };
    models::train_logistic_regression(layer, dataset, options.training, loss, log);

    const Scalar accuracy = models::classification_accuracy(
        models::predict_probabilities(layer, dataset.inputs), dataset.targets);
    std::cout << std::format(
        "Learned:{}  ({} {:.6f}, accuracy {})\n", equations(layer, "  ", "z"), options.loss,
        models::evaluate_logistic_regression(layer, dataset, loss), percent(accuracy));
    std::cout << std::format("  boundary p = 0.5: {}\n", decision_boundary(layer));
    print_truth_table(layer, dataset);

    if (!options.output.empty()) {
        models::save_logistic(options.output, layer);
        std::cout << std::format("Saved model to {}\n", options.output);
    }
}

void run_predict(const PredictOptions& options) {
    const neural_network::Dense layer = models::load_logistic(options.model);
    for (const std::string& text : options.samples) {
        const std::vector<Scalar> sample = parse_sample(text);
        if (sample.size() != layer.inputs()) {
            throw std::invalid_argument(std::format("'{}' has {} values, the model expects {}",
                                                    text, sample.size(), layer.inputs()));
        }
        const Tensor probability =
            models::predict_probabilities(layer, Tensor({1, sample.size()}, sample));
        std::cout << std::format("x = {} -> p = {:.4f} -> {}\n", format_values(sample),
                                 probability[0], probability[0] >= Scalar{0.5F} ? 1 : 0);
    }
}

void run_export(const ExportOptions& options) {
    models::export_logistic_onnx(options.output, models::load_logistic(options.model));
    std::cout << std::format("Exported {} to ONNX: {}\n", options.model, options.output);
}

} // namespace

void register_logistic_commands(CLI::App& train, CLI::App& predict, CLI::App& exporter) {
    auto train_options = std::make_shared<TrainOptions>();
    auto* train_command = train.add_subcommand(
        "logistic", "Learn a logic gate with one neuron and a sigmoid, p = sigmoid(w*x + b)");
    train_command->add_option("--gate", train_options->gate, "Truth table to learn")
        ->check(CLI::IsMember({"not", "and", "or", "nand", "nor", "xor"}))
        ->capture_default_str();
    train_command->add_option("--loss", train_options->loss, "Loss to minimize")
        ->check(CLI::IsMember({"cross-entropy", "squared-error"}))
        ->capture_default_str();
    train_command
        ->add_option("--epochs", train_options->training.epochs, "Training epochs (full-batch)")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    train_command
        ->add_option("--learning-rate,--lr", train_options->training.learning_rate, "Learning rate")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    train_command
        ->add_option("--l2", train_options->training.l2_regularization,
                     "L2 regularization strength (penalty on the squared weights)")
        ->check(CLI::NonNegativeNumber)
        ->capture_default_str();
    train_command
        ->add_option("--initial-weights", train_options->initial_weights,
                     "Start from these weights, e.g. -6,-6, instead of small random ones")
        ->delimiter(',');
    train_command
        ->add_option("--initial-bias", train_options->initial_bias,
                     "Start from this bias (with --initial-weights)")
        ->capture_default_str();
    train_command->add_option("--seed", train_options->seed, "Random seed")->capture_default_str();
    train_command
        ->add_option("--log-every", train_options->log_every, "Print progress every N epochs")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    train_command->add_option("-o,--output", train_options->output,
                              "Save the trained model as a .safetensors checkpoint");
    train_command->callback([train_options] { run_train(*train_options); });

    auto predict_options = std::make_shared<PredictOptions>();
    auto* predict_command =
        predict.add_subcommand("logistic", "Probabilities from a trained logistic regression");
    predict_command
        ->add_option("-m,--model", predict_options->model,
                     "Checkpoint written by `train logistic --output`")
        ->required()
        ->check(CLI::ExistingFile);
    predict_command
        ->add_option("samples", predict_options->samples,
                     "One sample per argument, inputs separated by commas, e.g. 1,0")
        ->required();
    predict_command->callback([predict_options] { run_predict(*predict_options); });

    auto export_options = std::make_shared<ExportOptions>();
    auto* export_command =
        exporter.add_subcommand("logistic", "Export a trained logistic regression to ONNX");
    export_command
        ->add_option("-m,--model", export_options->model,
                     "Checkpoint written by `train logistic --output`")
        ->required()
        ->check(CLI::ExistingFile);
    export_command->add_option("-o,--output", export_options->output, "Output .onnx file")
        ->required();
    export_command->callback([export_options] { run_export(*export_options); });
}

} // namespace dl::cli
