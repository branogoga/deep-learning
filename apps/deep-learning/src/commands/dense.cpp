#include "commands/dense.hpp"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <format>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "dl/core/random_number_generator.hpp"
#include "dl/data/standardization.hpp"
#include "dl/data/synthetic.hpp"
#include "dl/models/dense_io.hpp"
#include "dl/models/dense_regression.hpp"
#include "dl/neural-network/dense.hpp"

namespace dl::cli {

namespace {

struct TrainOptions {
    Index samples{200};
    /// One row per output: --weights 3,-2 is one output, --weights 1,0 --weights 0,1 are two.
    std::vector<std::vector<Scalar>> weights;
    std::vector<Scalar> bias; ///< one per output
    Scalar noise_standard_deviation{0.1F};
    Scalar input_min{-1};
    Scalar input_max{1};
    bool standardize{false};
    models::TrainingConfiguration training{.epochs = 500, .learning_rate = 0.1F};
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

/// "y = 3.0000*x1 - 2.0000*x2 + 1.0000" for output row `output` of the layer
/// ("y = 2.0000*x + 1.0000" for a single input, "y2 = ..." when there are several outputs).
std::string equation(const neural_network::Dense& layer, Index output = 0) {
    const auto signed_term = [](Scalar value, bool first) {
        if (std::abs(value) < Scalar{5e-5F}) {
            value = Scalar{0}; // print "+ 0.0000", not "- 0.0000" for tiny negative values
        }
        if (first) {
            return std::format("{:.4f}", value);
        }
        return std::format(" {} {:.4f}", std::signbit(value) ? '-' : '+', std::abs(value));
    };
    std::string text =
        layer.outputs() == 1 ? std::string{"y = "} : std::format("y{} = ", output + 1);
    for (Index input = 0; input < layer.inputs(); ++input) {
        text += signed_term(layer.weight().value(output, input), input == 0) +
                (layer.inputs() == 1 ? std::string{"*x"} : std::format("*x{}", input + 1));
    }
    return text + signed_term(layer.bias().value[output], false);
}

std::string format_values(std::span<const Scalar> values) {
    std::string text = values.size() == 1 ? "" : "(";
    for (Index i = 0; i < values.size(); ++i) {
        text += std::format("{}{:.4f}", i == 0 ? "" : ", ", values[i]);
    }
    return text + (values.size() == 1 ? "" : ")");
}

/// Parses "1.5,-2,3" into numbers. Throws std::invalid_argument on anything else.
std::vector<Scalar> parse_sample(std::string_view text) {
    std::vector<Scalar> values;
    while (true) {
        const std::size_t comma = text.find(',');
        const std::string_view token = text.substr(0, comma);
        Scalar value{};
        const auto [end, error] = std::from_chars(token.data(), token.data() + token.size(), value);
        if (token.empty() || error != std::errc{} || end != token.data() + token.size()) {
            throw std::invalid_argument(
                std::format("'{}' is not a comma separated list of numbers", std::string{text}));
        }
        values.push_back(value);
        if (comma == std::string_view::npos) {
            return values;
        }
        text.remove_prefix(comma + 1);
    }
}

/// Every output's equation: " y = ..." for one output, one indented line each for several.
std::string equations(const neural_network::Dense& layer, std::string_view indent) {
    if (layer.outputs() == 1) {
        return " " + equation(layer);
    }
    std::string text;
    for (Index output = 0; output < layer.outputs(); ++output) {
        text += std::format("\n{}{}", indent, equation(layer, output));
    }
    return text;
}

void run_train(TrainOptions options) {
    if (options.weights.empty()) {
        options.weights = {{3, -2}};
    }
    if (options.bias.empty()) {
        options.bias.assign(options.weights.size(), options.weights.size() == 1 ? 1.0F : 0.0F);
    }
    const Index outputs = options.weights.size();
    const Index inputs = options.weights.front().size();
    std::vector<Scalar> weight_values;
    for (const std::vector<Scalar>& row : options.weights) {
        if (row.size() != inputs) {
            throw std::invalid_argument(
                std::format("every --weights row needs the same number of inputs: {} and {}",
                            inputs, row.size()));
        }
        weight_values.insert(weight_values.end(), row.begin(), row.end());
    }
    if (options.bias.size() != outputs) {
        throw std::invalid_argument(
            std::format("--bias needs one value per output: {} outputs, {} biases", outputs,
                        options.bias.size()));
    }
    RandomNumberGenerator random_number_generator{options.seed};
    const data::LinearSpecification specification{
        .weight = Tensor({outputs, inputs}, weight_values),
        .bias = Tensor({outputs}, options.bias),
        .noise_standard_deviation = options.noise_standard_deviation,
        .input_min = options.input_min,
        .input_max = options.input_max};
    const data::Dataset raw =
        data::make_linear(options.samples, specification, random_number_generator);

    // Small random initial weights; bias starts at zero.
    neural_network::Dense layer =
        neural_network::Dense::random(inputs, outputs, random_number_generator);

    const neural_network::Dense truth{specification.weight, specification.bias};
    const std::string sampling =
        std::format("inputs in [{}, {}), {} samples, seed {}", options.input_min, options.input_max,
                    options.samples, options.seed);
    std::cout << std::format("Dense layer, {} input{} -> {} output{}   y = W*x + b\n", inputs,
                             inputs == 1 ? "" : "s", outputs, outputs == 1 ? "" : "s");
    if (outputs == 1) {
        std::cout << std::format("  data: {} + N(0, {}^2), {}\n", equation(truth),
                                 options.noise_standard_deviation, sampling);
    } else {
        std::cout << std::format("  data: every output + N(0, {}^2), {}{}\n",
                                 options.noise_standard_deviation, sampling,
                                 equations(truth, "    "));
    }
    std::cout << std::format("  init:{}\n", equations(layer, "    "));

    // Optionally rescale every input to mean 0 and standard deviation 1 before training.
    std::optional<data::Standardization> standardization;
    data::Dataset training_data = raw;
    if (options.standardize) {
        standardization = data::fit_standardization(raw.inputs);
        training_data.inputs = data::standardize(raw.inputs, *standardization);
        std::cout << std::format("  standardize: mean {}, standard deviation {}\n",
                                 format_values(standardization->mean.data()),
                                 format_values(standardization->standard_deviation.data()));
    }

    const auto log = [&](const models::EpochReport& report) {
        if (report.epoch == 1 || report.epoch % options.log_every == 0 ||
            report.epoch == options.training.epochs) {
            std::cout << std::format("  epoch {:>5}  loss {:.6f}\n", report.epoch, report.loss);
        }
    };
    models::train_dense_regression(layer, training_data, options.training, log);

    if (standardization) {
        // Express the result in terms of the raw inputs, so the saved model needs no scaling.
        layer = models::fold_standardization(layer, *standardization);
    }
    std::cout << std::format("Learned:{}  (final mean squared error {:.6f})\n",
                             equations(layer, "  "), models::evaluate_dense_regression(layer, raw));

    if (!options.output.empty()) {
        models::save_dense(options.output, layer);
        std::cout << std::format("Saved model to {}\n", options.output);
    }
}

void run_predict(const PredictOptions& options) {
    const neural_network::Dense layer = models::load_dense(options.model);
    for (const std::string& text : options.samples) {
        const std::vector<Scalar> sample = parse_sample(text);
        if (sample.size() != layer.inputs()) {
            throw std::invalid_argument(std::format("'{}' has {} values, the model expects {}",
                                                    text, sample.size(), layer.inputs()));
        }
        const Tensor output = layer.forward(Tensor({1, sample.size()}, sample));
        std::cout << std::format("x = {} -> y = {}\n", format_values(sample),
                                 format_values(output.data()));
    }
}

void run_export(const ExportOptions& options) {
    const neural_network::Dense layer = models::load_dense(options.model);
    models::export_dense_onnx(options.output, layer);
    std::cout << std::format("Exported {} to ONNX: {}\n", options.model, options.output);
}

} // namespace

void register_dense_commands(CLI::App& train, CLI::App& predict, CLI::App& exporter) {
    auto train_options = std::make_shared<TrainOptions>();
    auto* train_command = train.add_subcommand(
        "dense", "Fit a neuron y = w1*x1 + ... + wn*xn + b (a line, plane or hyperplane)");
    train_command
        ->add_option("--weights", train_options->weights,
                     "Weights of the true plane, one per input, e.g. 3,-2 (the default). Repeat "
                     "for several outputs: --weights 1,0 --weights 0,1")
        ->delimiter(',');
    train_command
        ->add_option("--bias", train_options->bias,
                     "Bias of the true plane, one per output, e.g. 1 (the default for one "
                     "output) or 0.5,0 (default 0 for several)")
        ->delimiter(',');
    train_command->add_option("--samples", train_options->samples, "Number of training samples")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    train_command
        ->add_option("--noise", train_options->noise_standard_deviation,
                     "Standard deviation of Gaussian noise on y")
        ->check(CLI::NonNegativeNumber)
        ->capture_default_str();
    train_command
        ->add_option("--input-min", train_options->input_min,
                     "Smallest input value (every input is uniform in [input-min, input-max))")
        ->capture_default_str();
    train_command->add_option("--input-max", train_options->input_max, "Largest input value")
        ->capture_default_str();
    train_command->add_flag("--standardize", train_options->standardize,
                            "Rescale inputs to mean 0, standard deviation 1 while training");
    train_command
        ->add_option("--epochs", train_options->training.epochs, "Training epochs (full-batch)")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    train_command
        ->add_option("--learning-rate,--lr", train_options->training.learning_rate, "Learning rate")
        ->check(CLI::PositiveNumber)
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
    auto* predict_command = predict.add_subcommand("dense", "Evaluate a trained dense layer");
    predict_command
        ->add_option("-m,--model", predict_options->model,
                     "Checkpoint written by `train dense --output`")
        ->required()
        ->check(CLI::ExistingFile);
    predict_command
        ->add_option("samples", predict_options->samples,
                     "One sample per argument, inputs separated by commas, e.g. 1,2 "
                     "(put `--` before the samples if any starts with a minus sign)")
        ->required();
    predict_command->callback([predict_options] { run_predict(*predict_options); });

    auto export_options = std::make_shared<ExportOptions>();
    auto* export_command = exporter.add_subcommand("dense", "Export a trained dense layer to ONNX");
    export_command
        ->add_option("-m,--model", export_options->model,
                     "Checkpoint written by `train dense --output`")
        ->required()
        ->check(CLI::ExistingFile);
    export_command->add_option("-o,--output", export_options->output, "Output .onnx file")
        ->required();
    export_command->callback([export_options] { run_export(*export_options); });
}

} // namespace dl::cli
