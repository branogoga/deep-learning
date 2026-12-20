#include "commands/neuron.hpp"

#include <cstdint>
#include <format>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "dl/core/random_number_generator.hpp"
#include "dl/data/synthetic.hpp"
#include "dl/models/single_neuron.hpp"
#include "dl/models/single_neuron_io.hpp"
#include "dl/neural-network/neuron.hpp"

namespace dl::cli {

namespace {

struct TrainOptions {
    Index samples{100};
    data::LinearSpecification specification{
        .slope = 2, .intercept = 1, .noise_standard_deviation = 0.1F};
    models::TrainingConfiguration training;
    std::uint64_t seed{42};
    Index log_every{20};
    std::string output;
};

struct PredictOptions {
    std::string model;
    std::vector<Scalar> inputs;
};

struct ExportOptions {
    std::string model;
    std::string output;
};

void run_train(const TrainOptions& options) {
    RandomNumberGenerator random_number_generator{options.seed};
    const data::Dataset1D data =
        data::make_linear(options.samples, options.specification, random_number_generator);

    // Small random initial weight; bias starts at zero.
    neural_network::Neuron neuron{random_number_generator.uniform(-1, 1), 0};

    std::cout << std::format(
        "Single neuron  y = w*x + b\n"
        "  data: y = {}*x + {} + N(0, {}^2), x in [{}, {}), {} samples, seed {}\n"
        "  init: w = {:.4f}, b = {:.4f}\n",
        options.specification.slope, options.specification.intercept,
        options.specification.noise_standard_deviation, options.specification.x_min,
        options.specification.x_max, options.samples, options.seed, neuron.weight().value,
        neuron.bias().value);

    const auto log = [&](const models::EpochReport& report) {
        if (report.epoch == 1 || report.epoch % options.log_every == 0 ||
            report.epoch == options.training.epochs) {
            std::cout << std::format("  epoch {:>5}  loss {:.6f}  w {:.4f}  b {:.4f}\n",
                                     report.epoch, report.loss, neuron.weight().value,
                                     neuron.bias().value);
        }
    };
    models::train_single_neuron(neuron, data, options.training, log);

    std::cout << std::format("Learned: y = {:.4f}*x + {:.4f}  (final mean squared error {:.6f})\n",
                             neuron.weight().value, neuron.bias().value,
                             models::evaluate_single_neuron(neuron, data));

    if (!options.output.empty()) {
        models::save_single_neuron(options.output, neuron);
        std::cout << std::format("Saved model to {}\n", options.output);
    }
}

void run_predict(const PredictOptions& options) {
    const neural_network::Neuron neuron = models::load_single_neuron(options.model);
    for (const Scalar x : options.inputs) {
        std::cout << std::format("x = {:.4f} -> y = {:.4f}\n", x, neuron.forward(x));
    }
}

void run_export(const ExportOptions& options) {
    const neural_network::Neuron neuron = models::load_single_neuron(options.model);
    models::export_single_neuron_onnx(options.output, neuron);
    std::cout << std::format("Exported {} to ONNX: {}\n", options.model, options.output);
}

} // namespace

void register_neuron_commands(CLI::App& train, CLI::App& predict, CLI::App& exporter) {
    auto train_options = std::make_shared<TrainOptions>();
    auto* train_command =
        train.add_subcommand("neuron", "Stage 1: fit a single neuron y = w*x + b to a line");
    train_command->add_option("--samples", train_options->samples, "Number of training samples")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    train_command
        ->add_option("--slope", train_options->specification.slope, "Slope of the true line")
        ->capture_default_str();
    train_command
        ->add_option("--intercept", train_options->specification.intercept,
                     "Intercept of the true line")
        ->capture_default_str();
    train_command
        ->add_option("--noise", train_options->specification.noise_standard_deviation,
                     "Standard deviation of Gaussian noise on y")
        ->check(CLI::NonNegativeNumber)
        ->capture_default_str();
    train_command
        ->add_option("--x-min", train_options->specification.x_min,
                     "Smallest input x (inputs are uniform in [x-min, x-max))")
        ->capture_default_str();
    train_command->add_option("--x-max", train_options->specification.x_max, "Largest input x")
        ->capture_default_str();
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
    auto* predict_command =
        predict.add_subcommand("neuron", "Stage 1: evaluate a trained single neuron");
    predict_command
        ->add_option("-m,--model", predict_options->model,
                     "Checkpoint written by `train neuron --output`")
        ->required()
        ->check(CLI::ExistingFile);
    predict_command
        ->add_option("inputs", predict_options->inputs,
                     "Input values x (use `--` before negative numbers)")
        ->required();
    predict_command->callback([predict_options] { run_predict(*predict_options); });

    auto export_options = std::make_shared<ExportOptions>();
    auto* export_command =
        exporter.add_subcommand("neuron", "Stage 1: export a trained single neuron to ONNX");
    export_command
        ->add_option("-m,--model", export_options->model,
                     "Checkpoint written by `train neuron --output`")
        ->required()
        ->check(CLI::ExistingFile);
    export_command->add_option("-o,--output", export_options->output, "Output .onnx file")
        ->required();
    export_command->callback([export_options] { run_export(*export_options); });
}

} // namespace dl::cli
