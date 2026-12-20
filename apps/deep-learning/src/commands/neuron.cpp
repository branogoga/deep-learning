#include "commands/neuron.hpp"

#include <cstdint>
#include <format>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "dl/core/random.hpp"
#include "dl/data/synthetic.hpp"
#include "dl/models/single_neuron.hpp"
#include "dl/models/single_neuron_io.hpp"
#include "dl/neural-network/neuron.hpp"

namespace dl::cli {

namespace {

struct TrainOptions {
    Index samples{100};
    data::LinearSpec spec{.slope = 2, .intercept = 1, .noise_stddev = 0.1F};
    models::TrainConfig train;
    std::uint64_t seed{42};
    Index log_every{20};
    std::string out;
};

struct PredictOptions {
    std::string model;
    std::vector<Scalar> inputs;
};

struct ExportOptions {
    std::string model;
    std::string out;
};

void run_train(const TrainOptions& opt) {
    Rng rng{opt.seed};
    const data::Dataset1D data = data::make_linear(opt.samples, opt.spec, rng);

    // Small random initial weight; bias starts at zero.
    neural_network::Neuron neuron{rng.uniform(-1, 1), 0};

    std::cout << std::format("Single neuron  y = w*x + b\n"
                             "  data: y = {}*x + {} + N(0, {}^2), {} samples, seed {}\n"
                             "  init: w = {:.4f}, b = {:.4f}\n",
                             opt.spec.slope, opt.spec.intercept, opt.spec.noise_stddev, opt.samples,
                             opt.seed, neuron.weight().value, neuron.bias().value);

    const auto log = [&](const models::EpochReport& r) {
        if (r.epoch == 1 || r.epoch % opt.log_every == 0 || r.epoch == opt.train.epochs) {
            std::cout << std::format("  epoch {:>5}  loss {:.6f}  w {:.4f}  b {:.4f}\n", r.epoch,
                                     r.loss, neuron.weight().value, neuron.bias().value);
        }
    };
    models::train_single_neuron(neuron, data, opt.train, log);

    std::cout << std::format("Learned: y = {:.4f}*x + {:.4f}  (final MSE {:.6f})\n",
                             neuron.weight().value, neuron.bias().value,
                             models::evaluate_single_neuron(neuron, data));

    if (!opt.out.empty()) {
        models::save_single_neuron(opt.out, neuron);
        std::cout << std::format("Saved model to {}\n", opt.out);
    }
}

void run_predict(const PredictOptions& opt) {
    const neural_network::Neuron neuron = models::load_single_neuron(opt.model);
    for (const Scalar x : opt.inputs) {
        std::cout << std::format("x = {:.4f} -> y = {:.4f}\n", x, neuron.forward(x));
    }
}

void run_export(const ExportOptions& opt) {
    const neural_network::Neuron neuron = models::load_single_neuron(opt.model);
    models::export_single_neuron_onnx(opt.out, neuron);
    std::cout << std::format("Exported {} to ONNX: {}\n", opt.model, opt.out);
}

} // namespace

void register_neuron_commands(CLI::App& train, CLI::App& predict, CLI::App& exporter) {
    auto topt = std::make_shared<TrainOptions>();
    auto* t = train.add_subcommand("neuron", "Stage 1: fit a single neuron y = w*x + b to a line");
    t->add_option("--samples", topt->samples, "Number of training samples")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    t->add_option("--slope", topt->spec.slope, "Slope of the true line")->capture_default_str();
    t->add_option("--intercept", topt->spec.intercept, "Intercept of the true line")
        ->capture_default_str();
    t->add_option("--noise", topt->spec.noise_stddev, "Std-dev of Gaussian noise on y")
        ->check(CLI::NonNegativeNumber)
        ->capture_default_str();
    t->add_option("--epochs", topt->train.epochs, "Training epochs (full-batch)")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    t->add_option("--lr", topt->train.learning_rate, "Learning rate")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    t->add_option("--seed", topt->seed, "Random seed")->capture_default_str();
    t->add_option("--log-every", topt->log_every, "Print progress every N epochs")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    t->add_option("-o,--out", topt->out, "Save the trained model as a .safetensors checkpoint");
    t->callback([topt] { run_train(*topt); });

    auto popt = std::make_shared<PredictOptions>();
    auto* p = predict.add_subcommand("neuron", "Stage 1: evaluate a trained single neuron");
    p->add_option("-m,--model", popt->model, "Checkpoint written by `train neuron --out`")
        ->required()
        ->check(CLI::ExistingFile);
    p->add_option("inputs", popt->inputs, "Input values x (use `--` before negative numbers)")
        ->required();
    p->callback([popt] { run_predict(*popt); });

    auto eopt = std::make_shared<ExportOptions>();
    auto* e = exporter.add_subcommand("neuron", "Stage 1: export a trained single neuron to ONNX");
    e->add_option("-m,--model", eopt->model, "Checkpoint written by `train neuron --out`")
        ->required()
        ->check(CLI::ExistingFile);
    e->add_option("-o,--out", eopt->out, "Output .onnx file")->required();
    e->callback([eopt] { run_export(*eopt); });
}

} // namespace dl::cli
