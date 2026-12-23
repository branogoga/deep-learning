#include "commands/housing.hpp"

#include <cmath>
#include <cstdint>
#include <format>
#include <iostream>
#include <memory>
#include <string>

#include "dl/core/random_number_generator.hpp"
#include "dl/data/california_housing.hpp"
#include "dl/data/split.hpp"
#include "dl/models/dense_io.hpp"
#include "dl/models/least_squares.hpp"
#include "dl/models/linear_regression.hpp"
#include "dl/models/regression_metrics.hpp"

namespace dl::cli {

namespace {

struct TrainOptions {
    std::string data{"data/california_housing/cal_housing.data"};
    std::string solver{"gradient"};
    bool standardize{true};
    Scalar test_fraction{0.2F};
    models::TrainingConfiguration training{.epochs = 1000, .learning_rate = 0.1F};
    std::uint64_t seed{42};
    Index log_every{100};
    std::string output;
};

/// A value in units of $100,000 as dollars: 1.2345 -> "$123,450", 0.0000042 -> "$0.42".
std::string dollars(double value) {
    const double amount = value * data::california_housing_target_unit;
    if (std::isnan(amount)) {
        return "nan"; // diverged
    }
    if (!std::isfinite(amount) || std::abs(amount) > 1e15) {
        return std::format("{:.3g}", amount); // diverging
    }
    if (std::abs(amount) < 10) {
        return std::format("{}${:.2f}", amount < 0 ? "-" : "", std::abs(amount));
    }
    const long long rounded = std::llround(amount);
    std::string digits = std::to_string(rounded < 0 ? -rounded : rounded);
    for (auto position = static_cast<std::ptrdiff_t>(digits.size()) - 3; position > 0;
         position -= 3) {
        digits.insert(static_cast<std::size_t>(position), ",");
    }
    return std::format("{}${}", rounded < 0 ? "-" : "", digits);
}

void print_metrics(const std::string& name, const models::RegressionMetrics& metrics) {
    const Scalar r_squared = metrics.r_squared;
    std::cout << std::format(
        "  {:<34} {:>10} {:>10} {:>7}\n", name, dollars(metrics.root_mean_squared_error),
        dollars(metrics.mean_absolute_error),
        std::isnan(r_squared)
            ? std::string{"nan"} // print 0.000, not -0.000, for the mean predictor
            : std::format("{:.3f}", std::abs(r_squared) < 5e-4F ? 0.0F : r_squared));
}

void run_train(const TrainOptions& options) {
    const models::Solver solver = models::parse_solver(options.solver);
    const data::Dataset dataset = data::load_california_housing(options.data);
    RandomNumberGenerator random_number_generator{options.seed};
    const data::DatasetSplit split =
        data::split_dataset(dataset, options.test_fraction, random_number_generator);

    std::cout << std::format(
        "California housing: {} districts, {} features -> median house value\n"
        "  split: {} training, {} test (shuffled, seed {})\n"
        "  {}, {}{}\n",
        dataset.size(), dataset.features(), split.training.size(), split.test.size(), options.seed,
        solver == models::Solver::gradient_descent
            ? std::format("gradient descent: {} epochs, learning rate {}", options.training.epochs,
                          options.training.learning_rate)
            : std::string{"exact solution (normal equation)"},
        options.standardize ? "inputs standardized with the training set's mean and deviation"
                            : "raw inputs",
        options.training.l2_regularization > 0
            ? std::format(", L2 {}", options.training.l2_regularization)
            : "");

    const auto log = [&](const models::EpochReport& report) {
        if (report.epoch == 1 || report.epoch % options.log_every == 0 ||
            report.epoch == options.training.epochs) {
            std::cout << std::format("  epoch {:>5}  training MSE {:.6g}\n", report.epoch,
                                     report.loss);
        }
    };
    const models::LinearRegression fitted = models::fit_linear_regression(
        split.training,
        {.solver = solver, .standardize = options.standardize, .training = options.training}, log);

    // Baseline: always predict the mean price of the training districts.
    double mean = 0;
    for (const Scalar value : split.training.targets.data()) {
        mean += value;
    }
    mean /= static_cast<double>(split.training.size());
    const Tensor mean_prediction({split.test.size(), 1}, static_cast<Scalar>(mean));

    std::cout << std::format("\n  {:<34} {:>10} {:>10} {:>7}\n", "", "RMS error", "mean |err|",
                             "R²");
    print_metrics(std::format("predict the mean ({}), test", dollars(mean)),
                  models::regression_metrics(mean_prediction, split.test.targets));
    const models::RegressionMetrics training_metrics = models::regression_metrics(
        fitted.layer.forward(split.training.inputs), split.training.targets);
    const models::RegressionMetrics test_metrics =
        models::regression_metrics(fitted.layer.forward(split.test.inputs), split.test.targets);
    print_metrics("linear model, training", training_metrics);
    print_metrics("linear model, test", test_metrics);
    if (solver == models::Solver::gradient_descent) {
        const neural_network::Dense exact =
            models::fit_least_squares(split.training, options.training.l2_regularization);
        print_metrics(
            "exact least squares, test",
            models::regression_metrics(exact.forward(split.test.inputs), split.test.targets));
    }
    if (!std::isfinite(training_metrics.root_mean_squared_error)) {
        std::cout << (options.standardize
                          ? "\n  Diverged: the learning rate is too large for this loss surface "
                            "(on standardized inputs it must stay below about 0.5).\n"
                          : "\n  Diverged: the loss overflowed. Inputs with large values "
                            "(population is in the thousands) need a tiny learning rate; "
                            "standardizing (drop --no-standardize) fixes it.\n");
        return;
    }

    std::cout << std::format("\n  {:<24} {:>14}   {}\n", "feature", "per std. dev.",
                             "per unit of the feature");
    for (Index i = 0; i < dataset.features(); ++i) {
        const auto& feature = data::california_housing_features[i];
        std::cout << std::format("  {:<24} {:>14}   {:>9} per {}  (std. dev. {:.4g})\n",
                                 feature.name, dollars(fitted.standardized_layer.weight().value[i]),
                                 dollars(fitted.layer.weight().value[i]), feature.unit,
                                 fitted.standardization.standard_deviation[i]);
    }
    std::cout << std::format("  {:<24} {:>14}   {:>9}\n", "bias",
                             dollars(fitted.standardized_layer.bias().value[0]),
                             dollars(fitted.layer.bias().value[0]));

    if (!options.output.empty()) {
        models::save_dense(options.output, fitted.layer);
        std::cout << std::format("\nSaved model (raw inputs, value in $100,000) to {}\n",
                                 options.output);
    }
}

} // namespace

void register_housing_commands(CLI::App& train) {
    auto options = std::make_shared<TrainOptions>();
    auto* command = train.add_subcommand(
        "housing", "Predict California district house prices with linear regression");
    command
        ->add_option("--data", options->data,
                     "cal_housing.data (bash scripts/download_california_housing.sh)")
        ->capture_default_str();
    command
        ->add_option("--solver", options->solver,
                     "gradient: gradient descent; normal: exact normal equation")
        ->check(CLI::IsMember({"normal", "gradient"}))
        ->capture_default_str();
    command->add_flag("--standardize,!--no-standardize", options->standardize,
                      "Train on standardized inputs (default) or on the raw ones");
    command
        ->add_option("--test-fraction", options->test_fraction,
                     "Share of districts held out for testing")
        ->check(CLI::Range(0.01F, 0.99F))
        ->capture_default_str();
    command
        ->add_option("--l2", options->training.l2_regularization,
                     "L2 regularization strength (ridge, weight decay)")
        ->check(CLI::NonNegativeNumber)
        ->capture_default_str();
    command->add_option("--epochs", options->training.epochs, "Epochs for --solver gradient")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    command
        ->add_option("--learning-rate,--lr", options->training.learning_rate,
                     "Learning rate for --solver gradient")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    command->add_option("--seed", options->seed, "Random seed of the split")->capture_default_str();
    command->add_option("--log-every", options->log_every, "Print progress every N epochs")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    command->add_option("-o,--output", options->output,
                        "Save the model as a dense .safetensors checkpoint (use `predict dense`)");
    command->callback([options] { run_train(*options); });
}

} // namespace dl::cli
