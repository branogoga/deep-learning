#include "commands/polynomial.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "commands/polynomial_figures.hpp"
#include "dl/core/random_number_generator.hpp"
#include "dl/data/polynomial_features.hpp"
#include "dl/data/synthetic.hpp"
#include "dl/models/polynomial_regression.hpp"
#include "dl/plot/svg_plot.hpp"

namespace dl::cli {

namespace {

struct TrainOptions {
    std::vector<Index> degrees{0, 1, 3, 9};
    std::string basis{"power"};
    std::string solver{"normal"};
    Index samples{10};
    Index test_samples{100};
    Scalar noise_standard_deviation{0.3F};
    models::TrainingConfiguration training{.epochs = 2000, .learning_rate = 0.1F};
    std::uint64_t seed{42};
    std::string svg;
};

void run_train(const TrainOptions& options) {
    const data::PolynomialBasis basis = data::parse_polynomial_basis(options.basis);
    const models::Solver solver = models::parse_solver(options.solver);

    // Bishop's setup: evenly spaced training points, random test points, same noise.
    RandomNumberGenerator random_number_generator{options.seed};
    const data::Dataset training = data::make_sine(
        options.samples,
        {.noise_standard_deviation = options.noise_standard_deviation, .evenly_spaced = true},
        random_number_generator);
    const data::Dataset test = data::make_sine(
        options.test_samples, {.noise_standard_deviation = options.noise_standard_deviation},
        random_number_generator);

    std::cout << std::format(
        "Polynomial fit of sin(2 pi x) + N(0, {}^2): {} training points (evenly spaced in [0, 1]), "
        "{} test points, seed {}\n"
        "basis {}, solver {}, L2 regularization {}{}\n\n"
        " degree   training RMS   test RMS   largest |weight|\n",
        options.noise_standard_deviation, options.samples, options.test_samples, options.seed,
        options.basis, options.solver, options.training.l2_regularization,
        solver == models::Solver::gradient_descent
            ? std::format(", {} epochs, learning rate {}", options.training.epochs,
                          options.training.learning_rate)
            : "");

    std::vector<models::PolynomialModel> fits;
    for (const Index degree : options.degrees) {
        const models::PolynomialModel model = models::fit_polynomial(
            training, {.basis = basis, .degree = degree, .input_min = 0, .input_max = 1}, solver,
            options.training);
        Scalar largest_weight = 0;
        for (const Scalar weight : model.layer.weight().value.data()) {
            largest_weight = std::max(largest_weight, std::abs(weight));
        }
        std::cout << std::format(" {:>6}   {:>12.4f}   {:>8.4f}   {:>16.4g}\n", degree,
                                 models::root_mean_squared_error(model, training),
                                 models::root_mean_squared_error(model, test), largest_weight);
        fits.push_back(model);
    }

    if (!options.svg.empty()) {
        plot::save_svg(options.svg, polynomial_fit_figure(
                                        training, fits,
                                        std::format("Polynomial fits, {} basis", options.basis)));
        std::cout << std::format("\nSaved plot to {}\n", options.svg);
    }
}

} // namespace

void register_polynomial_commands(CLI::App& train) {
    auto options = std::make_shared<TrainOptions>();
    auto* command = train.add_subcommand(
        "polynomial",
        "Fit polynomials of several degrees to noisy samples of sin(2 pi x) (Bishop's example)");
    command->add_option("--degrees", options->degrees, "Polynomial degrees to fit, e.g. 0,1,3,9")
        ->delimiter(',')
        ->capture_default_str();
    command->add_option("--basis", options->basis, "Polynomial features")
        ->check(CLI::IsMember({"power", "legendre", "chebyshev"}))
        ->capture_default_str();
    command
        ->add_option("--solver", options->solver,
                     "normal: exact normal equation; gradient: gradient descent")
        ->check(CLI::IsMember({"normal", "gradient"}))
        ->capture_default_str();
    command->add_option("--samples", options->samples, "Number of training points")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    command->add_option("--test-samples", options->test_samples, "Number of test points")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    command
        ->add_option("--noise", options->noise_standard_deviation,
                     "Standard deviation of Gaussian noise on the targets")
        ->check(CLI::NonNegativeNumber)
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
    command->add_option("--seed", options->seed, "Random seed")->capture_default_str();
    command->add_option("--svg", options->svg,
                        "Also plot the training points, sin(2 pi x) and every fit to an SVG file");
    command->callback([options] { run_train(*options); });
}

} // namespace dl::cli
