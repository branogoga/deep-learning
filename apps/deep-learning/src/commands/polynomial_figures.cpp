#include "commands/polynomial_figures.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <numbers>

#include "dl/core/random_number_generator.hpp"
#include "dl/data/polynomial_features.hpp"
#include "dl/data/synthetic.hpp"

namespace dl::cli {

namespace {

constexpr Index kCurvePoints = 241;

std::vector<double> grid(double low, double high, Index points = kCurvePoints) {
    std::vector<double> values(points);
    for (Index i = 0; i < points; ++i) {
        values[i] = low + (high - low) * static_cast<double>(i) / static_cast<double>(points - 1);
    }
    return values;
}

std::vector<double> column(const Tensor& tensor) {
    return {tensor.data().begin(), tensor.data().end()};
}

plot::Series predictions(const models::PolynomialModel& model, const std::string& label,
                         const char* color) {
    const std::vector<double> xs = grid(0, 1);
    Tensor inputs({xs.size(), 1});
    for (Index i = 0; i < xs.size(); ++i) {
        inputs[i] = static_cast<Scalar>(xs[i]);
    }
    return {.label = label, .x = xs, .y = column(model.predict(inputs)), .color = color};
}

plot::Series true_sine() {
    plot::Series series{.label = "sin(2πx)",
                        .x = grid(0, 1),
                        .style = plot::SeriesStyle::dashed_line,
                        .color = plot::colors::text_secondary};
    for (const double x : series.x) {
        series.y.push_back(std::sin(2 * std::numbers::pi * x));
    }
    return series;
}

plot::Series points(const data::Dataset& data) {
    return {.label = "training points",
            .x = column(data.inputs),
            .y = column(data.targets),
            .style = plot::SeriesStyle::points,
            .color = plot::colors::text_primary};
}

/// Bishop's training and test sets, drawn exactly as `train polynomial` draws them.
struct SineData {
    data::Dataset training;
    data::Dataset test;
};

SineData sine_data(Index samples, std::uint64_t seed) {
    RandomNumberGenerator random_number_generator{seed};
    data::Dataset training =
        data::make_sine(samples, {.noise_standard_deviation = 0.3F, .evenly_spaced = true},
                        random_number_generator);
    data::Dataset test =
        data::make_sine(100, {.noise_standard_deviation = 0.3F}, random_number_generator);
    return {std::move(training), std::move(test)};
}

models::PolynomialModel fit(const data::Dataset& training, Index degree, Scalar l2 = 0,
                            data::PolynomialBasis basis = data::PolynomialBasis::power) {
    return models::fit_polynomial(
        training, {.basis = basis, .degree = degree, .input_min = 0, .input_max = 1},
        models::Solver::normal_equation, {.l2_regularization = l2});
}

void save(const std::filesystem::path& directory, const std::string& name,
          const plot::Figure& figure) {
    const std::filesystem::path path = directory / name;
    plot::save_svg(path, figure);
    std::cout << std::format("  {}\n", path.string());
}

plot::Figure basis_figure(data::PolynomialBasis basis, const std::string& title) {
    constexpr Index degree = 5;
    plot::Figure figure{.title = title,
                        .x_axis = {.label = "u", .min = -1, .max = 1},
                        .y_axis = {.label = "value", .min = -1.25, .max = 1.25},
                        .width = 400,
                        .height = 320};
    const std::vector<double> us = grid(-1, 1);
    for (Index n = 0; n <= degree; ++n) {
        plot::Series series{
            .label = std::format("n = {}", n), .x = us, .color = plot::colors::series[n]};
        for (const double u : us) {
            series.y.push_back(data::basis_values(basis, degree, u)[n]);
        }
        figure.series.push_back(std::move(series));
    }
    return figure;
}

void generate(const std::filesystem::path& directory, std::uint64_t seed) {
    std::filesystem::create_directories(directory);
    std::cout << std::format("Writing figures (seed {}):\n", seed);
    const SineData bishop = sine_data(10, seed);

    // 1. Fits of degree 0, 1, 3 and 9 to the same ten points.
    for (const Index degree : {0U, 1U, 3U, 9U}) {
        plot::Figure figure = polynomial_fit_figure(bishop.training, {fit(bishop.training, degree)},
                                                    std::format("Degree M = {}", degree));
        figure.width = 400;
        figure.height = 300;
        save(directory, std::format("polynomial_fit_degree_{}.svg", degree), figure);
    }

    // 2. Training and test error against the degree.
    plot::Series training_error{.label = "training", .color = plot::colors::series[0]};
    plot::Series test_error{.label = "test", .color = plot::colors::series[1]};
    for (Index degree = 0; degree <= 9; ++degree) {
        const models::PolynomialModel model = fit(bishop.training, degree);
        training_error.x.push_back(static_cast<double>(degree));
        training_error.y.push_back(models::root_mean_squared_error(model, bishop.training));
        test_error.x.push_back(static_cast<double>(degree));
        test_error.y.push_back(models::root_mean_squared_error(model, bishop.test));
    }
    plot::Series training_markers = training_error;
    training_markers.label.clear();
    training_markers.style = plot::SeriesStyle::points;
    plot::Series test_markers = test_error;
    test_markers.label.clear();
    test_markers.style = plot::SeriesStyle::points;
    save(directory, "polynomial_errors.svg",
         {.title = "Root mean squared error, 10 training points",
          .x_axis = {.label = "degree M", .min = 0, .max = 9},
          .y_axis = {.label = "RMS error", .min = 0, .max = 1.5},
          .series = {training_error, test_error, training_markers, test_markers}});

    // 3. Degree 9 with more data.
    for (const Index samples : {15U, 100U}) {
        const SineData more = sine_data(samples, seed);
        plot::Figure figure = polynomial_fit_figure(more.training, {fit(more.training, 9)},
                                                    std::format("Degree 9, N = {}", samples));
        figure.width = 400;
        figure.height = 300;
        save(directory, std::format("polynomial_more_data_{}.svg", samples), figure);
    }

    // 4. Degree 9 on ten points with L2 regularization of growing strength.
    std::vector<std::pair<std::string, models::PolynomialModel>> regularized;
    for (const Scalar l2 : {0.0F, 1e-4F, 1e-1F}) {
        regularized.emplace_back(std::format("λ = {:g}", l2), fit(bishop.training, 9, l2));
    }
    save(directory, "polynomial_regularization.svg",
         polynomial_fit_figure(bishop.training, regularized, "Degree 9 with L2 regularization"));

    // 5. The three bases.
    save(directory, "basis_power.svg", basis_figure(data::PolynomialBasis::power, "Powers uⁿ"));
    save(directory, "basis_legendre.svg",
         basis_figure(data::PolynomialBasis::legendre, "Legendre Pₙ(u)"));
    save(directory, "basis_chebyshev.svg",
         basis_figure(data::PolynomialBasis::chebyshev, "Chebyshev Tₙ(u)"));

    // 6. Gradient descent with each basis: how far the training error is above its minimum.
    const SineData dense = sine_data(100, seed);
    constexpr Index degree = 9;
    constexpr Index epochs = 5000;
    plot::Figure convergence{
        .title = "Gradient descent, degree 9, 100 points, learning rate 0.2",
        .x_axis = {.label = "epoch", .min = 0, .max = static_cast<double>(epochs)},
        // Below about 1e-7 the difference is float rounding noise, so the axis stops at 1e-6.
        .y_axis = {
            .label = "training MSE above its minimum", .min = 1e-6, .max = 1, .logarithmic = true}};
    std::size_t slot = 0;
    for (const data::PolynomialBasis basis :
         {data::PolynomialBasis::power, data::PolynomialBasis::legendre,
          data::PolynomialBasis::chebyshev}) {
        const models::PolynomialModel best = fit(dense.training, degree, 0, basis);
        const double minimum = std::pow(models::root_mean_squared_error(best, dense.training), 2);
        plot::Series series{.label = std::string{data::basis_name(basis)},
                            .color = plot::colors::series[slot++]};
        (void)models::fit_polynomial(
            dense.training, {.basis = basis, .degree = degree, .input_min = 0, .input_max = 1},
            models::Solver::gradient_descent, {.epochs = epochs, .learning_rate = 0.2F},
            [&](const models::EpochReport& report) {
                if (report.epoch > 100 && report.epoch % 10 != 0) {
                    return; // every epoch while the curves fall fast, then every 10th
                }
                series.x.push_back(static_cast<double>(report.epoch));
                series.y.push_back(static_cast<double>(report.loss) - minimum);
            });
        convergence.series.push_back(std::move(series));
    }
    save(directory, "gradient_descent_by_basis.svg", convergence);
}

} // namespace

plot::Figure polynomial_fit_figure(const data::Dataset& training,
                                   const std::vector<models::PolynomialModel>& fits,
                                   std::string title) {
    std::vector<std::pair<std::string, models::PolynomialModel>> labeled;
    for (const models::PolynomialModel& model : fits) {
        labeled.emplace_back(std::format("degree {}", model.features.degree), model);
    }
    return polynomial_fit_figure(training, labeled, std::move(title));
}

plot::Figure
polynomial_fit_figure(const data::Dataset& training,
                      const std::vector<std::pair<std::string, models::PolynomialModel>>& fits,
                      std::string title) {
    plot::Figure figure{.title = std::move(title),
                        .x_axis = {.label = "x", .min = 0, .max = 1},
                        .y_axis = {.label = "t", .min = -1.5, .max = 1.5}};
    figure.series.push_back(true_sine());
    for (std::size_t i = 0; i < fits.size(); ++i) {
        figure.series.push_back(predictions(fits[i].second, fits[i].first,
                                            plot::colors::series[i % plot::colors::series.size()]));
    }
    figure.series.push_back(points(training));
    return figure;
}

void register_figures_command(CLI::App& app) {
    struct Options {
        std::string output_directory{"docs/images"};
        std::uint64_t seed{42};
    };
    auto options = std::make_shared<Options>();
    auto* command = app.add_subcommand("figures", "Regenerate the SVG figures of the README");
    command
        ->add_option("-o,--output-directory", options->output_directory,
                     "Directory for the SVG files")
        ->capture_default_str();
    command->add_option("--seed", options->seed, "Random seed")->capture_default_str();
    command->callback([options] { generate(options->output_directory, options->seed); });
}

} // namespace dl::cli
