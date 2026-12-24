#include "commands/logistic_figures.hpp"

#include <cmath>
#include <format>
#include <string>
#include <vector>

#include "commands/figures.hpp"
#include "dl/core/random_number_generator.hpp"
#include "dl/data/logic_gates.hpp"
#include "dl/models/logistic_regression.hpp"
#include "dl/neural-network/sigmoid.hpp"
#include "dl/plot/svg_plot.hpp"

namespace dl::cli {

namespace {

/// n + 1 evenly spaced values from first to last.
std::vector<double> evenly_spaced(double first, double last, int n) {
    std::vector<double> values;
    for (int i = 0; i <= n; ++i) {
        values.push_back(first + (last - first) * i / n);
    }
    return values;
}

/// The truth table's rows of one class, as points.
plot::Series class_points(const data::Dataset& dataset, Scalar target, const char* color) {
    plot::Series series{.label = std::format("target {}", target),
                        .style = plot::SeriesStyle::points,
                        .color = color};
    for (Index row = 0; row < dataset.size(); ++row) {
        if (dataset.targets(row, 0) == target) {
            series.x.push_back(dataset.inputs(row, 0));
            series.y.push_back(dataset.inputs(row, 1));
        }
    }
    return series;
}

/// The line z = 0 of a two-input layer across x1 in [first, last] (w2 must not be 0).
plot::Series boundary_line(const neural_network::Dense& layer, double first, double last,
                           std::string label, const char* color) {
    const double w1 = layer.weight().value(0, 0);
    const double w2 = layer.weight().value(0, 1);
    const double b = layer.bias().value[0];
    const auto x2 = [&](double x1) { return -(b + w1 * x1) / w2; };
    return {.label = std::move(label),
            .x = {first, last},
            .y = {x2(first), x2(last)},
            .style = plot::SeriesStyle::dashed_line,
            .color = color};
}

} // namespace

void generate_logistic_figures(const std::filesystem::path& directory, std::uint64_t seed) {
    // 0. The loss of one row as a function of p, for both targets, against squared error.
    {
        const std::vector<double> p = evenly_spaced(0.005, 0.995, 198);
        std::vector<double> target_one;
        std::vector<double> target_zero;
        std::vector<double> squared_error;
        for (const double probability : p) {
            target_one.push_back(-std::log(probability));
            target_zero.push_back(-std::log(1 - probability));
            squared_error.push_back((1 - probability) * (1 - probability));
        }
        save_figure(directory, "binary_cross_entropy.svg",
                    {.title = "Loss of one row",
                     .x_axis = {.label = "p, the predicted probability of 1", .min = 0, .max = 1},
                     .y_axis = {.label = "loss", .min = 0, .max = 5},
                     .series = {{.label = "cross-entropy, target 1: -ln p",
                                 .x = p,
                                 .y = target_one,
                                 .color = plot::colors::series[0]},
                                {.label = "cross-entropy, target 0: -ln(1 - p)",
                                 .x = p,
                                 .y = target_zero,
                                 .color = plot::colors::series[1]},
                                {.label = "squared error, target 1: (1 - p)^2",
                                 .x = p,
                                 .y = squared_error,
                                 .style = plot::SeriesStyle::dashed_line,
                                 .color = plot::colors::series[2]}}});
    }

    // 1. The sigmoid and its derivative.
    {
        const std::vector<double> z = evenly_spaced(-8, 8, 160);
        std::vector<double> value;
        std::vector<double> slope;
        for (const double point : z) {
            value.push_back(neural_network::sigmoid(static_cast<Scalar>(point)));
            slope.push_back(neural_network::sigmoid_derivative(static_cast<Scalar>(point)));
        }
        save_figure(
            directory, "sigmoid.svg",
            {.title = "The sigmoid and its derivative",
             .x_axis = {.label = "z", .min = -8, .max = 8},
             .y_axis = {.label = "value", .min = 0, .max = 1},
             .series = {
                 {.label = "sigmoid(z)", .x = z, .y = value, .color = plot::colors::series[0]},
                 {.label = "sigmoid'(z) = sigmoid(z) (1 - sigmoid(z))",
                  .x = z,
                  .y = slope,
                  .color = plot::colors::series[1]}}});
    }

    // 2. How hard each loss pushes a sample whose target is 1: |dL/dz| against z.
    {
        const std::vector<double> z = evenly_spaced(-8, 8, 160);
        std::vector<double> cross_entropy;
        std::vector<double> squared_error;
        for (const double point : z) {
            const double p = neural_network::sigmoid(static_cast<Scalar>(point));
            cross_entropy.push_back(1 - p);                     // |p - t|
            squared_error.push_back(2 * (1 - p) * p * (1 - p)); // |2 (p - t) p (1 - p)|
        }
        save_figure(directory, "logistic_gradient_by_loss.svg",
                    {.title = "Gradient for a sample with target 1",
                     .x_axis = {.label = "z (confidently wrong on the left)", .min = -8, .max = 8},
                     .y_axis = {.label = "|dL/dz| for this sample", .min = 0, .max = 1},
                     .series = {{.label = "cross-entropy: 1 - p",
                                 .x = z,
                                 .y = cross_entropy,
                                 .color = plot::colors::series[0]},
                                {.label = "squared error: 2 (1 - p) p (1 - p)",
                                 .x = z,
                                 .y = squared_error,
                                 .color = plot::colors::series[1]}}});
    }

    const data::Dataset and_table = data::make_logic_gate(data::LogicGate::and_gate);

    // 3. AND's decision boundary while it trains, from the same start as `train logistic`.
    {
        RandomNumberGenerator random_number_generator{seed};
        neural_network::Dense layer = neural_network::Dense::random(2, 1, random_number_generator);
        plot::Figure figure{.title = "AND: the boundary p = 0.5 during training",
                            .x_axis = {.label = "x1", .min = -0.5, .max = 2},
                            .y_axis = {.label = "x2", .min = -0.5, .max = 2}};
        const std::vector<std::pair<Index, const char*>> snapshots{{10, plot::colors::series[2]},
                                                                   {30, plot::colors::series[3]},
                                                                   {1000, plot::colors::series[4]}};
        Index trained = 0;
        for (const auto& [epochs, color] : snapshots) {
            models::train_logistic_regression(layer, and_table,
                                              {.epochs = epochs - trained, .learning_rate = 1.0F});
            trained = epochs;
            figure.series.push_back(
                boundary_line(layer, -0.5, 2, std::format("after {} epochs", epochs), color));
        }
        figure.series.push_back(class_points(and_table, 0, plot::colors::series[0]));
        figure.series.push_back(class_points(and_table, 1, plot::colors::series[1]));
        save_figure(directory, "logistic_and_boundary.svg", figure);
    }

    // 4. A confidently wrong start: the probability of row (1, 1), whose target is 1.
    {
        plot::Figure figure{
            .title = "AND from a wrong start: p for x = (1, 1), target 1",
            .x_axis = {.label = "epoch", .min = 0, .max = 1000},
            .y_axis = {
                .label = "probability (logarithmic)", .min = 1e-6, .max = 1, .logarithmic = true}};
        const std::vector<std::pair<models::ClassificationLoss, const char*>> losses{
            {models::ClassificationLoss::cross_entropy, plot::colors::series[0]},
            {models::ClassificationLoss::squared_error, plot::colors::series[1]}};
        const Tensor corner({1, 2}, {1.0F, 1.0F});
        for (const auto& [loss, color] : losses) {
            neural_network::Dense layer(Tensor({1, 2}, {-6.0F, -6.0F}), Tensor({1}, {9.0F}));
            plot::Series series{.label = std::string{models::classification_loss_name(loss)},
                                .color = color};
            series.x.push_back(0);
            series.y.push_back(models::predict_probabilities(layer, corner)[0]);
            for (Index epoch = 1; epoch <= 1000; epoch += 5) {
                models::train_logistic_regression(layer, and_table,
                                                  {.epochs = 5, .learning_rate = 1.0F}, loss);
                series.x.push_back(static_cast<double>(epoch + 4));
                series.y.push_back(models::predict_probabilities(layer, corner)[0]);
            }
            figure.series.push_back(std::move(series));
        }
        save_figure(directory, "logistic_wrong_start.svg", figure);
    }
}

} // namespace dl::cli
