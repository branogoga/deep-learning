#include "commands/separability.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "commands/figures.hpp"
#include "dl/core/random_number_generator.hpp"
#include "dl/data/logic_gates.hpp"
#include "dl/data/shapes.hpp"
#include "dl/data/split.hpp"
#include "dl/data/standardization.hpp"
#include "dl/models/logistic_regression.hpp"
#include "dl/neural-network/dense.hpp"
#include "dl/plot/svg_plot.hpp"

namespace dl::cli {

namespace {

std::string percent(Scalar fraction) {
    return std::format("{:.1f}%", 100.0F * fraction);
}

/// "z = 4.1000*x1 - 2.0000*h2 + 1.0000" with the given input names.
std::string linear(const neural_network::Dense& layer, const std::vector<std::string>& names) {
    std::string text = "z =";
    for (Index i = 0; i < names.size(); ++i) {
        const Scalar weight = layer.weight().value(0, i);
        text += std::format(" {}{:.4f}*{}",
                            i == 0 ? (weight < 0 ? "-" : "") : (weight < 0 ? "- " : "+ "),
                            std::abs(weight), names[i]);
    }
    const Scalar bias = layer.bias().value[0];
    return text + std::format(" {} {:.4f}", bias < 0 ? "-" : "+", std::abs(bias));
}

/// The probability that a model gives each cell of a grid over [x_min, x_max] x [y_min, y_max],
/// as a heatmap (darker for a higher probability of 1).
plot::Heatmap probability_map(const auto& probability_of, double x_min, double x_max, double y_min,
                              double y_max) {
    constexpr std::size_t cells = 80;
    plot::Heatmap heatmap{.columns = cells,
                          .rows = cells,
                          .values = std::vector<double>(cells * cells),
                          .x_min = x_min,
                          .x_max = x_max,
                          .y_min = y_min,
                          .y_max = y_max,
                          .value_min = 0.0,
                          .value_max = 1.0};
    for (std::size_t row = 0; row < cells; ++row) {
        for (std::size_t column = 0; column < cells; ++column) {
            const double x = x_min + (static_cast<double>(column) + 0.5) * (x_max - x_min) / cells;
            const double y = y_min + (static_cast<double>(row) + 0.5) * (y_max - y_min) / cells;
            heatmap.values[row * cells + column] = probability_of(x, y);
        }
    }
    return heatmap;
}

/// The axes exactly as wide as the heatmap, so that it fills the plot.
void fit_axes_to_heatmap(plot::Figure& figure) {
    figure.x_axis.min = figure.heatmap->x_min;
    figure.x_axis.max = figure.heatmap->x_max;
    figure.y_axis.min = figure.heatmap->y_min;
    figure.y_axis.max = figure.heatmap->y_max;
}

/// The points of both classes as two scatter series (columns 0 and 1 of `inputs`).
std::vector<plot::Series> class_points(const Tensor& inputs, const Tensor& targets) {
    plot::Series ones{
        .label = "output 1", .style = plot::SeriesStyle::points, .color = plot::colors::series[1]};
    plot::Series zeros{
        .label = "output 0", .style = plot::SeriesStyle::points, .color = plot::colors::series[2]};
    for (Index row = 0; row < inputs.dim(0); ++row) {
        plot::Series& series = targets(row, 0) >= 0.5F ? ones : zeros;
        series.x.push_back(inputs(row, 0));
        series.y.push_back(inputs(row, 1));
    }
    return {ones, zeros};
}

// ---- XOR -------------------------------------------------------------------------------------

struct XorOptions {
    std::string features{"plain"};
    models::TrainingConfiguration training{.epochs = 2000, .learning_rate = 1.0F};
    std::string figures_directory;
};

/// x1, x2 and their product.
Tensor with_product(const Tensor& inputs) {
    Tensor result({inputs.dim(0), 3});
    for (Index row = 0; row < inputs.dim(0); ++row) {
        result(row, 0) = inputs(row, 0);
        result(row, 1) = inputs(row, 1);
        result(row, 2) = inputs(row, 0) * inputs(row, 1);
    }
    return result;
}

void train_xor(const XorOptions& options) {
    const data::Dataset table = data::make_logic_gate(data::LogicGate::xor_gate);
    const models::TrainingConfiguration& training = options.training;
    std::vector<neural_network::Dense> hidden; // the gates, for --features gates
    const auto features_of = [&](const Tensor& inputs) {
        if (options.features == "product") {
            return with_product(inputs);
        }
        if (options.features == "gates") {
            Tensor result({inputs.dim(0), hidden.size()});
            for (Index neuron = 0; neuron < hidden.size(); ++neuron) {
                const Tensor p = models::predict_probabilities(hidden[neuron], inputs);
                for (Index row = 0; row < inputs.dim(0); ++row) {
                    result(row, neuron) = p(row, 0);
                }
            }
            return result;
        }
        return inputs;
    };

    std::vector<std::string> names{"x1", "x2"};
    std::cout << "XOR: output 1 when exactly one input is 1\n";
    if (options.features == "product") {
        names.emplace_back("x1x2");
        std::cout << "  inputs: x1, x2 and their product x1x2\n";
    } else if (options.features == "gates") {
        names = {"h1", "h2"};
        std::cout << std::format("  a hidden layer of two neurons, each trained for {} epochs on "
                                 "its own truth table:\n",
                                 training.epochs);
        for (const auto& [gate, name] : {std::pair{data::LogicGate::or_gate, "h1 = OR  "},
                                         std::pair{data::LogicGate::nand_gate, "h2 = NAND"}}) {
            neural_network::Dense neuron(2, 1);
            models::train_logistic_regression(neuron, data::make_logic_gate(gate), training);
            std::cout << std::format("    {}: {}\n", name, linear(neuron, {"x1", "x2"}));
            hidden.push_back(std::move(neuron));
        }
        std::cout << "  the output neuron sees only h1 and h2, the probabilities of those two\n";
    } else {
        std::cout << "  inputs: x1, x2\n";
    }

    const data::Dataset dataset{.inputs = features_of(table.inputs), .targets = table.targets};
    neural_network::Dense output(dataset.features(), 1);
    models::train_logistic_regression(output, dataset, training);
    const Tensor p = models::predict_probabilities(output, dataset.inputs);
    std::cout << std::format("Learned in {} epochs (learning rate {}): {}\n", training.epochs,
                             training.learning_rate, linear(output, names));
    std::cout << std::format("  cross-entropy {:.6f}, accuracy {}\n",
                             models::evaluate_logistic_regression(output, dataset),
                             percent(models::classification_accuracy(p, dataset.targets)));
    std::string header = "  x1  x2";
    if (options.features == "product") {
        header += "  x1x2";
    } else if (options.features == "gates") {
        header += "      h1      h2";
    }
    std::cout << header << "  target  probability  output\n";
    for (Index row = 0; row < 4; ++row) {
        std::string line =
            std::format("  {:>2.0f}  {:>2.0f}", table.inputs(row, 0), table.inputs(row, 1));
        if (options.features == "product") {
            line += std::format("  {:>4.0f}", dataset.inputs(row, 2));
        } else if (options.features == "gates") {
            line += std::format("  {:.4f}  {:.4f}", dataset.inputs(row, 0), dataset.inputs(row, 1));
        }
        const bool predicted = p(row, 0) >= 0.5F;
        line += std::format("  {:>6.0f}  {:>11.4f}  {:>6}{}", table.targets(row, 0), p(row, 0),
                            predicted ? 1 : 0,
                            predicted == (table.targets(row, 0) >= 0.5F) ? "" : "  wrong");
        std::cout << line << '\n';
    }

    if (options.figures_directory.empty() || options.features == "plain") {
        return;
    }
    const auto probability_of = [&](double x, double y) {
        const Tensor point({1, 2}, {static_cast<Scalar>(x), static_cast<Scalar>(y)});
        return static_cast<double>(models::predict_probabilities(output, features_of(point))[0]);
    };
    plot::Figure figure;
    figure.x_axis = {.label = "x1"};
    figure.y_axis = {.label = "x2"};
    figure.heatmap = probability_map(probability_of, -0.5, 1.5, -0.5, 1.5);
    fit_axes_to_heatmap(figure);
    figure.series = class_points(table.inputs, table.targets);
    figure.width = 460;
    figure.height = 420;
    if (options.features == "product") {
        figure.title = "XOR with the input x1x2";
        save_figure(options.figures_directory, "xor_product.svg", figure);
        return;
    }
    figure.title = "XOR from OR and NAND";
    save_figure(options.figures_directory, "xor_gates_inputs.svg", figure);

    // The same four rows as the output neuron sees them: in the plane of h1 and h2.
    plot::Figure hidden_figure;
    hidden_figure.title = "The four rows in the hidden layer's outputs";
    hidden_figure.x_axis = {.label = "h1 = OR(x1, x2)"};
    hidden_figure.y_axis = {.label = "h2 = NAND(x1, x2)"};
    hidden_figure.heatmap = probability_map(
        [&](double h1, double h2) {
            const Tensor point({1, 2}, {static_cast<Scalar>(h1), static_cast<Scalar>(h2)});
            return static_cast<double>(models::predict_probabilities(output, point)[0]);
        },
        -0.25, 1.25, -0.25, 1.25);
    fit_axes_to_heatmap(hidden_figure);
    hidden_figure.series = class_points(dataset.inputs, dataset.targets);
    hidden_figure.width = 460;
    hidden_figure.height = 420;
    save_figure(options.figures_directory, "xor_gates_hidden.svg", hidden_figure);
}

// ---- Shapes ----------------------------------------------------------------------------------

struct ShapesOptions {
    std::string shape{"ring"};
    std::string features{"plain"};
    Index samples{1000};
    Scalar noise{0.1F};
    Scalar test_fraction{0.5F};
    Index epochs{2000};
    std::uint64_t seed{42};
    std::string figures_directory;
};

void train_shapes(const ShapesOptions& options) {
    RandomNumberGenerator random_number_generator{options.seed};
    const data::Shape shape = data::parse_shape(options.shape);
    const data::Dataset dataset =
        data::make_shape(shape, options.samples, options.noise, random_number_generator);
    const data::DatasetSplit split =
        data::split_dataset(dataset, options.test_fraction, random_number_generator);
    const bool quadratic = options.features == "quadratic";
    const auto features_of = [&](const Tensor& inputs) {
        return quadratic ? data::quadratic_features(inputs) : inputs;
    };
    const Tensor training_raw = features_of(split.training.inputs);
    const data::Standardization standardization = data::fit_standardization(training_raw);
    const data::Dataset training{.inputs = data::standardize(training_raw, standardization),
                                 .targets = split.training.targets};
    const data::Dataset test{.inputs =
                                 data::standardize(features_of(split.test.inputs), standardization),
                             .targets = split.test.targets};

    std::cout << std::format("{}: {} points, noise {}, seed {}\n",
                             shape == data::Shape::ring ? "A disc (output 1) inside a ring"
                                                        : "Two half-moons",
                             options.samples, options.noise, options.seed);
    const auto ones_in = [](const data::Dataset& data) {
        return static_cast<Index>(std::ranges::count(data.targets.data(), 1.0F));
    };
    std::cout << std::format("  {} for training ({} of them output 1), {} for test ({})\n",
                             training.size(), ones_in(training), test.size(), ones_in(test));
    const std::vector<std::string> names =
        quadratic ? std::vector<std::string>{"x1", "x2", "x1^2", "x1x2", "x2^2"}
                  : std::vector<std::string>{"x1", "x2"};
    std::string list;
    for (const std::string& name : names) {
        list += (list.empty() ? "" : ", ") + name;
    }
    const double eigenvalue = models::largest_input_eigenvalue(training.inputs);
    const auto learning_rate = static_cast<Scalar>(4.0 / eigenvalue);
    std::cout << std::format("  inputs: {}, standardized; learning rate {:.4f} (4 / largest "
                             "eigenvalue), {} epochs\n",
                             list, learning_rate, options.epochs);

    neural_network::Dense layer(training.features(), 1);
    models::train_logistic_regression(
        layer, training, {.epochs = options.epochs, .learning_rate = learning_rate},
        models::ClassificationLoss::cross_entropy, [&](const models::EpochReport& report) {
            if (report.epoch == 1 || report.epoch % 500 == 0) {
                std::cout << std::format("  epoch {:>5}  loss {:.6f}  training accuracy {:>6}\n",
                                         report.epoch, report.loss,
                                         percent(report.accuracy.value_or(0)));
            }
        });
    std::cout << std::format("Learned (standardized inputs): {}\n", linear(layer, names));
    const auto accuracy = [&](const data::Dataset& data) {
        return models::classification_accuracy(models::predict_probabilities(layer, data.inputs),
                                               data.targets);
    };
    std::cout << std::format("  training accuracy {}, test accuracy {}, test cross-entropy "
                             "{:.4f}\n",
                             percent(accuracy(training)), percent(accuracy(test)),
                             models::evaluate_logistic_regression(layer, test));
    // The constant answer: the more common output of the training points, scored on the test.
    const bool more_ones = 2 * ones_in(training) > training.size();
    const Index test_ones = ones_in(test);
    std::cout << std::format(
        "  always answering {} (more common in training): test accuracy {}\n", more_ones ? 1 : 0,
        percent(static_cast<Scalar>(more_ones ? test_ones : test.size() - test_ones) /
                static_cast<Scalar>(test.size())));

    if (options.figures_directory.empty()) {
        return;
    }
    const bool ring = shape == data::Shape::ring;
    const auto probability_of = [&](double x, double y) {
        const Tensor point({1, 2}, {static_cast<Scalar>(x), static_cast<Scalar>(y)});
        return static_cast<double>(models::predict_probabilities(
            layer, data::standardize(features_of(point), standardization))[0]);
    };
    plot::Figure figure;
    figure.title = std::format("{}, {}", ring ? "Disc and ring" : "Two moons",
                               quadratic ? "with the squares and the product" : "x1 and x2 only");
    figure.x_axis = {.label = "x1"};
    figure.y_axis = {.label = "x2"};
    figure.heatmap = ring ? probability_map(probability_of, -3, 3, -3, 3)
                          : probability_map(probability_of, -1.5, 2.5, -1.25, 1.75);
    fit_axes_to_heatmap(figure);
    figure.series = class_points(split.test.inputs, split.test.targets);
    figure.width = 460;
    figure.height = ring ? 440 : 380;
    save_figure(options.figures_directory,
                std::format("shapes_{}_{}.svg", options.shape, options.features), figure);
}

} // namespace

void register_separability_commands(CLI::App& train) {
    auto xor_options = std::make_shared<XorOptions>();
    auto* xor_command =
        train.add_subcommand("xor", "XOR, which one neuron can't learn, and two ways around it");
    xor_command
        ->add_option("--features", xor_options->features,
                     "plain (x1, x2), product (also x1*x2) or gates (a hidden layer of OR and "
                     "NAND)")
        ->check(CLI::IsMember({"plain", "product", "gates"}))
        ->capture_default_str();
    xor_command->add_option("--epochs", xor_options->training.epochs, "Training epochs")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    xor_command
        ->add_option("--learning-rate,--lr", xor_options->training.learning_rate, "Learning rate")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    xor_command->add_option("--figures-directory", xor_options->figures_directory,
                            "Also draw the learned probabilities here");
    xor_command->callback([xor_options] { train_xor(*xor_options); });

    auto shapes_options = std::make_shared<ShapesOptions>();
    auto* shapes_command = train.add_subcommand(
        "shapes", "One neuron on 2D shapes no line separates: a disc in a ring, two moons");
    shapes_command->add_option("--shape", shapes_options->shape, "ring or moons")
        ->check(CLI::IsMember({"ring", "moons"}))
        ->capture_default_str();
    shapes_command
        ->add_option("--features", shapes_options->features,
                     "plain (x1, x2) or quadratic (also x1^2, x1*x2, x2^2)")
        ->check(CLI::IsMember({"plain", "quadratic"}))
        ->capture_default_str();
    shapes_command->add_option("--samples", shapes_options->samples, "Points, half of each class")
        ->check(CLI::Range(Index{4}, Index{1000000}))
        ->capture_default_str();
    shapes_command
        ->add_option("--noise", shapes_options->noise,
                     "Standard deviation of the noise added to each coordinate")
        ->check(CLI::NonNegativeNumber)
        ->capture_default_str();
    shapes_command->add_option("--epochs", shapes_options->epochs, "Training epochs")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    shapes_command->add_option("--seed", shapes_options->seed, "Random seed")
        ->capture_default_str();
    shapes_command->add_option("--figures-directory", shapes_options->figures_directory,
                               "Also draw the learned probabilities here");
    shapes_command->callback([shapes_options] { train_shapes(*shapes_options); });
}

} // namespace dl::cli
