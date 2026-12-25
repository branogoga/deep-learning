#include "commands/clusters.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <iostream>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "commands/figures.hpp"
#include "commands/formatting.hpp"
#include "dl/core/random_number_generator.hpp"
#include "dl/data/clusters.hpp"
#include "dl/data/split.hpp"
#include "dl/data/standardization.hpp"
#include "dl/loss-function/binary_cross_entropy.hpp"
#include "dl/models/dense_regression.hpp"
#include "dl/models/least_squares.hpp"
#include "dl/models/logistic_regression.hpp"
#include "dl/neural-network/dense.hpp"
#include "dl/plot/svg_plot.hpp"

namespace dl::cli {

namespace {

struct TrainOptions {
    Index samples{1000};
    Scalar test_fraction{0.5F};
    data::ClusterSpecification clusters{};
    std::vector<Scalar> center{0, 0};
    Index outliers{0};
    Scalar outlier_distance{20};
    bool standardize{false};
    models::TrainingConfiguration training{.epochs = 1000, .learning_rate = 1.0F};
    std::uint64_t seed{42};
    Index log_every{100};
    std::string output;
};

std::string percent(Scalar fraction) {
    return std::format("{:.1f}%", 100.0F * fraction);
}

/// The angle between the boundary normals (w1, w2) of two layers: how much one boundary is
/// tilted against the other. "-" when either has no direction (all weights zero).
std::string tilt(const neural_network::Dense& first, const neural_network::Dense& second) {
    const double a1 = first.weight().value(0, 0);
    const double a2 = first.weight().value(0, 1);
    const double b1 = second.weight().value(0, 0);
    const double b2 = second.weight().value(0, 1);
    const double norms = std::hypot(a1, a2) * std::hypot(b1, b2);
    if (norms < 1e-12) {
        return "-";
    }
    const double cosine = std::clamp((a1 * b1 + a2 * b2) / norms, -1.0, 1.0);
    return std::format("{:.1f}°", std::acos(cosine) * 180.0 / std::numbers::pi);
}

/// The label most frequent in the dataset (1 on a tie).
Scalar majority_label(const data::Dataset& dataset) {
    Index positives = 0;
    for (const Scalar target : dataset.targets.data()) {
        positives += target >= Scalar{0.5F} ? 1 : 0;
    }
    return 2 * positives >= dataset.size() ? Scalar{1} : Scalar{0};
}

Scalar constant_accuracy(Scalar label, const data::Dataset& dataset) {
    Index correct = 0;
    for (const Scalar target : dataset.targets.data()) {
        correct += (target >= Scalar{0.5F}) == (label >= Scalar{0.5F}) ? 1 : 0;
    }
    return static_cast<Scalar>(correct) / static_cast<Scalar>(dataset.size());
}

void print_row(const char* name, const std::string& cross_entropy, Scalar training_accuracy,
               Scalar test_accuracy, const std::string& tilt_text) {
    std::cout << std::format("  {:<22}{:>10}  {:>17}  {:>13}  {:>17}\n", name, cross_entropy,
                             percent(training_accuracy), percent(test_accuracy), tilt_text);
}

Scalar accuracy_of(const neural_network::Dense& layer, const data::Dataset& dataset) {
    return models::classification_accuracy(models::predict_probabilities(layer, dataset.inputs),
                                           dataset.targets);
}

/// Least squares predicts y = w . x + b for 0/1 targets and calls a point 1 when y >= 0.5.
Scalar least_squares_accuracy(const neural_network::Dense& layer, const data::Dataset& dataset) {
    const Tensor outputs = layer.forward(dataset.inputs);
    Index correct = 0;
    for (Index row = 0; row < dataset.size(); ++row) {
        if ((outputs(row, 0) >= Scalar{0.5F}) == (dataset.targets(row, 0) >= Scalar{0.5F})) {
            ++correct;
        }
    }
    return static_cast<Scalar>(correct) / static_cast<Scalar>(dataset.size());
}

/// Appends `count` points of class 1 near m1 + distance * direction: far out on the correct
/// side, so the best boundary doesn't change.
data::Dataset with_outliers(const data::Dataset& dataset,
                            const data::ClusterSpecification& clusters, Index count,
                            Scalar distance, RandomNumberGenerator& random_number_generator) {
    if (count == 0) {
        return dataset;
    }
    const Index rows = dataset.size() + count;
    data::Dataset result{.inputs = Tensor({rows, 2}), .targets = Tensor({rows, 1})};
    std::ranges::copy(dataset.inputs.data(), result.inputs.data().begin());
    std::ranges::copy(dataset.targets.data(), result.targets.data().begin());
    const auto mean = data::cluster_mean(clusters, 1);
    for (Index row = dataset.size(); row < rows; ++row) {
        for (Index coordinate = 0; coordinate < 2; ++coordinate) {
            result.inputs(row, coordinate) = random_number_generator.normal(
                mean[coordinate] + distance * data::cluster_direction[coordinate],
                Scalar{0.1F} * clusters.spread);
        }
        result.targets(row, 0) = 1;
    }
    return result;
}

/// Points of one class, as a scatter series.
plot::Series class_points(const data::Dataset& dataset, Scalar label, const char* color) {
    plot::Series series{.label = std::format("class {}", label),
                        .style = plot::SeriesStyle::points,
                        .color = color};
    for (Index row = 0; row < dataset.size(); ++row) {
        if (dataset.targets(row, 0) == label) {
            series.x.push_back(dataset.inputs(row, 0));
            series.y.push_back(dataset.inputs(row, 1));
        }
    }
    return series;
}

/// The lines w . x + b = level, for each level, across x1 in [first, last], in one series (a NaN
/// between them breaks the line).
plot::Series level_lines(const neural_network::Dense& layer, std::vector<double> levels,
                         double first, double last, std::string label, const char* color,
                         plot::SeriesStyle style) {
    const double w1 = layer.weight().value(0, 0);
    const double w2 = layer.weight().value(0, 1);
    const double b = layer.bias().value[0];
    plot::Series series{.label = std::move(label), .style = style, .color = color};
    for (const double level : levels) {
        if (!series.x.empty()) {
            series.x.push_back(std::numeric_limits<double>::quiet_NaN());
            series.y.push_back(std::numeric_limits<double>::quiet_NaN());
        }
        for (const double x1 : {first, last}) {
            series.x.push_back(x1);
            series.y.push_back((level - b - w1 * x1) / w2);
        }
    }
    return series;
}

void run_train(TrainOptions options) {
    if (options.center.size() != 2) {
        throw std::invalid_argument("--center needs two values, e.g. 10,10");
    }
    options.clusters.center = {options.center[0], options.center[1]};
    const data::ClusterSpecification& clusters = options.clusters;

    RandomNumberGenerator random_number_generator{options.seed};
    const data::Dataset dataset =
        data::make_gaussian_clusters(options.samples, clusters, random_number_generator);
    data::DatasetSplit split =
        data::split_dataset(dataset, options.test_fraction, random_number_generator);
    split.training = with_outliers(split.training, clusters, options.outliers,
                                   options.outlier_distance, random_number_generator);

    const auto m0 = data::cluster_mean(clusters, 0);
    const auto m1 = data::cluster_mean(clusters, 1);
    std::cout << std::format(
        "Two Gaussian clusters: {} points, {:.0f}% in class 1, distance {}, spread {}, seed {}\n",
        options.samples, 100.0F * clusters.positive_fraction, clusters.distance, clusters.spread,
        options.seed);
    std::cout << std::format("  class 0 around ({:.4f}, {:.4f}), class 1 around ({:.4f}, {:.4f})\n",
                             m0[0], m0[1], m1[0], m1[1]);
    std::cout << std::format("  {} for training{}, {} for test\n", split.training.size(),
                             options.outliers > 0
                                 ? std::format(" (including {} outliers of class 1 at distance {} "
                                               "beyond its center)",
                                               options.outliers, options.outlier_distance)
                                 : std::string{},
                             split.test.size());
    std::cout << std::format("  loss cross-entropy, learning rate {}, {} epochs{}\n",
                             options.training.learning_rate, options.training.epochs,
                             options.training.l2_regularization > Scalar{0}
                                 ? std::format(", L2 {}", options.training.l2_regularization)
                                 : std::string{});

    std::optional<data::Standardization> standardization;
    data::Dataset training_data = split.training;
    if (options.standardize) {
        standardization = data::fit_standardization(split.training.inputs);
        training_data.inputs = data::standardize(split.training.inputs, *standardization);
        std::cout << std::format("  standardize: mean {}, standard deviation {}\n",
                                 format_values(standardization->mean.data()),
                                 format_values(standardization->standard_deviation.data()));
    }

    neural_network::Dense layer(2, 1);
    const auto log = [&](const models::EpochReport& report) {
        if (report.epoch == 1 || report.epoch % options.log_every == 0 ||
            report.epoch == options.training.epochs) {
            std::cout << std::format("  epoch {:>5}  loss {:.6f}  training accuracy {:>6}\n",
                                     report.epoch, report.loss,
                                     percent(report.accuracy.value_or(0)));
        }
    };
    models::train_logistic_regression(layer, training_data, options.training,
                                      models::ClassificationLoss::cross_entropy, log);
    if (standardization) {
        // The logit is linear in the inputs, so the same folding as for regression applies.
        layer = models::fold_standardization(layer, *standardization);
    }

    const data::LogisticBoundary best = data::bayes_boundary(clusters);
    const neural_network::Dense bayes{Tensor({1, 2}, {best.weight[0], best.weight[1]}),
                                      Tensor({1}, {best.bias})};
    const neural_network::Dense least_squares = models::fit_least_squares(split.training);

    std::cout << std::format("Learned:        {}\n", equation(layer, 0, "z"));
    std::cout << std::format("Best possible:  {}   (the Bayes classifier of these clouds)\n",
                             equation(bayes, 0, "z"));
    std::cout << std::format("Least squares:  {}   (calls 1 when y >= 0.5)\n",
                             equation(least_squares));

    const auto cross_entropy = [&](const neural_network::Dense& model) {
        return loss_function::binary_cross_entropy_with_logits(model.forward(split.test.inputs),
                                                               split.test.targets);
    };
    const auto four_decimals = [](Scalar value) { return std::format("{:.4f}", value); };
    const Scalar majority = majority_label(split.training);
    std::cout << "                        test cross-entropy  training accuracy  test accuracy  "
                 "tilt against best\n";
    print_row("logistic regression", four_decimals(cross_entropy(layer)),
              accuracy_of(layer, split.training), accuracy_of(layer, split.test),
              tilt(layer, bayes));
    print_row("best possible", four_decimals(cross_entropy(bayes)),
              accuracy_of(bayes, split.training), accuracy_of(bayes, split.test), "0.0°");
    print_row("least squares", "-", least_squares_accuracy(least_squares, split.training),
              least_squares_accuracy(least_squares, split.test), tilt(least_squares, bayes));
    print_row(majority == Scalar{1} ? "always class 1" : "always class 0", "-",
              constant_accuracy(majority, split.training), constant_accuracy(majority, split.test),
              "-");
    std::cout << std::format("  On average no classifier beats {} on new points from these "
                             "clouds.\n",
                             percent(data::bayes_accuracy(clusters)));

    std::cout << "Calibration on the test set (is p = 0.7 right 70% of the time?):\n";
    std::cout << "  predicted p   points  mean p  actually class 1\n";
    for (const models::CalibrationBin& bin : models::calibration_bins(
             models::predict_probabilities(layer, split.test.inputs), split.test.targets, 5)) {
        std::cout << std::format(
            "  {:.1f} to {:.1f}  {:>8}  {:>6}  {:>16}\n", bin.lower, bin.upper, bin.count,
            bin.count == 0 ? std::string{"-"} : std::format("{:.3f}", bin.mean_probability),
            bin.count == 0 ? std::string{"-"} : std::format("{:.3f}", bin.fraction_positive));
    }

    if (!options.output.empty()) {
        models::save_logistic(options.output, layer);
        std::cout << std::format("Saved model to {} (use predict logistic / export logistic)\n",
                                 options.output);
    }
}

} // namespace

void generate_clusters_figures(const std::filesystem::path& directory, std::uint64_t seed) {
    const data::ClusterSpecification clusters{};
    const data::LogisticBoundary best = data::bayes_boundary(clusters);
    const neural_network::Dense bayes{Tensor({1, 2}, {best.weight[0], best.weight[1]}),
                                      Tensor({1}, {best.bias})};
    const models::TrainingConfiguration training_configuration{.epochs = 1000,
                                                               .learning_rate = 1.0F};

    // The same data as `train clusters --seed`: 1,000 points, half of them for testing.
    RandomNumberGenerator random_number_generator{seed};
    const data::Dataset dataset =
        data::make_gaussian_clusters(1000, clusters, random_number_generator);
    const data::DatasetSplit split = data::split_dataset(dataset, 0.5F, random_number_generator);

    // 1. Test points, the learned boundary with the p = 0.1 and 0.9 lines, and the best boundary.
    {
        neural_network::Dense layer(2, 1);
        models::train_logistic_regression(layer, split.training, training_configuration);
        const double odds = std::log(9.0); // z = ln(p / (1 - p)) for p = 0.9
        save_figure(
            directory, "clusters_boundary.svg",
            {.title = "Two clusters: test points and the learned boundary",
             .x_axis = {.label = "x1", .min = -4, .max = 4},
             .y_axis = {.label = "x2", .min = -4, .max = 4},
             .series = {class_points(split.test, 0, plot::colors::series[0]),
                        class_points(split.test, 1, plot::colors::series[1]),
                        level_lines(layer, {0.0}, -4, 4, "learned, p = 0.5",
                                    plot::colors::series[2], plot::SeriesStyle::line),
                        level_lines(layer, {-odds, odds}, -4, 4, "learned, p = 0.1 and 0.9",
                                    plot::colors::series[2], plot::SeriesStyle::dashed_line),
                        level_lines(bayes, {0.0}, -4, 4, "best possible, p = 0.5",
                                    plot::colors::series[6], plot::SeriesStyle::dashed_line)}});
    }

    // 2. 20 outliers of class 1 far out on the correct side: logistic regression ignores them,
    //    least squares tilts toward them.
    {
        const data::Dataset training =
            with_outliers(split.training, clusters, 20, 20, random_number_generator);
        neural_network::Dense layer(2, 1);
        models::train_logistic_regression(layer, training, training_configuration);
        const neural_network::Dense least_squares = models::fit_least_squares(training);
        save_figure(
            directory, "clusters_outliers.svg",
            {.title = "20 far outliers of class 1: training points and boundaries",
             .x_axis = {.label = "x1", .min = -5, .max = 20},
             .y_axis = {.label = "x2", .min = -5, .max = 15},
             .series = {class_points(training, 0, plot::colors::series[0]),
                        class_points(training, 1, plot::colors::series[1]),
                        level_lines(layer, {0.0}, -5, 20, "logistic regression",
                                    plot::colors::series[2], plot::SeriesStyle::line),
                        level_lines(least_squares, {0.5}, -5, 20, "least squares",
                                    plot::colors::series[7], plot::SeriesStyle::line),
                        level_lines(bayes, {0.0}, -5, 20, "best possible", plot::colors::series[6],
                                    plot::SeriesStyle::dashed_line)}});
    }
}

void register_clusters_commands(CLI::App& train) {
    auto options = std::make_shared<TrainOptions>();
    auto* command = train.add_subcommand(
        "clusters", "Classify points from two Gaussian clouds with logistic regression");
    command->add_option("--samples", options->samples, "Number of points (before the split)")
        ->check(CLI::Range(Index{4}, Index{10000000}))
        ->capture_default_str();
    command
        ->add_option("--test-fraction", options->test_fraction,
                     "Share of the points held out for testing")
        ->check(CLI::Range(0.01F, 0.99F))
        ->capture_default_str();
    command
        ->add_option("--distance", options->clusters.distance,
                     "Distance between the two cloud centers")
        ->check(CLI::NonNegativeNumber)
        ->capture_default_str();
    command
        ->add_option("--spread", options->clusters.spread,
                     "Standard deviation of each cloud (per coordinate)")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    command
        ->add_option("--positive-fraction", options->clusters.positive_fraction,
                     "Share of the points in class 1")
        ->check(CLI::Range(0.001F, 0.999F))
        ->capture_default_str();
    command
        ->add_option("--center", options->center,
                     "Midpoint between the two clouds, e.g. 10,10 (far from 0 makes training "
                     "slow without --standardize)")
        ->delimiter(',');
    command
        ->add_option("--outliers", options->outliers,
                     "Add this many class-1 training points far out on the correct side")
        ->capture_default_str();
    command
        ->add_option("--outlier-distance", options->outlier_distance,
                     "How far beyond the class-1 center the outliers lie")
        ->capture_default_str();
    command->add_flag("--standardize", options->standardize,
                      "Rescale the inputs to mean 0, standard deviation 1 while training");
    command->add_option("--epochs", options->training.epochs, "Training epochs (full-batch)")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    command->add_option("--learning-rate,--lr", options->training.learning_rate, "Learning rate")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    command
        ->add_option("--l2", options->training.l2_regularization,
                     "L2 regularization strength (penalty on the squared weights)")
        ->check(CLI::NonNegativeNumber)
        ->capture_default_str();
    command->add_option("--seed", options->seed, "Random seed")->capture_default_str();
    command->add_option("--log-every", options->log_every, "Print progress every N epochs")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    command->add_option("-o,--output", options->output,
                        "Save the trained model as a logistic regression checkpoint");
    command->callback([options] { run_train(*options); });
}

} // namespace dl::cli
