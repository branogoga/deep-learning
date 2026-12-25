#include "commands/classification_report.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <iostream>
#include <numeric>
#include <optional>

#include "dl/core/random_number_generator.hpp"
#include "dl/data/split.hpp"
#include "dl/data/standardization.hpp"
#include "dl/loss-function/binary_cross_entropy.hpp"
#include "dl/models/classification_metrics.hpp"
#include "dl/models/dense_regression.hpp"
#include "dl/models/logistic_regression.hpp"

namespace dl::cli {

namespace {

std::string percent(double fraction) {
    return std::isnan(fraction) ? std::string{"-"} : std::format("{:.1f}%", 100.0 * fraction);
}

Index count_positives(const Tensor& targets) {
    return static_cast<Index>(std::ranges::count_if(
        targets.data(), [](Scalar target) { return target >= Scalar{0.5F}; }));
}

/// The features ordered by the size of their standardized weight, largest first.
std::vector<Index> by_importance(const neural_network::Dense& standardized_layer) {
    std::vector<Index> order(standardized_layer.inputs());
    std::iota(order.begin(), order.end(), Index{0});
    std::ranges::stable_sort(order, [&](Index first, Index second) {
        return std::abs(standardized_layer.weight().value(0, first)) >
               std::abs(standardized_layer.weight().value(0, second));
    });
    return order;
}

void print_weights(const ClassificationProblem& problem, const ClassificationOptions& options,
                   const neural_network::Dense& standardized_layer,
                   const neural_network::Dense& layer, const std::vector<Index>& order) {
    const Index shown = std::min(options.shown_weights, order.size());
    std::cout << std::format("Weights, largest first{}:\n",
                             shown < order.size() ? std::format(" ({} of {})", shown, order.size())
                                                  : std::string{});
    std::cout << std::format("  {:<32}{:>14}{:>14}\n", "feature",
                             options.standardize ? "per std. dev." : "", "per unit");
    for (Index rank = 0; rank < shown; ++rank) {
        const Index feature = order[rank];
        std::cout << std::format(
            "  {:<32}{:>14}{:>+14.4f}\n", problem.feature_names[feature],
            options.standardize
                ? std::format("{:+.4f}", standardized_layer.weight().value(0, feature))
                : std::string{},
            layer.weight().value(0, feature));
    }
    std::cout << std::format("  {:<32}{:>14}{:>+14.4f}\n", "bias",
                             options.standardize
                                 ? std::format("{:+.4f}", standardized_layer.bias().value[0])
                                 : std::string{},
                             layer.bias().value[0]);
}

void print_confusion(const ClassificationProblem& problem, const ClassificationOptions& options,
                     const models::ConfusionMatrix& matrix, Index test_size) {
    const std::string called_positive = std::format("called {}", problem.positive_name);
    const std::string called_negative = std::format("called {}", problem.negative_name);
    const Index width = std::max<Index>(called_positive.size(), called_negative.size()) + 2;
    const Index label_width =
        std::max(problem.positive_name.size(), problem.negative_name.size()) + 4;
    std::cout << std::format("Test set at threshold {} ({} {}):\n", options.threshold, test_size,
                             problem.sample_noun);
    std::cout << std::format("  {:<{}}{:>{}}{:>{}}\n", "", label_width, called_positive, width,
                             called_negative, width);
    std::cout << std::format("  {:<{}}{:>{}}{:>{}}\n", problem.positive_name, label_width,
                             matrix.true_positives, width, matrix.false_negatives, width);
    std::cout << std::format("  {:<{}}{:>{}}{:>{}}\n", problem.negative_name, label_width,
                             matrix.false_positives, width, matrix.true_negatives, width);
    std::cout << std::format("  precision   {:>6}  of those called {}, the share that really are\n",
                             percent(matrix.precision()), problem.positive_name);
    std::cout << std::format("  recall      {:>6}  of the {}, the share found\n",
                             percent(matrix.recall()), problem.positive_name);
    std::cout << std::format("  specificity {:>6}  of the {}, the share left alone\n",
                             percent(matrix.specificity()), problem.negative_name);
    std::cout << std::format("  F1 {}\n", std::isnan(matrix.f1())
                                              ? std::string{"-"}
                                              : std::format("{:.3f}", matrix.f1()));
}

void print_thresholds(const ClassificationProblem& problem, const Tensor& probabilities,
                      const Tensor& targets) {
    std::cout << "Other thresholds on the test set:\n";
    std::cout << std::format("  threshold  {:>{}}  precision  recall  false alarms  missed\n",
                             std::format("called {}", problem.positive_name),
                             problem.positive_name.size() + 7);
    for (const Scalar threshold : {0.05F, 0.1F, 0.2F, 0.3F, 0.5F, 0.7F, 0.9F}) {
        const models::ConfusionMatrix matrix =
            models::confusion_matrix(probabilities, targets, threshold);
        std::cout << std::format("  {:>9.2f}  {:>{}}  {:>9}  {:>6}  {:>12}  {:>6}\n", threshold,
                                 matrix.true_positives + matrix.false_positives,
                                 problem.positive_name.size() + 7, percent(matrix.precision()),
                                 percent(matrix.recall()), matrix.false_positives,
                                 matrix.false_negatives);
    }
}

void print_mistakes(const ClassificationProblem& problem, const ClassificationOptions& options,
                    const Tensor& probabilities, const data::Dataset& test,
                    const std::vector<Index>& test_rows, const std::vector<Index>& order) {
    std::vector<Index> mistakes;
    for (Index i = 0; i < test.size(); ++i) {
        if ((probabilities[i] >= options.threshold) != (test.targets[i] >= Scalar{0.5F})) {
            mistakes.push_back(i);
        }
    }
    if (mistakes.empty()) {
        std::cout << "No mistakes on the test set.\n";
        return;
    }
    // The most confident mistakes first.
    std::ranges::sort(mistakes, [&](Index first, Index second) {
        return std::abs(probabilities[first] - Scalar{0.5F}) >
               std::abs(probabilities[second] - Scalar{0.5F});
    });
    const Index shown = std::min(options.shown_mistakes, mistakes.size());
    std::cout << std::format("Mistakes on the test set ({} of {}, most confident first):\n", shown,
                             mistakes.size());
    for (Index m = 0; m < shown; ++m) {
        const Index i = mistakes[m];
        const bool actual = test.targets[i] >= Scalar{0.5F};
        std::string features;
        for (Index rank = 0; rank < std::min<Index>(3, order.size()); ++rank) {
            features +=
                std::format("{}{} {:.4g}", rank == 0 ? "" : ", ",
                            problem.feature_names[order[rank]], test.inputs(i, order[rank]));
        }
        std::cout << std::format(
            "  line {:>4}: {} called {}, p = {:.3f}; {}\n", problem.file_rows[test_rows[i]],
            actual ? problem.positive_name : problem.negative_name,
            actual ? problem.negative_name : problem.positive_name, probabilities[i], features);
    }
}

} // namespace

void add_classification_options(CLI::App& app, ClassificationOptions& options) {
    CLI::App* command = &app;
    command
        ->add_option("--test-fraction", options.test_fraction,
                     "Share of the samples held out for testing")
        ->check(CLI::Range(0.01F, 0.99F))
        ->capture_default_str();
    command->add_flag("--standardize,!--no-standardize", options.standardize,
                      "Rescale the features to mean 0, standard deviation 1 (fitted on the "
                      "training set) while training");
    command->add_option("--epochs", options.training.epochs, "Training epochs (full-batch)")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    command->add_option("--learning-rate,--lr", options.training.learning_rate, "Learning rate")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    command
        ->add_option("--l2", options.training.l2_regularization,
                     "L2 regularization strength (penalty on the squared weights)")
        ->check(CLI::NonNegativeNumber)
        ->capture_default_str();
    command
        ->add_option("--threshold", options.threshold,
                     "Call a sample positive when its probability is at least this")
        ->check(CLI::Range(0.0F, 1.0F))
        ->capture_default_str();
    command->add_option("--seed", options.seed, "Random seed of the split")->capture_default_str();
    command->add_option("--log-every", options.log_every, "Print progress every N epochs")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    command->add_option("--weights-shown", options.shown_weights, "How many weights to list")
        ->capture_default_str();
    command->add_option("-o,--output", options.output,
                        "Save the trained model as a logistic regression checkpoint (for predict "
                        "logistic and export logistic)");
}

ClassificationResult run_classification(const ClassificationProblem& problem,
                                        const ClassificationOptions& options, bool print) {
    RandomNumberGenerator random_number_generator{options.seed};
    const data::DatasetSplit split =
        data::split_dataset(problem.dataset, options.test_fraction, random_number_generator);
    const Index positives = count_positives(problem.dataset.targets);
    if (print) {
        std::cout << std::format("{} {} {}, {} {}, {} features\n", problem.title,
                                 problem.dataset.size(), problem.sample_noun, positives,
                                 problem.positive_name, problem.dataset.features());
        std::cout << std::format("  split: {} for training, {} for test (seed {})\n",
                                 split.training.size(), split.test.size(), options.seed);
        std::cout << std::format("  loss cross-entropy, learning rate {}, {} epochs{}{}\n",
                                 options.training.learning_rate, options.training.epochs,
                                 options.training.l2_regularization > Scalar{0}
                                     ? std::format(", L2 {}", options.training.l2_regularization)
                                     : std::string{},
                                 options.standardize ? ", features standardized on the training set"
                                                     : "");
    }

    std::optional<data::Standardization> standardization;
    data::Dataset training_data = split.training;
    if (options.standardize) {
        standardization = data::fit_standardization(split.training.inputs);
        training_data.inputs = data::standardize(split.training.inputs, *standardization);
    }
    neural_network::Dense standardized_layer(problem.dataset.features(), 1);
    const auto log = [&](const models::EpochReport& report) {
        if (print && (report.epoch == 1 || report.epoch % options.log_every == 0 ||
                      report.epoch == options.training.epochs)) {
            std::cout << std::format("  epoch {:>5}  loss {:.6f}  training accuracy {:>6}\n",
                                     report.epoch, report.loss,
                                     percent(report.accuracy.value_or(0)));
        }
    };
    models::train_logistic_regression(standardized_layer, training_data, options.training,
                                      models::ClassificationLoss::cross_entropy, log);
    const neural_network::Dense layer =
        standardization ? models::fold_standardization(standardized_layer, *standardization)
                        : standardized_layer;

    const Tensor training_probabilities =
        models::predict_probabilities(layer, split.training.inputs);
    const Tensor test_probabilities = models::predict_probabilities(layer, split.test.inputs);
    ClassificationResult result{
        .layer = layer, .test = split.test, .test_probabilities = test_probabilities};
    if (!print) {
        return result;
    }

    const std::vector<Index> order = by_importance(standardized_layer);
    print_weights(problem, options, standardized_layer, layer, order);

    const bool majority_positive =
        2 * count_positives(split.training.targets) >= split.training.size();
    const auto majority_accuracy = [&](const data::Dataset& part) {
        const Index part_positives = count_positives(part.targets);
        return static_cast<double>(majority_positive ? part_positives
                                                     : part.size() - part_positives) /
               static_cast<double>(part.size());
    };
    const auto cross_entropy = [&](const data::Dataset& part) {
        return loss_function::binary_cross_entropy_with_logits(layer.forward(part.inputs),
                                                               part.targets);
    };
    std::cout << std::format("  {:<28}{:>14}{:>18}{:>15}\n", "", "test loss", "training accuracy",
                             "test accuracy");
    std::cout << std::format(
        "  {:<28}{:>14.4f}{:>18}{:>15}\n", "logistic regression", cross_entropy(split.test),
        percent(models::classification_accuracy(training_probabilities, split.training.targets)),
        percent(models::classification_accuracy(test_probabilities, split.test.targets)));
    std::cout << std::format(
        "  {:<28}{:>14}{:>18}{:>15}\n",
        std::format("always {}", majority_positive ? problem.positive_name : problem.negative_name),
        "-", percent(majority_accuracy(split.training)), percent(majority_accuracy(split.test)));

    print_confusion(
        problem, options,
        models::confusion_matrix(test_probabilities, split.test.targets, options.threshold),
        split.test.size());
    const Index test_positives = count_positives(split.test.targets);
    if (test_positives > 0 && test_positives < split.test.size()) {
        print_thresholds(problem, test_probabilities, split.test.targets);
        std::cout << std::format("  area under the ROC curve {:.4f}\n",
                                 models::area_under_roc(test_probabilities, split.test.targets));
    }
    print_mistakes(problem, options, test_probabilities, split.test, split.test_indices, order);

    if (!options.output.empty()) {
        models::save_logistic(options.output, layer);
        std::cout << std::format("Saved model to {} (use predict logistic / export logistic)\n",
                                 options.output);
    }
    return result;
}

} // namespace dl::cli
