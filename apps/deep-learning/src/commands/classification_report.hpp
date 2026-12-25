#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <CLI/CLI.hpp>

#include "dl/data/dataset.hpp"
#include "dl/models/training.hpp"
#include "dl/neural-network/dense.hpp"

namespace dl::cli {

/// A yes/no question about a real dataset, for `train iris`, `train breast-cancer` and later ones.
struct ClassificationProblem {
    std::string title;         ///< e.g. "Iris: virginica or versicolor?"
    std::string positive_name; ///< what target 1 means, e.g. "virginica"
    std::string negative_name; ///< what target 0 means
    std::string sample_noun;   ///< plural, e.g. "flowers"
    std::vector<std::string> feature_names;
    data::Dataset dataset;
    std::vector<Index> file_rows; ///< the line in the data file (from 1) of every sample
};

struct ClassificationOptions {
    Scalar test_fraction{0.3F};
    bool standardize{true};
    models::TrainingConfiguration training{.epochs = 1000, .learning_rate = 0.5F};
    Scalar threshold{0.5F};
    std::uint64_t seed{42};
    Index log_every{100};
    Index shown_weights{10};
    Index shown_mistakes{5};
    std::string output;
};

/// The options every classification command shares (split, training, threshold, output).
void add_classification_options(CLI::App& command, ClassificationOptions& options);

/// What a run produced, for figures and tests.
struct ClassificationResult {
    neural_network::Dense layer; ///< takes raw inputs (standardization folded in)
    data::Dataset test;
    Tensor test_probabilities;
};

/// Splits, standardizes on the training set, trains logistic regression and prints the report:
/// the weights (largest first), cross-entropy and accuracy against always answering the majority
/// class, the confusion matrix with precision and recall at the threshold, a table of other
/// thresholds, the area under the ROC curve, and the test mistakes. Saves the model if asked.
/// `print` = false trains and returns without printing (for the figures).
ClassificationResult run_classification(const ClassificationProblem& problem,
                                        const ClassificationOptions& options, bool print = true);

} // namespace dl::cli
