#pragma once

#include <filesystem>

#include <CLI/CLI.hpp>

namespace dl::cli {

/// Registers `train breast-cancer`: logistic regression on the Wisconsin breast cancer data
/// (malignant or benign from 30 features of cell nuclei).
void register_breast_cancer_commands(CLI::App& train);

/// The ROC curve of the default run on the test set, with three thresholds marked.
void generate_breast_cancer_figures(const std::filesystem::path& directory,
                                    const std::filesystem::path& data);

} // namespace dl::cli
