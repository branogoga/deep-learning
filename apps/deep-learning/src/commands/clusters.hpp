#pragma once

#include <cstdint>
#include <filesystem>

#include <CLI/CLI.hpp>

namespace dl::cli {

/// Registers `train clusters`: logistic regression on two Gaussian clouds of points, compared
/// with the best possible (Bayes) classifier and with least squares. The trained model is a
/// logistic checkpoint, so `predict logistic` and `export logistic` use it.
void register_clusters_commands(CLI::App& train);

/// The figures of the two-cluster chapter: the learned boundary with its probability lines, and
/// logistic regression against least squares with outliers.
void generate_clusters_figures(const std::filesystem::path& directory, std::uint64_t seed);

} // namespace dl::cli
