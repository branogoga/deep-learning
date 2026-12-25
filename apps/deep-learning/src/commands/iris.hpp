#pragma once

#include <filesystem>

#include <CLI/CLI.hpp>

namespace dl::cli {

/// Registers `train iris`: logistic regression on Fisher's iris flowers, for one of three yes/no
/// questions (--task setosa, virginica or versicolor).
void register_iris_commands(CLI::App& train);

/// The iris figure: petal length against petal width, one color per species.
void generate_iris_figures(const std::filesystem::path& directory,
                           const std::filesystem::path& data);

} // namespace dl::cli
