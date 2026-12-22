#pragma once

#include <filesystem>
#include <string>

#include <CLI/CLI.hpp>

#include "dl/plot/svg_plot.hpp"

namespace dl::cli {

/// Writes directory/name and prints its path.
void save_figure(const std::filesystem::path& directory, const std::string& name,
                 const plot::Figure& figure);

/// Registers `figures`: regenerates the SVG figures of the documentation (deterministic for a
/// seed). Figures that need a downloaded dataset are skipped when it is missing.
void register_figures_command(CLI::App& app);

} // namespace dl::cli
