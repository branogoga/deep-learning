#pragma once

#include <string>
#include <utility>
#include <vector>

#include <CLI/CLI.hpp>

#include "dl/data/dataset.hpp"
#include "dl/models/polynomial_regression.hpp"
#include "dl/plot/svg_plot.hpp"

namespace dl::cli {

/// Training points, the true curve sin(2 pi x) and one curve per fit, labeled "degree M".
[[nodiscard]] plot::Figure polynomial_fit_figure(const data::Dataset& training,
                                                 const std::vector<models::PolynomialModel>& fits,
                                                 std::string title);

/// The same, with a custom label per fit.
[[nodiscard]] plot::Figure
polynomial_fit_figure(const data::Dataset& training,
                      const std::vector<std::pair<std::string, models::PolynomialModel>>& fits,
                      std::string title);

/// Registers `figures`: regenerates the SVG figures of the README (deterministic for a seed).
void register_figures_command(CLI::App& app);

} // namespace dl::cli
