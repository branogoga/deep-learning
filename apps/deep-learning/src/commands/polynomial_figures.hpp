#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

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

/// Writes the figures of the polynomial chapter into directory (deterministic for a seed).
void generate_polynomial_figures(const std::filesystem::path& directory, std::uint64_t seed);

} // namespace dl::cli
