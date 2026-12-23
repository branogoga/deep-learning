#pragma once

#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "dl/core/types.hpp"
#include "dl/neural-network/dense.hpp"

namespace dl::cli {

/// "y = 3.0000*x1 - 2.0000*x2 + 1.0000" for output row `output` of the layer
/// ("y = 2.0000*x + 1.0000" for a single input, "y2 = ..." when there are several outputs).
/// `name` replaces the "y", e.g. "z" for the logit of logistic regression.
[[nodiscard]] std::string equation(const neural_network::Dense& layer, Index output = 0,
                                   std::string_view name = "y");

/// Every output's equation: " y = ..." for one output, one indented line each for several.
[[nodiscard]] std::string equations(const neural_network::Dense& layer, std::string_view indent,
                                    std::string_view name = "y");

/// "1.5000" for one value, "(1.5000, -2.0000)" for several.
[[nodiscard]] std::string format_values(std::span<const Scalar> values);

/// Parses "1.5,-2,3" into numbers. Throws std::invalid_argument on anything else.
[[nodiscard]] std::vector<Scalar> parse_sample(std::string_view text);

} // namespace dl::cli
