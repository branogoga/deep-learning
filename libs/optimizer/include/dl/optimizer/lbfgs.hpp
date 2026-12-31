#pragma once

#include <functional>
#include <span>
#include <vector>

#include "dl/core/types.hpp"

namespace dl::optimizer {

/// A function to minimize: returns f(x) and writes its gradient into `gradient` (as long as x).
using Objective = std::function<double(std::span<const double> x, std::span<double> gradient)>;

struct LbfgsOptions {
    Index history{10};               ///< pairs (s, y) remembered: the "limited memory"
    Index iterations{100};           ///< at most this many steps
    double gradient_tolerance{1e-8}; ///< stop when the gradient's largest entry is below this
};

/// After every step: its number, f, the gradient's largest entry (in size), and how many times f
/// has been evaluated so far (the line searches need more than one per step).
struct LbfgsReport {
    Index iteration;
    double value;
    double gradient_norm;
    Index evaluations;
    std::span<const double> x; ///< the new point, valid during the call
};

/// Limited-memory BFGS (Nocedal, 1980; Liu and Nocedal, 1989), the low-memory form of the
/// variable metric method of Numerical Recipes (dfpmin). It builds a picture of the curvature
/// from the last `history` steps s = x_new - x and gradient changes y = g_new - g, and turns the
/// gradient into a step with the two-loop recursion, in O(history * n) time and memory, never
/// forming the n x n inverse Hessian. Each step searches along that direction with backtracking
/// (the Armijo condition: f must drop by at least 1e-4 times what the slope promises), starting
/// with the full step. Pairs with s.y <= 0 (no positive curvature along s) are skipped. Returns
/// the last x. It also stops early once a search finds no step, however small, that lowers f
/// enough: what is left to gain is then below the rounding of f. Throws std::invalid_argument for
/// an empty x or history 0.
[[nodiscard]] std::vector<double>
minimize_lbfgs(const Objective& objective, std::vector<double> x, const LbfgsOptions& options = {},
               const std::function<void(const LbfgsReport&)>& on_iteration = {});

} // namespace dl::optimizer
