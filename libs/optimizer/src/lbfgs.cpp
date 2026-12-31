#include "dl/optimizer/lbfgs.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <stdexcept>

namespace dl::optimizer {

namespace {

double dot(std::span<const double> a, std::span<const double> b) {
    double sum = 0;
    for (Index i = 0; i < a.size(); ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

double largest_entry(std::span<const double> values) {
    double largest = 0;
    for (const double value : values) {
        largest = std::max(largest, std::abs(value));
    }
    return largest;
}

struct Pair {
    std::vector<double> s;
    std::vector<double> y;
    double rho; // 1 / (s . y)
};

} // namespace

std::vector<double> minimize_lbfgs(const Objective& objective, std::vector<double> x,
                                   const LbfgsOptions& options,
                                   const std::function<void(const LbfgsReport&)>& on_iteration) {
    if (x.empty() || options.history == 0) {
        throw std::invalid_argument("minimize_lbfgs: needs a starting point and history > 0");
    }
    const Index n = x.size();
    std::vector<double> gradient(n);
    double value = objective(x, gradient);
    Index evaluations = 1;
    std::deque<Pair> pairs;
    std::vector<double> direction(n);
    std::vector<double> alphas(options.history);
    std::vector<double> candidate(n);
    std::vector<double> candidate_gradient(n);

    for (Index iteration = 1; iteration <= options.iterations; ++iteration) {
        if (largest_entry(gradient) < options.gradient_tolerance) {
            break;
        }
        // Two-loop recursion: direction = -H g, with H the inverse Hessian built from the pairs,
        // newest first, starting from gamma * I, gamma = s.y / y.y of the newest pair.
        std::ranges::copy(gradient, direction.begin());
        for (Index k = pairs.size(); k-- > 0;) {
            alphas[k] = pairs[k].rho * dot(pairs[k].s, direction);
            for (Index i = 0; i < n; ++i) {
                direction[i] -= alphas[k] * pairs[k].y[i];
            }
        }
        double gamma = 1;
        if (!pairs.empty()) {
            gamma = 1 / (pairs.back().rho * dot(pairs.back().y, pairs.back().y));
        } else {
            // No curvature known yet: a first step of length at most 1.
            gamma = 1 / std::max(1.0, std::sqrt(dot(gradient, gradient)));
        }
        for (double& component : direction) {
            component *= gamma;
        }
        for (Index k = 0; k < pairs.size(); ++k) {
            const double beta = pairs[k].rho * dot(pairs[k].y, direction);
            for (Index i = 0; i < n; ++i) {
                direction[i] += (alphas[k] - beta) * pairs[k].s[i];
            }
        }
        for (double& component : direction) {
            component = -component;
        }
        double slope = dot(gradient, direction);
        if (!(slope < 0)) {
            // Not downhill (rounding, or skipped curvature): forget the history, use -g.
            pairs.clear();
            for (Index i = 0; i < n; ++i) {
                direction[i] = -gradient[i] / std::max(1.0, std::sqrt(dot(gradient, gradient)));
            }
            slope = dot(gradient, direction);
        }

        // Backtracking line search: halve the step until f drops enough (Armijo).
        double step = 1;
        double candidate_value = 0;
        bool accepted = false;
        for (int tries = 0; tries <= 50; ++tries) {
            for (Index i = 0; i < n; ++i) {
                candidate[i] = x[i] + step * direction[i];
            }
            candidate_value = objective(candidate, candidate_gradient);
            ++evaluations;
            if (candidate_value <= value + 1e-4 * step * slope) {
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if (!accepted) {
            // Not even a tiny step lowers f: the rounding of f is as large as what is left to
            // gain, so x is as good as this precision allows.
            break;
        }

        Pair pair{.s = std::vector<double>(n), .y = std::vector<double>(n), .rho = 0};
        for (Index i = 0; i < n; ++i) {
            pair.s[i] = candidate[i] - x[i];
            pair.y[i] = candidate_gradient[i] - gradient[i];
        }
        const double curvature = dot(pair.s, pair.y);
        if (curvature > 1e-12 * std::sqrt(dot(pair.s, pair.s) * dot(pair.y, pair.y))) {
            pair.rho = 1 / curvature;
            pairs.push_back(std::move(pair));
            if (pairs.size() > options.history) {
                pairs.pop_front();
            }
        }
        x.swap(candidate);
        gradient.swap(candidate_gradient);
        value = candidate_value;
        if (on_iteration) {
            on_iteration({.iteration = iteration,
                          .value = value,
                          .gradient_norm = largest_entry(gradient),
                          .evaluations = evaluations,
                          .x = x});
        }
    }
    return x;
}

} // namespace dl::optimizer
