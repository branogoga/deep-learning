#include "dl/data/clusters.hpp"

#include <cmath>
#include <format>
#include <numbers>
#include <stdexcept>

namespace dl::data {

namespace {

/// The standard normal cumulative distribution function.
double normal_cdf(double value) {
    return 0.5 * std::erfc(-value / std::numbers::sqrt2);
}

void require_valid(const ClusterSpecification& specification, const char* caller) {
    if (!(specification.spread > Scalar{0}) || !(specification.positive_fraction >= Scalar{0}) ||
        !(specification.positive_fraction <= Scalar{1}) || !(specification.distance >= Scalar{0})) {
        throw std::invalid_argument(std::format(
            "{}: need spread > 0, distance >= 0 and 0 <= positive_fraction <= 1 (got {}, {}, {})",
            caller, specification.spread, specification.distance, specification.positive_fraction));
    }
}

double log_prior_ratio(const ClusterSpecification& specification, const char* caller) {
    const double fraction = specification.positive_fraction;
    if (!(fraction > 0.0 && fraction < 1.0)) {
        throw std::invalid_argument(
            std::format("{}: needs both classes (0 < positive_fraction < 1)", caller));
    }
    return std::log(fraction / (1.0 - fraction));
}

} // namespace

std::array<Scalar, 2> cluster_mean(const ClusterSpecification& specification, int label) {
    const Scalar sign = label == 1 ? Scalar{1} : Scalar{-1};
    const Scalar half = sign * specification.distance / Scalar{2};
    return {specification.center[0] + half * cluster_direction[0],
            specification.center[1] + half * cluster_direction[1]};
}

Dataset make_gaussian_clusters(Index samples, const ClusterSpecification& specification,
                               RandomNumberGenerator& random_number_generator) {
    require_valid(specification, "make_gaussian_clusters");
    if (samples == 0) {
        throw std::invalid_argument("make_gaussian_clusters: need at least one sample");
    }
    const auto positives = static_cast<Index>(std::lround(
        static_cast<double>(specification.positive_fraction) * static_cast<double>(samples)));
    Dataset dataset{.inputs = Tensor({samples, 2}), .targets = Tensor({samples, 1})};
    for (Index row = 0; row < samples; ++row) {
        const int label = row < positives ? 1 : 0;
        const std::array<Scalar, 2> mean = cluster_mean(specification, label);
        for (Index coordinate = 0; coordinate < 2; ++coordinate) {
            dataset.inputs(row, coordinate) =
                random_number_generator.normal(mean[coordinate], specification.spread);
        }
        dataset.targets(row, 0) = static_cast<Scalar>(label);
    }
    return dataset;
}

LogisticBoundary bayes_boundary(const ClusterSpecification& specification) {
    require_valid(specification, "bayes_boundary");
    const double prior = log_prior_ratio(specification, "bayes_boundary");
    const std::array<Scalar, 2> m0 = cluster_mean(specification, 0);
    const std::array<Scalar, 2> m1 = cluster_mean(specification, 1);
    const double variance =
        static_cast<double>(specification.spread) * static_cast<double>(specification.spread);
    LogisticBoundary boundary{};
    double squared_norms = 0.0; // |m1|^2 - |m0|^2
    for (Index coordinate = 0; coordinate < 2; ++coordinate) {
        boundary.weight[coordinate] =
            static_cast<Scalar>((static_cast<double>(m1[coordinate]) - m0[coordinate]) / variance);
        squared_norms += static_cast<double>(m1[coordinate]) * m1[coordinate] -
                         static_cast<double>(m0[coordinate]) * m0[coordinate];
    }
    boundary.bias = static_cast<Scalar>(-squared_norms / (2.0 * variance) + prior);
    return boundary;
}

Scalar bayes_accuracy(const ClusterSpecification& specification) {
    require_valid(specification, "bayes_accuracy");
    const double prior = log_prior_ratio(specification, "bayes_accuracy");
    const double fraction = specification.positive_fraction;
    const double spread = specification.spread;
    const double half = specification.distance / 2.0;
    if (half == 0.0) {
        return static_cast<Scalar>(std::max(fraction, 1.0 - fraction)); // always guess the majority
    }
    // Project onto the direction between the centers, measured from their midpoint: class 1 is
    // N(+half, spread^2), class 0 is N(-half, spread^2), and the posterior is 0.5 at
    // s = -spread^2 * ln(prior ratio) / distance.
    const double threshold = -spread * spread * prior / specification.distance;
    return static_cast<Scalar>(fraction * normal_cdf((half - threshold) / spread) +
                               (1.0 - fraction) * normal_cdf((threshold + half) / spread));
}

} // namespace dl::data
