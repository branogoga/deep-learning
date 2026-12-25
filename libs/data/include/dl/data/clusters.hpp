#pragma once

#include <array>

#include "dl/core/random_number_generator.hpp"
#include "dl/data/dataset.hpp"

namespace dl::data {

/// Two round Gaussian clouds of points in the plane, one per class:
///     class 0 ~ N(m0, spread^2 I),  class 1 ~ N(m1, spread^2 I)
/// with the centers `distance` apart along the direction (0.8, 0.6), on either side of `center`:
///     m0 = center - distance/2 * (0.8, 0.6),   m1 = center + distance/2 * (0.8, 0.6)
struct ClusterSpecification {
    Scalar distance{2};
    Scalar spread{1};               ///< standard deviation of each coordinate within a cloud
    Scalar positive_fraction{0.5F}; ///< share of the samples in class 1
    std::array<Scalar, 2> center{0, 0};
};

inline constexpr std::array<Scalar, 2> cluster_direction{0.8F, 0.6F};

/// m0 or m1 of the specification.
[[nodiscard]] std::array<Scalar, 2> cluster_mean(const ClusterSpecification& specification,
                                                 int label);

/// round(positive_fraction * samples) points of class 1 followed by the rest of class 0.
/// Inputs [samples, 2], targets [samples, 1] holding the labels 0 and 1. Throws
/// std::invalid_argument for no samples, a spread <= 0 or a positive_fraction outside [0, 1].
[[nodiscard]] Dataset make_gaussian_clusters(Index samples,
                                             const ClusterSpecification& specification,
                                             RandomNumberGenerator& random_number_generator);

/// The best possible classifier for these clouds (the Bayes classifier) in logistic form:
/// P(class 1 | x) = sigmoid(w . x + b) exactly, with
///     w = (m1 - m0) / spread^2
///     b = -(|m1|^2 - |m0|^2) / (2 spread^2) + ln(positive_fraction / (1 - positive_fraction))
/// Requires 0 < positive_fraction < 1.
struct LogisticBoundary {
    std::array<Scalar, 2> weight;
    Scalar bias;
};
[[nodiscard]] LogisticBoundary bayes_boundary(const ClusterSpecification& specification);

/// The accuracy of the Bayes classifier on new points: no classifier can do better on average.
/// Along the direction between the centers both classes are normal with standard deviation
/// spread, and the threshold sits where the posterior is 0.5.
[[nodiscard]] Scalar bayes_accuracy(const ClusterSpecification& specification);

} // namespace dl::data
