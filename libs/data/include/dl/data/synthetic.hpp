#pragma once

#include "dl/core/random_number_generator.hpp"
#include "dl/core/types.hpp"
#include "dl/data/dataset.hpp"
#include "dl/tensor/tensor.hpp"

namespace dl::data {

/// targets = inputs * weight^T + bias + N(0, noise_standard_deviation), with every input
/// feature drawn independently from U(input_min, input_max).
///
/// weight is [outputs, inputs] and bias [outputs], the Dense layout, so a Dense layer can
/// recover them exactly. Examples:
///     line       y = 2x + 1                     weight [[2]]                    bias [1]
///     constant   y = 3                          weight [[0]]                    bias [3]
///     plane      z = 3x - 2y + 1                weight [[3, -2]]                bias [1]
///     grayscale  y = 0.299r + 0.587g + 0.114b   weight [[0.299, 0.587, 0.114]]  bias [0]
struct LinearSpecification {
    Tensor weight;
    Tensor bias;
    Scalar noise_standard_deviation{0};
    Scalar input_min{-1};
    Scalar input_max{1};
};

/// Throws std::invalid_argument for samples == 0, bad weight/bias shapes,
/// input_min >= input_max or negative noise.
[[nodiscard]] Dataset make_linear(Index samples, const LinearSpecification& specification,
                                  RandomNumberGenerator& random_number_generator);

/// targets = sin(2 pi x) + N(0, noise_standard_deviation): the curve-fitting example of Bishop,
/// "Pattern Recognition and Machine Learning", section 1.1.
struct SineSpecification {
    Scalar noise_standard_deviation{0.3F};
    Scalar input_min{0};
    Scalar input_max{1};
    /// true: x evenly spaced from input_min to input_max (both included), as in Bishop's
    /// training set. false: x drawn from U(input_min, input_max), for test sets.
    bool evenly_spaced{false};
};

/// Inputs [samples, 1], targets [samples, 1].
/// Throws std::invalid_argument for samples == 0, input_min >= input_max or negative noise.
[[nodiscard]] Dataset make_sine(Index samples, const SineSpecification& specification,
                                RandomNumberGenerator& random_number_generator);

} // namespace dl::data
