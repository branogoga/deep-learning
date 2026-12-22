#include "dl/data/synthetic.hpp"

#include <cmath>
#include <format>
#include <numbers>
#include <stdexcept>

namespace dl::data {

Dataset make_linear(Index samples, const LinearSpecification& specification,
                    RandomNumberGenerator& random_number_generator) {
    const Tensor& weight = specification.weight;
    const Tensor& bias = specification.bias;
    if (samples == 0) {
        throw std::invalid_argument("make_linear: samples must be > 0");
    }
    if (weight.rank() != 2 || weight.size() == 0) {
        throw std::invalid_argument(
            std::format("make_linear: weight must be a non-empty [outputs, inputs] matrix, got {}",
                        to_string(weight.shape())));
    }
    if (bias.shape() != Tensor::Shape{weight.dim(0)}) {
        throw std::invalid_argument(std::format("make_linear: bias must be [{}], got {}",
                                                weight.dim(0), to_string(bias.shape())));
    }
    if (!(specification.input_min < specification.input_max)) {
        throw std::invalid_argument("make_linear: input_min must be < input_max");
    }
    if (specification.noise_standard_deviation < Scalar{0}) {
        throw std::invalid_argument("make_linear: noise_standard_deviation must be >= 0");
    }

    const Index features = weight.dim(1);
    const Index outputs = weight.dim(0);
    Dataset dataset{.inputs = Tensor({samples, features}), .targets = Tensor({samples, outputs})};
    for (Index sample = 0; sample < samples; ++sample) {
        for (Index feature = 0; feature < features; ++feature) {
            dataset.inputs(sample, feature) =
                random_number_generator.uniform(specification.input_min, specification.input_max);
        }
        for (Index output = 0; output < outputs; ++output) {
            Scalar target = bias[output];
            for (Index feature = 0; feature < features; ++feature) {
                target += weight(output, feature) * dataset.inputs(sample, feature);
            }
            if (specification.noise_standard_deviation > Scalar{0}) {
                target += random_number_generator.normal(Scalar{0},
                                                         specification.noise_standard_deviation);
            }
            dataset.targets(sample, output) = target;
        }
    }
    return dataset;
}

Dataset make_sine(Index samples, const SineSpecification& specification,
                  RandomNumberGenerator& random_number_generator) {
    if (samples == 0) {
        throw std::invalid_argument("make_sine: samples must be > 0");
    }
    if (!(specification.input_min < specification.input_max)) {
        throw std::invalid_argument("make_sine: input_min must be < input_max");
    }
    if (specification.noise_standard_deviation < Scalar{0}) {
        throw std::invalid_argument("make_sine: noise_standard_deviation must be >= 0");
    }

    constexpr double two_pi = 2.0 * std::numbers::pi;
    const double low = specification.input_min;
    const double high = specification.input_max;
    Dataset dataset{.inputs = Tensor({samples, 1}), .targets = Tensor({samples, 1})};
    for (Index sample = 0; sample < samples; ++sample) {
        double x = 0;
        if (specification.evenly_spaced) {
            x = samples == 1 ? low
                             : low + (high - low) * static_cast<double>(sample) /
                                         static_cast<double>(samples - 1);
        } else {
            x = random_number_generator.uniform(specification.input_min, specification.input_max);
        }
        double target = std::sin(two_pi * x);
        if (specification.noise_standard_deviation > Scalar{0}) {
            target +=
                random_number_generator.normal(Scalar{0}, specification.noise_standard_deviation);
        }
        dataset.inputs[sample] = static_cast<Scalar>(x);
        dataset.targets[sample] = static_cast<Scalar>(target);
    }
    return dataset;
}

} // namespace dl::data
