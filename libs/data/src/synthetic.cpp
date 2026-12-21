#include "dl/data/synthetic.hpp"

#include <format>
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

} // namespace dl::data
