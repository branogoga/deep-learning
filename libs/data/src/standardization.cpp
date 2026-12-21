#include "dl/data/standardization.hpp"

#include <cmath>
#include <format>
#include <stdexcept>
#include <vector>

namespace dl::data {

Standardization fit_standardization(const Tensor& inputs) {
    if (inputs.rank() != 2 || inputs.size() == 0) {
        throw std::invalid_argument(std::format(
            "fit_standardization: inputs must be a non-empty [samples, features] matrix, got {}",
            to_string(inputs.shape())));
    }
    const Index samples = inputs.dim(0);
    const Index features = inputs.dim(1);

    // Welford: numerically stable running mean and sum of squared deviations.
    std::vector<double> mean(features, 0.0);
    std::vector<double> squared_deviations(features, 0.0);
    for (Index sample = 0; sample < samples; ++sample) {
        const double count = static_cast<double>(sample + 1);
        for (Index feature = 0; feature < features; ++feature) {
            const double value = static_cast<double>(inputs(sample, feature));
            const double delta = value - mean[feature];
            mean[feature] += delta / count;
            squared_deviations[feature] += delta * (value - mean[feature]);
        }
    }

    Standardization standardization{.mean = Tensor({features}),
                                    .standard_deviation = Tensor({features})};
    for (Index feature = 0; feature < features; ++feature) {
        const double standard_deviation =
            std::sqrt(squared_deviations[feature] / static_cast<double>(samples));
        standardization.mean[feature] = static_cast<Scalar>(mean[feature]);
        standardization.standard_deviation[feature] =
            standard_deviation > 0.0 ? static_cast<Scalar>(standard_deviation) : Scalar{1};
    }
    return standardization;
}

Tensor standardize(const Tensor& inputs, const Standardization& standardization) {
    const Index features = standardization.mean.size();
    if (inputs.rank() != 2 || inputs.dim(1) != features ||
        standardization.standard_deviation.size() != features) {
        throw std::invalid_argument(
            std::format("standardize: inputs {} do not match a standardization of {} features",
                        to_string(inputs.shape()), features));
    }
    Tensor result = inputs;
    for (Index sample = 0; sample < result.dim(0); ++sample) {
        for (Index feature = 0; feature < features; ++feature) {
            result(sample, feature) = (result(sample, feature) - standardization.mean[feature]) /
                                      standardization.standard_deviation[feature];
        }
    }
    return result;
}

} // namespace dl::data
