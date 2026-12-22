#include "dl/models/regression_metrics.hpp"

#include <cmath>
#include <format>
#include <limits>
#include <stdexcept>

namespace dl::models {

RegressionMetrics regression_metrics(const Tensor& predictions, const Tensor& targets) {
    if (predictions.shape() != targets.shape() || targets.rank() != 2 || targets.dim(0) == 0) {
        throw std::invalid_argument(
            std::format("regression_metrics: predictions {} and targets {} must be the same "
                        "non-empty [samples, outputs] matrix",
                        to_string(predictions.shape()), to_string(targets.shape())));
    }
    const Index samples = targets.dim(0);
    const Index outputs = targets.dim(1);
    double squared_errors = 0;
    double absolute_errors = 0;
    double r_squared_sum = 0;
    for (Index output = 0; output < outputs; ++output) {
        double mean = 0;
        for (Index i = 0; i < samples; ++i) {
            mean += targets(i, output);
        }
        mean /= static_cast<double>(samples);
        double output_squared_errors = 0;
        double squared_deviations = 0;
        for (Index i = 0; i < samples; ++i) {
            const double error = static_cast<double>(predictions(i, output)) - targets(i, output);
            output_squared_errors += error * error;
            absolute_errors += std::abs(error);
            const double deviation = targets(i, output) - mean;
            squared_deviations += deviation * deviation;
        }
        squared_errors += output_squared_errors;
        // Constant targets: any error is infinitely worse than the mean, a perfect fit is 1.
        r_squared_sum += squared_deviations > 0 ? 1 - output_squared_errors / squared_deviations
                         : output_squared_errors == 0 ? 1.0
                                                      : -std::numeric_limits<double>::infinity();
    }
    const auto count = static_cast<double>(samples * outputs);
    return {.root_mean_squared_error = static_cast<Scalar>(std::sqrt(squared_errors / count)),
            .mean_absolute_error = static_cast<Scalar>(absolute_errors / count),
            .r_squared = static_cast<Scalar>(r_squared_sum / static_cast<double>(outputs))};
}

} // namespace dl::models
