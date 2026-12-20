#include "dl/data/synthetic.hpp"

#include <stdexcept>

namespace dl::data {

Dataset1D make_linear(Index samples, const LinearSpecification& specification,
                      RandomNumberGenerator& random_number_generator) {
    if (samples == 0) {
        throw std::invalid_argument("make_linear: samples must be > 0");
    }
    if (!(specification.x_min < specification.x_max)) {
        throw std::invalid_argument("make_linear: x_min must be < x_max");
    }
    if (specification.noise_standard_deviation < Scalar{0}) {
        throw std::invalid_argument("make_linear: noise_standard_deviation must be >= 0");
    }

    Dataset1D dataset;
    dataset.x.reserve(samples);
    dataset.y.reserve(samples);
    for (Index i = 0; i < samples; ++i) {
        const Scalar x = random_number_generator.uniform(specification.x_min, specification.x_max);
        Scalar y = specification.slope * x + specification.intercept;
        if (specification.noise_standard_deviation >
            Scalar{0}) { // normal_distribution requires stddev > 0
            y += random_number_generator.normal(Scalar{0}, specification.noise_standard_deviation);
        }
        dataset.x.push_back(x);
        dataset.y.push_back(y);
    }
    return dataset;
}

} // namespace dl::data
