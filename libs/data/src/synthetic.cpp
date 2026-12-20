#include "dl/data/synthetic.hpp"

#include <stdexcept>

namespace dl::data {

Dataset1D make_linear(Index samples, const LinearSpec& spec, Rng& rng) {
    if (samples == 0) {
        throw std::invalid_argument("make_linear: samples must be > 0");
    }
    if (!(spec.x_min < spec.x_max)) {
        throw std::invalid_argument("make_linear: x_min must be < x_max");
    }
    if (spec.noise_stddev < Scalar{0}) {
        throw std::invalid_argument("make_linear: noise_stddev must be >= 0");
    }

    Dataset1D ds;
    ds.x.reserve(samples);
    ds.y.reserve(samples);
    for (Index i = 0; i < samples; ++i) {
        const Scalar x = rng.uniform(spec.x_min, spec.x_max);
        Scalar y = spec.slope * x + spec.intercept;
        if (spec.noise_stddev > Scalar{0}) { // normal_distribution requires stddev > 0
            y += rng.normal(Scalar{0}, spec.noise_stddev);
        }
        ds.x.push_back(x);
        ds.y.push_back(y);
    }
    return ds;
}

} // namespace dl::data
