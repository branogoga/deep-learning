#pragma once

#include <cstdint>
#include <random>

#include "dl/core/types.hpp"

namespace dl {

/// Seeded random number source. Pass it explicitly to anything that needs randomness
/// so that every run (and every test) is reproducible from a single seed.
///
/// Note: std distributions are implementation-defined, so sequences are reproducible
/// for a given standard library, not across standard libraries.
class RandomNumberGenerator {
public:
    explicit RandomNumberGenerator(std::uint64_t seed = 42) : engine_(seed) {}

    Scalar uniform(Scalar lo, Scalar hi) {
        return std::uniform_real_distribution<Scalar>(lo, hi)(engine_);
    }

    Scalar normal(Scalar mean, Scalar standard_deviation) {
        return std::normal_distribution<Scalar>(mean, standard_deviation)(engine_);
    }

    std::mt19937_64& engine() noexcept { return engine_; }

private:
    std::mt19937_64 engine_;
};

} // namespace dl
