#include "dl/audio/fourier.hpp"

#include <cmath>
#include <format>
#include <numbers>
#include <stdexcept>
#include <utility>

#include "dl/core/types.hpp"

namespace dl::audio {

std::vector<Complex> discrete_fourier_transform(std::span<const Complex> signal) {
    const Index n = signal.size();
    std::vector<Complex> result(n);
    for (Index k = 0; k < n; ++k) {
        Complex sum{0, 0};
        for (Index t = 0; t < n; ++t) {
            // (k t) mod n keeps the angle small, so cos and sin stay accurate for long signals.
            const double angle =
                -2 * std::numbers::pi * static_cast<double>((k * t) % n) / static_cast<double>(n);
            sum += signal[t] * Complex{std::cos(angle), std::sin(angle)};
        }
        result[k] = sum;
    }
    return result;
}

std::vector<Complex> fast_fourier_transform(std::span<const Complex> signal) {
    const Index n = signal.size();
    if ((n & (n - 1)) != 0) {
        throw std::invalid_argument(
            std::format("fast_fourier_transform: length {} is not a power of two", n));
    }
    std::vector<Complex> values(signal.begin(), signal.end());
    if (n < 2) {
        return values;
    }
    // Reorder by bit-reversed index: then each level combines neighbors in place.
    for (Index i = 1, j = 0; i < n; ++i) {
        Index bit = n >> 1U;
        for (; (j & bit) != 0; bit >>= 1U) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(values[i], values[j]);
        }
    }
    // Combine transforms of length `half` into transforms of length 2 half (butterflies):
    //     X_k = E_k + w^k O_k,   X_(k+half) = E_k - w^k O_k,   w = e^(-2 pi i / length).
    for (Index length = 2; length <= n; length <<= 1U) {
        const Index half = length / 2;
        for (Index k = 0; k < half; ++k) {
            const double angle =
                -2 * std::numbers::pi * static_cast<double>(k) / static_cast<double>(length);
            const Complex twiddle{std::cos(angle), std::sin(angle)};
            for (Index start = 0; start < n; start += length) {
                const Complex even = values[start + k];
                const Complex odd = twiddle * values[start + k + half];
                values[start + k] = even + odd;
                values[start + k + half] = even - odd;
            }
        }
    }
    return values;
}

} // namespace dl::audio
