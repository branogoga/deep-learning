#pragma once

#include <complex>
#include <span>
#include <vector>

namespace dl::audio {

using Complex = std::complex<double>;

/// The discrete Fourier transform, straight from its definition:
///     X_k = sum over n of x_n e^(-2 pi i k n / N),   k = 0 .. N-1.
/// X_k measures how much of the frequency "k cycles per N samples" the signal contains: its size
/// is the strength, its angle the phase. N^2 multiplications.
[[nodiscard]] std::vector<Complex> discrete_fourier_transform(std::span<const Complex> signal);

/// The same numbers in N log2 N steps (the iterative radix-2 Cooley-Tukey algorithm): split the
/// sum into even and odd n, two transforms of half the length, again and again. N must be a
/// power of two (or 0); throws std::invalid_argument otherwise.
[[nodiscard]] std::vector<Complex> fast_fourier_transform(std::span<const Complex> signal);

} // namespace dl::audio
