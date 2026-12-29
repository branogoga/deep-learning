#include "dl/audio/fourier.hpp"

#include <cmath>
#include <numbers>
#include <stdexcept>

#include <gtest/gtest.h>

#include "dl/core/random_number_generator.hpp"

namespace dl::audio {
namespace {

void expect_near(Complex actual, Complex expected, double tolerance = 1e-9) {
    EXPECT_NEAR(actual.real(), expected.real(), tolerance);
    EXPECT_NEAR(actual.imag(), expected.imag(), tolerance);
}

TEST(Fourier, WorkedExampleOfFourSamples) {
    // x = 1, 2, 3, 4. X_0 = 10 (the sum), X_2 = 1 - 2 + 3 - 4 = -2 (alternating signs), and
    // X_1 = 1 - 2i - 3 + 4i = -2 + 2i (the powers of e^(-i pi / 2) = -i), X_3 its conjugate.
    const std::vector<Complex> signal{1, 2, 3, 4};
    for (const auto& transform :
         {discrete_fourier_transform(signal), fast_fourier_transform(signal)}) {
        expect_near(transform[0], {10, 0});
        expect_near(transform[1], {-2, 2});
        expect_near(transform[2], {-2, 0});
        expect_near(transform[3], {-2, -2});
    }
}

TEST(Fourier, ImpulseAndCosine) {
    // A single click contains every frequency equally.
    std::vector<Complex> impulse(8, 0);
    impulse[0] = 1;
    for (const Complex& value : fast_fourier_transform(impulse)) {
        expect_near(value, {1, 0});
    }
    // cos(2 pi 3 n / 16) = (e^(+) + e^(-)) / 2: N / 2 = 8 at k = 3 and at k = 16 - 3, 0 elsewhere.
    std::vector<Complex> cosine(16);
    for (Index n = 0; n < 16; ++n) {
        cosine[n] = std::cos(2 * std::numbers::pi * 3 * static_cast<double>(n) / 16);
    }
    const std::vector<Complex> transform = fast_fourier_transform(cosine);
    for (Index k = 0; k < 16; ++k) {
        expect_near(transform[k], {(k == 3 || k == 13) ? 8.0 : 0.0, 0});
    }
}

TEST(Fourier, FastEqualsDefinitionAndKeepsTheEnergy) {
    RandomNumberGenerator random_number_generator{3};
    std::vector<Complex> signal(64);
    for (Complex& value : signal) {
        value = {random_number_generator.uniform(-1, 1), random_number_generator.uniform(-1, 1)};
    }
    const std::vector<Complex> slow = discrete_fourier_transform(signal);
    const std::vector<Complex> fast = fast_fourier_transform(signal);
    double energy = 0;
    double spectrum_energy = 0;
    for (Index k = 0; k < 64; ++k) {
        expect_near(fast[k], slow[k], 1e-9);
        energy += std::norm(signal[k]);
        spectrum_energy += std::norm(fast[k]);
    }
    // Parseval: the energy of the signal is the energy of the spectrum, divided by N.
    EXPECT_NEAR(energy, spectrum_energy / 64, 1e-9);
}

TEST(Fourier, FastNeedsAPowerOfTwo) {
    EXPECT_THROW((void)fast_fourier_transform(std::vector<Complex>(12)), std::invalid_argument);
    EXPECT_TRUE(fast_fourier_transform(std::vector<Complex>{}).empty());
    EXPECT_EQ(fast_fourier_transform(std::vector<Complex>{5})[0], Complex(5, 0));
}

} // namespace
} // namespace dl::audio
