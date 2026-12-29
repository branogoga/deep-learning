#include "dl/audio/spectrogram.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <numbers>
#include <stdexcept>

#include "dl/audio/fourier.hpp"

namespace dl::audio {

std::vector<double> hann_window(Index length) {
    std::vector<double> window(length);
    for (Index n = 0; n < length; ++n) {
        window[n] = 0.5 - 0.5 * std::cos(2 * std::numbers::pi * static_cast<double>(n) /
                                         static_cast<double>(length));
    }
    return window;
}

std::vector<double> power_spectrum(std::span<const double> frame, Index fft_size) {
    if (fft_size < frame.size() || fft_size == 0 || (fft_size & (fft_size - 1)) != 0) {
        throw std::invalid_argument(std::format(
            "power_spectrum: fft_size {} must be a power of two of at least the frame's {} "
            "samples",
            fft_size, frame.size()));
    }
    std::vector<Complex> padded(fft_size, Complex{0, 0});
    std::ranges::copy(frame, padded.begin());
    const std::vector<Complex> transform = fast_fourier_transform(padded);
    std::vector<double> power(fft_size / 2 + 1);
    for (Index k = 0; k < power.size(); ++k) {
        power[k] = std::norm(transform[k]);
    }
    return power;
}

Tensor spectrogram(const Sound& sound, const SpectrogramOptions& options) {
    const Index samples = sound.samples.size();
    if (options.frame_length == 0 || options.hop_length == 0 || samples < options.frame_length) {
        throw std::invalid_argument(std::format(
            "spectrogram: need at least one frame of {} samples (hop {}), got {} samples",
            options.frame_length, options.hop_length, samples));
    }
    const Index frames = 1 + (samples - options.frame_length) / options.hop_length;
    const Index bins = options.fft_size / 2 + 1;
    const std::vector<double> window = hann_window(options.frame_length);
    Tensor result({frames, bins});
    std::vector<double> frame(options.frame_length);
    for (Index f = 0; f < frames; ++f) {
        const Index start = f * options.hop_length;
        for (Index n = 0; n < options.frame_length; ++n) {
            frame[n] = window[n] * sound.samples[start + n];
        }
        const std::vector<double> power = power_spectrum(frame, options.fft_size);
        for (Index k = 0; k < bins; ++k) {
            result(f, k) = static_cast<Scalar>(power[k]);
        }
    }
    return result;
}

double hertz_to_mel(double hertz) {
    return 2595.0 * std::log10(1.0 + hertz / 700.0);
}

double mel_to_hertz(double mel) {
    return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0);
}

Tensor mel_filterbank(Index bands, int sample_rate, Index fft_size, double minimum_hertz,
                      double maximum_hertz) {
    if (maximum_hertz == 0) {
        maximum_hertz = sample_rate / 2.0;
    }
    if (bands == 0 || fft_size == 0 || !(0 <= minimum_hertz && minimum_hertz < maximum_hertz)) {
        throw std::invalid_argument(std::format(
            "mel_filterbank: need bands > 0 and 0 <= {} < {} Hz", minimum_hertz, maximum_hertz));
    }
    // bands + 2 edges, evenly spaced in mel: band b spans edges b .. b + 2, peaking at b + 1.
    const double low = hertz_to_mel(minimum_hertz);
    const double high = hertz_to_mel(maximum_hertz);
    std::vector<double> edges(bands + 2);
    for (Index i = 0; i < edges.size(); ++i) {
        edges[i] = mel_to_hertz(low + (high - low) * static_cast<double>(i) /
                                          static_cast<double>(bands + 1));
    }
    const Index bins = fft_size / 2 + 1;
    Tensor filters({bands, bins});
    for (Index b = 0; b < bands; ++b) {
        for (Index k = 0; k < bins; ++k) {
            const double hertz =
                static_cast<double>(k) * sample_rate / static_cast<double>(fft_size);
            const double rising = (hertz - edges[b]) / (edges[b + 1] - edges[b]);
            const double falling = (edges[b + 2] - hertz) / (edges[b + 2] - edges[b + 1]);
            filters(b, k) = static_cast<Scalar>(std::max(0.0, std::min(rising, falling)));
        }
    }
    return filters;
}

Tensor log_mel_spectrogram(const Sound& sound, Index bands, const SpectrogramOptions& options) {
    const Tensor power = spectrogram(sound, options);
    const Tensor filters = mel_filterbank(bands, sound.sample_rate, options.fft_size);
    Tensor result = matmul(power, transpose(filters)); // [frames, bands]
    for (Scalar& value : result.data()) {
        value = static_cast<Scalar>(std::log(1e-6 + static_cast<double>(value)));
    }
    return result;
}

} // namespace dl::audio
