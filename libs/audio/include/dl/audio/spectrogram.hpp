#pragma once

#include <span>
#include <vector>

#include "dl/audio/wav.hpp"
#include "dl/core/types.hpp"
#include "dl/tensor/tensor.hpp"

namespace dl::audio {

/// The Hann window w_n = 0.5 - 0.5 cos(2 pi n / length): 0 at the start, 1 in the middle. A
/// frame multiplied by it fades in and out, so its ends don't look like a jump to the Fourier
/// transform (which treats the frame as if it repeated forever).
[[nodiscard]] std::vector<double> hann_window(Index length);

/// The power |X_k|^2 of frequencies k = 0 .. fft_size / 2 of a real frame, zero-padded to
/// fft_size (a power of two, at least the frame's length). Frequency k is
/// k * sample_rate / fft_size hertz. Throws std::invalid_argument for a bad fft_size.
[[nodiscard]] std::vector<double> power_spectrum(std::span<const double> frame, Index fft_size);

struct SpectrogramOptions {
    Index frame_length{400}; ///< 25 ms at 16 kHz
    Index hop_length{160};   ///< 10 ms: frames overlap
    Index fft_size{512};
};

/// The power spectrum of each Hann-windowed frame: [frames, fft_size / 2 + 1], one row every
/// hop_length samples, 1 + (samples - frame_length) / hop_length rows. Throws
/// std::invalid_argument if the sound is shorter than one frame.
[[nodiscard]] Tensor spectrogram(const Sound& sound, const SpectrogramOptions& options = {});

/// The mel scale, 2595 log10(1 + hertz / 700): equal steps in mel sound like equal steps in
/// pitch. 1000 Hz is 1000 mel; above that, the scale compresses.
[[nodiscard]] double hertz_to_mel(double hertz);
[[nodiscard]] double mel_to_hertz(double mel);

/// Triangular filters [bands, fft_size / 2 + 1]: band b rises from 0 at the center frequency of
/// band b - 1 to 1 at its own and falls back to 0 at band b + 1's, with the centers spaced
/// evenly in mel from minimum_hertz to maximum_hertz (0: half the sample rate). Narrow at low
/// frequencies, wide at high ones, like the ear's resolution.
[[nodiscard]] Tensor mel_filterbank(Index bands, int sample_rate, Index fft_size,
                                    double minimum_hertz = 0, double maximum_hertz = 0);

/// ln(1e-6 + the spectrogram's power in each mel band): [frames, bands]. The logarithm turns
/// "ten times louder" into "a step of 2.3", closer to how loudness is heard, and keeps quiet
/// sounds from vanishing next to loud ones.
[[nodiscard]] Tensor log_mel_spectrogram(const Sound& sound, Index bands = 40,
                                         const SpectrogramOptions& options = {});

} // namespace dl::audio
