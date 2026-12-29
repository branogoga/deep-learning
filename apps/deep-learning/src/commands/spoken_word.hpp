#pragma once

#include <filesystem>

#include <CLI/CLI.hpp>

namespace dl::cli {

/// Registers `train spoken-word` (is this one-second clip the word "yes" or "no"?), `predict
/// spoken-word` and `spectrogram` (draw the log-mel spectrogram of a WAV file).
void register_spoken_word_commands(CLI::App& app, CLI::App& train, CLI::App& predict);

/// The figures of the sound chapter: spectral leakage with and without a window (always), and
/// the spectrograms of one speaker saying "yes" and "no" (if the Speech Commands data exist).
void generate_sound_figures(const std::filesystem::path& directory,
                            const std::filesystem::path& speech_data);

} // namespace dl::cli
