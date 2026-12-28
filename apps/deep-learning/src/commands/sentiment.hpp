#pragma once

#include <CLI/CLI.hpp>

namespace dl::cli {

/// Registers `train sentiment` (logistic regression on bags of words of IMDB movie reviews) and
/// `predict sentiment` (score your own reviews with a saved model).
void register_sentiment_commands(CLI::App& train, CLI::App& predict);

} // namespace dl::cli
