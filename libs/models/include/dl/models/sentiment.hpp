#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "dl/neural-network/dense.hpp"
#include "dl/tensor/sparse_matrix.hpp"
#include "dl/text/bag_of_words.hpp"
#include "dl/text/vocabulary.hpp"

namespace dl::models {

/// How a text becomes the words a sentiment model counts.
struct TextFeatures {
    text::WordWeighting weighting{text::WordWeighting::presence};
    bool word_pairs{false}; ///< also count neighboring word pairs ("not good")
};

/// tokenize(text), plus the word pairs if features.word_pairs.
[[nodiscard]] text::Document text_document(std::string_view text, const TextFeatures& features);

/// Logistic regression on a bag of words: p(positive) = sigmoid(sum of the weights of the
/// review's words + bias). The vocabulary and the text features travel with the weights, since
/// the model is meaningless without them.
struct SentimentModel {
    text::Vocabulary vocabulary;
    TextFeatures features;
    neural_network::Dense layer; ///< [1, vocabulary size]

    /// The bag of words of each text: [texts, vocabulary size].
    [[nodiscard]] SparseMatrix inputs(const std::vector<std::string>& texts) const;
    /// The probability that each text is positive: [texts, 1].
    [[nodiscard]] Tensor probabilities(const std::vector<std::string>& texts) const;
};

/// Checkpoints hold "weight" and "bias" with metadata {"model": "sentiment", "format_version":
/// "1", "weighting": "presence" | "counts", "word_pairs": "0" | "1", "vocabulary": the words,
/// one per line, in index order}.
void save_sentiment(const std::filesystem::path& path, const SentimentModel& model);
/// Throws std::runtime_error if the file is not a sentiment checkpoint or doesn't fit together.
[[nodiscard]] SentimentModel load_sentiment(const std::filesystem::path& path);

} // namespace dl::models
