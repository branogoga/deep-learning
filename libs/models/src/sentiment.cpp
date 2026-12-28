#include "dl/models/sentiment.hpp"

#include <format>
#include <stdexcept>
#include <utility>

#include "checkpoint.hpp"
#include "dl/models/logistic_regression.hpp"
#include "dl/text/tokenizer.hpp"

namespace dl::models {

namespace {

constexpr const char* kModelName = "sentiment";
constexpr const char* kFormatVersion = "1";

std::string join_lines(const std::vector<std::string>& words) {
    std::string joined;
    for (const std::string& word : words) {
        joined += word;
        joined += '\n';
    }
    return joined;
}

std::vector<std::string> split_lines(const std::string& text) {
    std::vector<std::string> lines;
    std::size_t start = 0;
    while (start < text.size()) {
        const std::size_t end = text.find('\n', start);
        lines.push_back(text.substr(start, end - start));
        start = end == std::string::npos ? text.size() : end + 1;
    }
    return lines;
}

std::string require_metadata(const serialization::Metadata& metadata, const std::string& key,
                             const std::filesystem::path& path) {
    const auto found = metadata.find(key);
    if (found == metadata.end()) {
        throw std::runtime_error(
            std::format("'{}': sentiment checkpoint without '{}'", path.string(), key));
    }
    return found->second;
}

} // namespace

text::Document text_document(std::string_view text, const TextFeatures& features) {
    text::Document words = text::tokenize(text);
    return features.word_pairs ? text::with_word_pairs(std::move(words)) : words;
}

SparseMatrix SentimentModel::inputs(const std::vector<std::string>& texts) const {
    std::vector<text::Document> documents;
    documents.reserve(texts.size());
    for (const std::string& text : texts) {
        documents.push_back(text_document(text, features));
    }
    return text::bag_of_words(documents, vocabulary, features.weighting);
}

Tensor SentimentModel::probabilities(const std::vector<std::string>& texts) const {
    return predict_probabilities(layer, inputs(texts));
}

void save_sentiment(const std::filesystem::path& path, const SentimentModel& model) {
    if (model.layer.inputs() != model.vocabulary.size() || model.layer.outputs() != 1) {
        throw std::invalid_argument(
            std::format("save_sentiment: layer {} -> {} doesn't fit a vocabulary of {} words",
                        model.layer.inputs(), model.layer.outputs(), model.vocabulary.size()));
    }
    serialization::save_safetensors(
        path, {{"weight", model.layer.weight().value}, {"bias", model.layer.bias().value}},
        {{"model", kModelName},
         {"format_version", kFormatVersion},
         {"weighting",
          model.features.weighting == text::WordWeighting::counts ? "counts" : "presence"},
         {"word_pairs", model.features.word_pairs ? "1" : "0"},
         {"vocabulary", join_lines(model.vocabulary.words())}});
}

SentimentModel load_sentiment(const std::filesystem::path& path) {
    serialization::Safetensors file = detail::load_checkpoint(path, kModelName, kFormatVersion);
    text::Vocabulary vocabulary{split_lines(require_metadata(file.metadata, "vocabulary", path))};
    const std::string weighting = require_metadata(file.metadata, "weighting", path);
    if (weighting != "counts" && weighting != "presence") {
        throw std::runtime_error(
            std::format("'{}': unknown word weighting '{}'", path.string(), weighting));
    }
    const TextFeatures features{.weighting = weighting == "counts" ? text::WordWeighting::counts
                                                                   : text::WordWeighting::presence,
                                .word_pairs =
                                    require_metadata(file.metadata, "word_pairs", path) == "1"};
    const Index words = vocabulary.size();
    neural_network::Dense layer{
        detail::require_tensor(file.tensors, kModelName, "weight", {1, words}),
        detail::require_tensor(file.tensors, kModelName, "bias", {1})};
    return SentimentModel{
        .vocabulary = std::move(vocabulary), .features = features, .layer = std::move(layer)};
}

} // namespace dl::models
