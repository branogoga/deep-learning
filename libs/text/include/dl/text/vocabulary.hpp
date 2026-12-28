#pragma once

#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "dl/core/types.hpp"

namespace dl::text {

using Document = std::vector<std::string>; ///< a text as its words (see tokenize)

/// Hashes std::string and std::string_view alike, so a map keyed by std::string can be searched
/// with a string_view without building a std::string for every lookup.
struct WordHash {
    using is_transparent = void;
    [[nodiscard]] std::size_t operator()(std::string_view word) const noexcept {
        return std::hash<std::string_view>{}(word);
    }
};

/// std::unordered_map from words, searchable by std::string_view.
template <typename Value>
using WordMap = std::unordered_map<std::string, Value, WordHash, std::equal_to<>>;

struct VocabularyOptions {
    /// Keep a word only if this many documents use it: rarer words can't be learned anyway, and
    /// they are most of the distinct words (Zipf's law).
    Index minimum_documents{5};
    /// Keep at most this many words, the most widely used ones. 0: no limit.
    Index maximum_size{0};
};

/// The words a model knows, each with an index: the input it feeds.
class Vocabulary {
public:
    /// From the training documents: words used by at least options.minimum_documents of them,
    /// the most widely used first (ties in alphabetical order, so the result is reproducible).
    [[nodiscard]] static Vocabulary build(const std::vector<Document>& documents,
                                          const VocabularyOptions& options);

    /// These words, in this order (word i gets index i). Throws std::invalid_argument for a
    /// repeated or empty word.
    explicit Vocabulary(std::vector<std::string> words, std::vector<Index> document_counts = {});

    [[nodiscard]] Index size() const noexcept { return words_.size(); }
    [[nodiscard]] const std::string& word(Index index) const { return words_.at(index); }
    [[nodiscard]] const std::vector<std::string>& words() const noexcept { return words_; }
    /// The index of a word, or nothing if it isn't in the vocabulary.
    [[nodiscard]] std::optional<Index> find(std::string_view word) const;
    /// How many of the training documents used word i (0 if built from a word list).
    [[nodiscard]] Index document_count(Index index) const;
    /// How many distinct words build() saw before cutting rare ones (size() otherwise).
    [[nodiscard]] Index distinct_words_seen() const noexcept { return distinct_words_seen_; }

private:
    std::vector<std::string> words_;
    std::vector<Index> document_counts_;
    Index distinct_words_seen_{0};
    WordMap<Index> indices_;
};

} // namespace dl::text
