#include "dl/text/vocabulary.hpp"

#include <algorithm>
#include <format>
#include <stdexcept>
#include <utility>

namespace dl::text {

Vocabulary Vocabulary::build(const std::vector<Document>& documents,
                             const VocabularyOptions& options) {
    // In how many documents each word appears (a word used ten times in one review counts once).
    // Each word also remembers the last document that counted it, so one hash lookup per word
    // does both jobs.
    struct Seen {
        Index documents{0};
        Index last_document{0};
    };
    WordMap<Seen> counts;
    for (Index index = 0; index < documents.size(); ++index) {
        for (const std::string& word : documents[index]) {
            auto found = counts.find(std::string_view{word});
            if (found == counts.end()) {
                counts.emplace(word, Seen{.documents = 1, .last_document = index});
            } else if (found->second.last_document != index) {
                ++found->second.documents;
                found->second.last_document = index;
            }
        }
    }
    std::vector<std::pair<std::string, Index>> kept;
    for (const auto& [word, seen] : counts) {
        if (seen.documents >= options.minimum_documents) {
            kept.emplace_back(word, seen.documents);
        }
    }
    std::ranges::sort(kept, [](const auto& first, const auto& second) {
        return first.second != second.second ? first.second > second.second
                                             : first.first < second.first;
    });
    if (options.maximum_size > 0 && kept.size() > options.maximum_size) {
        kept.resize(options.maximum_size);
    }
    std::vector<std::string> words;
    std::vector<Index> document_counts;
    words.reserve(kept.size());
    document_counts.reserve(kept.size());
    for (auto& [word, count] : kept) {
        words.push_back(std::move(word));
        document_counts.push_back(count);
    }
    Vocabulary vocabulary{std::move(words), std::move(document_counts)};
    vocabulary.distinct_words_seen_ = counts.size();
    return vocabulary;
}

Vocabulary::Vocabulary(std::vector<std::string> words, std::vector<Index> document_counts)
    : words_{std::move(words)}, document_counts_{std::move(document_counts)} {
    if (document_counts_.empty()) {
        document_counts_.assign(words_.size(), 0);
    }
    if (document_counts_.size() != words_.size()) {
        throw std::invalid_argument(std::format("Vocabulary: {} words but {} document counts",
                                                words_.size(), document_counts_.size()));
    }
    distinct_words_seen_ = words_.size();
    indices_.reserve(words_.size());
    for (Index index = 0; index < words_.size(); ++index) {
        if (words_[index].empty()) {
            throw std::invalid_argument(std::format("Vocabulary: word {} is empty", index));
        }
        if (!indices_.emplace(words_[index], index).second) {
            throw std::invalid_argument(
                std::format("Vocabulary: '{}' appears twice", words_[index]));
        }
    }
}

std::optional<Index> Vocabulary::find(std::string_view word) const {
    const auto found = indices_.find(word);
    if (found == indices_.end()) {
        return std::nullopt;
    }
    return found->second;
}

Index Vocabulary::document_count(Index index) const {
    return document_counts_.at(index);
}

} // namespace dl::text
