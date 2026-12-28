#include "dl/text/tokenizer.hpp"

#include <utility>

namespace dl::text {

namespace {

bool is_word_character(unsigned char character) {
    return (character >= 'a' && character <= 'z') || (character >= 'A' && character <= 'Z') ||
           (character >= '0' && character <= '9') || character >= 128;
}

char lowercase(char character) {
    return character >= 'A' && character <= 'Z' ? static_cast<char>(character - 'A' + 'a')
                                                : character;
}

} // namespace

std::vector<std::string> tokenize(std::string_view text) {
    std::vector<std::string> words;
    std::string word;
    const auto finish_word = [&] {
        // An apostrophe ends up last only if nothing followed it ("students'"): drop it.
        while (!word.empty() && word.back() == '\'') {
            word.pop_back();
        }
        if (!word.empty()) {
            words.push_back(std::move(word));
            word.clear();
        }
    };
    for (std::size_t i = 0; i < text.size(); ++i) {
        const auto character = static_cast<unsigned char>(text[i]);
        if (is_word_character(character)) {
            word.push_back(lowercase(text[i]));
        } else if (character == '\'' && !word.empty()) {
            word.push_back('\''); // kept only if a letter follows, see finish_word
        } else {
            if (character == '<' && text.substr(i, 4) == "<br ") {
                // "<br />": skip the tag, so "br" doesn't become a word.
                const std::size_t end = text.find('>', i);
                i = end == std::string_view::npos ? text.size() : end;
            }
            finish_word();
        }
    }
    finish_word();
    return words;
}

std::vector<std::string> with_word_pairs(std::vector<std::string> words) {
    const std::size_t count = words.size();
    words.reserve(count + (count > 0 ? count - 1 : 0));
    for (std::size_t i = 0; i + 1 < count; ++i) {
        words.push_back(words[i] + ' ' + words[i + 1]);
    }
    return words;
}

} // namespace dl::text
