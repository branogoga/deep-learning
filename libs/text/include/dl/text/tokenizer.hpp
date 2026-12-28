#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace dl::text {

/// Splits a text into lowercase words.
///
/// A word is a run of letters and digits, with apostrophes allowed inside it ("don't", "it's").
/// Everything else (spaces, punctuation, the HTML line breaks "<br />" of IMDB reviews) separates
/// words and is dropped. Only A-Z are lowercased; other bytes of 128 and above (accented letters
/// in UTF-8) count as letters, so "café" stays one word.
///
///     tokenize("It's NOT bad!<br /><br />9/10")  ->  {"it's", "not", "bad", "9", "10"}
[[nodiscard]] std::vector<std::string> tokenize(std::string_view text);

/// The words followed by every pair of neighboring words, joined by a space:
///     {"not", "bad", "at", "all"}  ->  {"not", "bad", "at", "all", "not bad", "bad at", "at all"}
/// Pairs ("bigrams") keep a little of the word order a bag of words throws away.
[[nodiscard]] std::vector<std::string> with_word_pairs(std::vector<std::string> words);

} // namespace dl::text
