#pragma once

#include <vector>

#include "dl/tensor/sparse_matrix.hpp"
#include "dl/text/vocabulary.hpp"

namespace dl::text {

/// What the input of a word is when it appears in a document.
enum class WordWeighting {
    presence, ///< 1 if the word is in the document, however often (0 otherwise)
    counts,   ///< how many times the word is in the document
};

/// One row per document, one column per vocabulary word: a [documents, vocabulary size] sparse
/// matrix. Words outside the vocabulary are ignored. Word order is lost: "not good, bad" and
/// "not bad, good" give the same row.
[[nodiscard]] SparseMatrix bag_of_words(const std::vector<Document>& documents,
                                        const Vocabulary& vocabulary, WordWeighting weighting);

} // namespace dl::text
