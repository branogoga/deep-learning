#include "dl/text/bag_of_words.hpp"

#include <algorithm>
#include <utility>

namespace dl::text {

SparseMatrix bag_of_words(const std::vector<Document>& documents, const Vocabulary& vocabulary,
                          WordWeighting weighting) {
    // Built row by row straight into the compressed layout: sort each document's word indices,
    // then store each distinct one with its count (or 1).
    std::vector<Index> row_offsets{0};
    std::vector<Index> columns;
    std::vector<Scalar> values;
    std::vector<Index> found;
    row_offsets.reserve(documents.size() + 1);
    for (const Document& document : documents) {
        found.clear();
        for (const std::string& word : document) {
            if (const auto column = vocabulary.find(word)) {
                found.push_back(*column);
            }
        }
        std::ranges::sort(found);
        for (Index i = 0; i < found.size();) {
            Index end = i;
            while (end < found.size() && found[end] == found[i]) {
                ++end;
            }
            columns.push_back(found[i]);
            values.push_back(weighting == WordWeighting::counts ? static_cast<Scalar>(end - i)
                                                                : Scalar{1});
            i = end;
        }
        row_offsets.push_back(columns.size());
    }
    return SparseMatrix::from_compressed_rows(documents.size(), vocabulary.size(),
                                              std::move(row_offsets), std::move(columns),
                                              std::move(values));
}

} // namespace dl::text
