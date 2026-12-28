#include "dl/text/vocabulary.hpp"

#include <stdexcept>

#include <gtest/gtest.h>

#include "dl/text/bag_of_words.hpp"

namespace dl::text {
namespace {

// Four tiny "reviews". "great" is in 3 documents, "movie" in 2 (twice in the first), "bad" 2,
// "boring" and "fun" 1 each.
const std::vector<Document> kDocuments{{"great", "movie", "great", "movie"},
                                       {"bad", "movie"},
                                       {"great", "fun"},
                                       {"great", "bad", "boring"}};

TEST(Vocabulary, KeepsWordsUsedByEnoughDocumentsMostUsedFirst) {
    const Vocabulary vocabulary = Vocabulary::build(kDocuments, {.minimum_documents = 2});
    // "bad" and "movie" are both in 2 documents: alphabetical order breaks the tie.
    EXPECT_EQ(vocabulary.words(), (std::vector<std::string>{"great", "bad", "movie"}));
    EXPECT_EQ(vocabulary.document_count(0), 3U);
    EXPECT_EQ(vocabulary.document_count(2), 2U) << "twice in one document counts once";
    EXPECT_EQ(vocabulary.find("movie"), 2U);
    EXPECT_FALSE(vocabulary.find("fun").has_value());

    const Vocabulary all = Vocabulary::build(kDocuments, {.minimum_documents = 1});
    EXPECT_EQ(all.size(), 5U);
    const Vocabulary capped =
        Vocabulary::build(kDocuments, {.minimum_documents = 1, .maximum_size = 2});
    EXPECT_EQ(capped.words(), (std::vector<std::string>{"great", "bad"}));
}

TEST(Vocabulary, RejectsRepeatedOrEmptyWords) {
    EXPECT_THROW(Vocabulary({"a", "b", "a"}), std::invalid_argument);
    EXPECT_THROW(Vocabulary({"a", ""}), std::invalid_argument);
    EXPECT_THROW(Vocabulary({"a"}, {1, 2}), std::invalid_argument);
}

TEST(BagOfWords, CountsOrPresencePerDocument) {
    const Vocabulary vocabulary = Vocabulary::build(kDocuments, {.minimum_documents = 2});
    // Columns: great, bad, movie. "fun" and "boring" are unknown and ignored.
    const SparseMatrix counts = bag_of_words(kDocuments, vocabulary, WordWeighting::counts);
    EXPECT_EQ(counts.to_dense(), Tensor({4, 3}, {2, 0, 2, 0, 1, 1, 1, 0, 0, 1, 1, 0}));
    const SparseMatrix presence = bag_of_words(kDocuments, vocabulary, WordWeighting::presence);
    EXPECT_EQ(presence.to_dense(), Tensor({4, 3}, {1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 1, 0}));
    EXPECT_EQ(presence.non_zeros(), 7U);
}

TEST(BagOfWords, WordOrderIsLost) {
    const Vocabulary vocabulary{{"not", "good", "bad"}};
    const SparseMatrix rows = bag_of_words({{"not", "good", "bad"}, {"not", "bad", "good"}},
                                           vocabulary, WordWeighting::counts);
    EXPECT_EQ(select_rows(rows, std::vector<Index>{0}), select_rows(rows, std::vector<Index>{1}));
}

} // namespace
} // namespace dl::text
