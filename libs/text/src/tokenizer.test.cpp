#include "dl/text/tokenizer.hpp"

#include <gtest/gtest.h>

namespace dl::text {
namespace {

using Words = std::vector<std::string>;

TEST(Tokenizer, LowercaseWordsWithoutPunctuation) {
    EXPECT_EQ(tokenize("It's NOT bad!<br /><br />9/10"), (Words{"it's", "not", "bad", "9", "10"}));
    EXPECT_EQ(tokenize("Great movie. Great cast, great... everything"),
              (Words{"great", "movie", "great", "cast", "great", "everything"}));
}

TEST(Tokenizer, ApostrophesOnlyInsideWords) {
    EXPECT_EQ(tokenize("'Twas the students' rock'n'roll"),
              (Words{"twas", "the", "students", "rock'n'roll"}));
    EXPECT_EQ(tokenize("don't"), (Words{"don't"}));
}

TEST(Tokenizer, EdgeCases) {
    EXPECT_TRUE(tokenize("").empty());
    EXPECT_TRUE(tokenize("  ... !!! <br />").empty());
    EXPECT_EQ(tokenize("caf\xC3\xA9 au lait"), (Words{"caf\xC3\xA9", "au", "lait"})) << "UTF-8";
    EXPECT_EQ(tokenize("x<y"), (Words{"x", "y"})) << "a lone < is just punctuation";
    EXPECT_EQ(tokenize("end<br "), (Words{"end"})) << "an unclosed tag ends the text";
}

TEST(Tokenizer, WordPairs) {
    EXPECT_EQ(with_word_pairs({"not", "bad", "at", "all"}),
              (Words{"not", "bad", "at", "all", "not bad", "bad at", "at all"}));
    EXPECT_EQ(with_word_pairs({"one"}), (Words{"one"}));
    EXPECT_TRUE(with_word_pairs({}).empty());
}

} // namespace
} // namespace dl::text
