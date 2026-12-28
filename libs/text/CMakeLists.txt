dl_add_library(text
    SOURCES
        src/tokenizer.cpp
        src/vocabulary.cpp
        src/bag_of_words.cpp
    DEPS dl::tensor)
