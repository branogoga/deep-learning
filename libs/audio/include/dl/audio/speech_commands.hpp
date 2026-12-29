#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "dl/audio/wav.hpp"
#include "dl/core/types.hpp"

namespace dl::audio {

/// One recording of the Speech Commands data (Warden, 2018): a one-second clip of one word.
struct SpokenWord {
    std::string word;    ///< the folder it came from: "yes", "no", ...
    std::string speaker; ///< the anonymous speaker id, the start of the file name
    Sound sound;
};

/// The clips of the given words from directory/<word>/<speaker>_nohash_<n>.wav, each word's
/// files in name order. Throws std::runtime_error for a missing folder or a bad file.
[[nodiscard]] std::vector<SpokenWord> load_speech_commands(const std::filesystem::path& directory,
                                                           const std::vector<std::string>& words);

/// The word folders of the directory (not starting with "_"), in name order.
[[nodiscard]] std::vector<std::string> speech_command_words(const std::filesystem::path& directory);

/// Whether a speaker belongs to the test set: about one speaker in `every`, decided by a fixed
/// hash of the id (FNV-1a), so that all clips of one voice land on the same side, the same way
/// on every computer. Testing on new voices is the honest question; testing on voices the model
/// has heard would flatter it.
[[nodiscard]] bool speaker_in_test(std::string_view speaker, Index every = 5);

} // namespace dl::audio
