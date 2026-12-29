#include "dl/audio/speech_commands.hpp"

#include <algorithm>
#include <cstdint>
#include <format>
#include <stdexcept>

namespace dl::audio {

std::vector<SpokenWord> load_speech_commands(const std::filesystem::path& directory,
                                             const std::vector<std::string>& words) {
    std::vector<SpokenWord> clips;
    for (const std::string& word : words) {
        const std::filesystem::path folder = directory / word;
        if (!std::filesystem::is_directory(folder)) {
            throw std::runtime_error(
                std::format("load_speech_commands: no folder '{}'", folder.string()));
        }
        std::vector<std::filesystem::path> files;
        for (const auto& entry : std::filesystem::directory_iterator(folder)) {
            if (entry.path().extension() == ".wav") {
                files.push_back(entry.path());
            }
        }
        std::ranges::sort(files);
        for (const std::filesystem::path& file : files) {
            const std::string name = file.filename().string();
            clips.push_back(
                {.word = word, .speaker = name.substr(0, name.find('_')), .sound = read_wav(file)});
        }
    }
    return clips;
}

std::vector<std::string> speech_command_words(const std::filesystem::path& directory) {
    std::vector<std::string> words;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        const std::string name = entry.path().filename().string();
        if (entry.is_directory() && !name.starts_with("_")) {
            words.push_back(name);
        }
    }
    std::ranges::sort(words);
    return words;
}

bool speaker_in_test(std::string_view speaker, Index every) {
    std::uint64_t hash = 14695981039346656037ULL;
    for (const char c : speaker) {
        hash ^= static_cast<std::uint8_t>(c);
        hash *= 1099511628211ULL;
    }
    return every > 0 && hash % every == 0;
}

} // namespace dl::audio
