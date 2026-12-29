dl_add_library(audio
    SOURCES
        src/wav.cpp
        src/fourier.cpp
        src/spectrogram.cpp
        src/speech_commands.cpp
    DEPS dl::tensor)
