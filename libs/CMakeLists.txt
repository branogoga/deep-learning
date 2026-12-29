# Order matters only for readability; CMake resolves target links lazily.
add_subdirectory(core)           # Scalar type, random number generator (header-only)
add_subdirectory(testing)        # Test helpers, e.g. gradient checking  (header-only)
add_subdirectory(tensor)         # N-d array + math
add_subdirectory(neural-network) # Parameters and layers
add_subdirectory(loss-function)  # Loss functions and their gradients
add_subdirectory(optimizer)      # Optimizers
add_subdirectory(data)           # Dataset generators and loaders
add_subdirectory(text)           # Tokenizer, vocabulary, bag of words
add_subdirectory(image)          # PGM and PNG files, resizing, face photos
add_subdirectory(audio)          # WAV files, Fourier transform, spectrograms, Speech Commands
add_subdirectory(serialization)  # safetensors checkpoints
add_subdirectory(onnx)           # ONNX model export
add_subdirectory(plot)           # SVG line and scatter charts for the documentation
add_subdirectory(models)         # Per-model training, checkpoints and export used by the CLI
