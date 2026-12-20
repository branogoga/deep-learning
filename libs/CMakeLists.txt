# Order matters only for readability; CMake resolves target links lazily.
add_subdirectory(core)           # Scalar type, RNG                      (header-only)
add_subdirectory(testing)        # Test helpers, e.g. gradient checking  (header-only)
add_subdirectory(tensor)         # N-d array + math
add_subdirectory(neural-network) # Parameters and layers
add_subdirectory(loss-function)  # Loss functions and their gradients
add_subdirectory(optimizer)      # Optimizers
add_subdirectory(data)           # Dataset generators and loaders
add_subdirectory(io)             # safetensors checkpoints
add_subdirectory(onnx)           # ONNX model export
add_subdirectory(models)         # Per-stage training, checkpoints and export used by the CLI
