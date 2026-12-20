# Order matters only for readability; CMake resolves target links lazily.
add_subdirectory(core)    # Scalar type, RNG                        (header-only)
add_subdirectory(testing) # Test helpers, e.g. gradient checking    (header-only)
add_subdirectory(tensor)  # N-d array + math
add_subdirectory(nn)      # Parameters and layers
add_subdirectory(loss)    # Loss functions and their gradients
add_subdirectory(optim)   # Optimizers
add_subdirectory(data)    # Dataset generators and loaders
add_subdirectory(models)  # Per-stage model + training recipes used by the CLI
