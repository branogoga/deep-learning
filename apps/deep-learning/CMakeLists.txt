add_executable(deep-learning
    src/main.cpp
    src/commands/neuron.cpp)

target_include_directories(deep-learning PRIVATE src)
target_link_libraries(deep-learning PRIVATE
    dl::models
    CLI11::CLI11
    dl::project_options)

# Short alias: `dl` is a symlink to `deep-learning` next to it in the build directory.
set(_dl_alias ${CMAKE_CURRENT_BINARY_DIR}/dl)
add_custom_command(TARGET deep-learning POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E create_symlink $<TARGET_FILE_NAME:deep-learning> ${_dl_alias}
    BYPRODUCTS ${_dl_alias}
    COMMENT "Linking alias dl -> deep-learning")

if(DL_BUILD_TESTS)
    # End-to-end smoke tests: train a neuron, save it, load it back, predict and export.
    set(_neuron_model ${CMAKE_CURRENT_BINARY_DIR}/smoke_neuron.safetensors)
    add_test(NAME cli.train_neuron
        COMMAND deep-learning train neuron --epochs 300 --noise 0 --log-every 100
                --output ${_neuron_model})
    add_test(NAME cli.predict_neuron
        COMMAND deep-learning predict neuron --model ${_neuron_model} -- -1 0 3.5)
    add_test(NAME cli.export_neuron
        COMMAND deep-learning export neuron --model ${_neuron_model}
                --output ${CMAKE_CURRENT_BINARY_DIR}/smoke_neuron.onnx)
    # The `dl` alias must behave exactly like `deep-learning`.
    add_test(NAME cli.alias_dl
        COMMAND ${_dl_alias} predict neuron --model ${_neuron_model} 3.5)

    set_tests_properties(cli.train_neuron PROPERTIES FIXTURES_SETUP neuron_model)
    set_tests_properties(cli.export_neuron PROPERTIES FIXTURES_REQUIRED neuron_model)
    # Trained on y = 2x + 1, so x = 3.5 must give ~8.
    set_tests_properties(cli.predict_neuron cli.alias_dl PROPERTIES
        FIXTURES_REQUIRED neuron_model
        PASS_REGULAR_EXPRESSION "x = 3\\.5000 -> y = (7\\.99|8\\.00)")
endif()
