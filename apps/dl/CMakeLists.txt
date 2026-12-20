add_executable(dl
    src/main.cpp
    src/model_io.cpp
    src/commands/neuron.cpp)

target_include_directories(dl PRIVATE src)
target_link_libraries(dl PRIVATE
    dl::models
    CLI11::CLI11
    nlohmann_json::nlohmann_json
    dl::project_options)

if(DL_BUILD_TESTS)
    # End-to-end smoke test: train a neuron, save it, load it back and predict.
    set(_neuron_model ${CMAKE_CURRENT_BINARY_DIR}/smoke_neuron.json)
    add_test(NAME cli.train_neuron
        COMMAND dl train neuron --epochs 300 --noise 0 --log-every 100 --out ${_neuron_model})
    add_test(NAME cli.predict_neuron
        COMMAND dl predict neuron --model ${_neuron_model} -- -1 0 3.5)
    set_tests_properties(cli.train_neuron PROPERTIES FIXTURES_SETUP neuron_model)
    set_tests_properties(cli.predict_neuron PROPERTIES
        FIXTURES_REQUIRED neuron_model
        # Trained on y = 2x + 1, so x = 3.5 must give ~8.
        PASS_REGULAR_EXPRESSION "x = 3\\.5000 -> y = (7\\.99|8\\.00)")
endif()
