# dl_add_library(<name> [SOURCES ...] [DEPS ...] [PRIVATE_DEPS ...] [TEST_DEPS ...])
#
# Creates target dl_<name> with alias dl::<name> and public include dir <current>/include.
# DEPS are public (used in headers), PRIVATE_DEPS only in sources.
# Without SOURCES the library is header-only (INTERFACE).
#
# Tests live next to the code they test: every src/**/*.test.cpp is compiled into the test
# executable dl_<name>_tests, linked against dl::<name>, dl::testing and TEST_DEPS.
function(dl_add_library name)
    cmake_parse_arguments(ARG "" "" "SOURCES;DEPS;PRIVATE_DEPS;TEST_DEPS" ${ARGN})
    set(target dl_${name})

    if(ARG_SOURCES)
        add_library(${target} ${ARG_SOURCES})
        target_include_directories(${target} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_link_libraries(${target}
            PUBLIC ${ARG_DEPS}
            PRIVATE ${ARG_PRIVATE_DEPS} dl::project_options)
    else()
        add_library(${target} INTERFACE)
        target_include_directories(${target} INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_link_libraries(${target} INTERFACE ${ARG_DEPS})
    endif()

    add_library(dl::${name} ALIAS ${target})

    if(DL_BUILD_TESTS)
        file(GLOB_RECURSE test_sources CONFIGURE_DEPENDS
            ${CMAKE_CURRENT_SOURCE_DIR}/src/*.test.cpp)
        if(test_sources)
            dl_add_test(${target}_tests
                SOURCES ${test_sources}
                DEPS dl::${name} ${ARG_TEST_DEPS})
        endif()
    endif()
endfunction()

# dl_add_test(<name> SOURCES ... [DEPS ...])
#
# GTest executable registered with CTest.
function(dl_add_test name)
    cmake_parse_arguments(ARG "" "" "SOURCES;DEPS" ${ARGN})
    add_executable(${name} ${ARG_SOURCES})
    target_link_libraries(${name} PRIVATE
        ${ARG_DEPS} dl::testing GTest::gtest_main dl::project_options)
    gtest_discover_tests(${name} DISCOVERY_MODE PRE_TEST)
endfunction()
