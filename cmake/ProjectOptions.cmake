# dl::project_options: warnings, sanitizers and debug checks applied to every first-party target.
add_library(dl_project_options INTERFACE)
add_library(dl::project_options ALIAS dl_project_options)

target_compile_options(dl_project_options INTERFACE
    -Wall
    -Wextra
    -Wpedantic
    -Wshadow
    -Wconversion
    -Wsign-conversion
    -Wnon-virtual-dtor
    -Wold-style-cast
    -Woverloaded-virtual
    -Wnull-dereference
    $<$<BOOL:${DL_WARNINGS_AS_ERRORS}>:-Werror>)

# Bounds-checked operator[] etc. in libstdc++ for Debug builds.
target_compile_definitions(dl_project_options INTERFACE
    $<$<CONFIG:Debug>:_GLIBCXX_ASSERTIONS>)

if(DL_ENABLE_SANITIZERS)
    set(_dl_sanitizer_flags -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
    target_compile_options(dl_project_options INTERFACE ${_dl_sanitizer_flags})
    target_link_options(dl_project_options INTERFACE ${_dl_sanitizer_flags})
endif()
