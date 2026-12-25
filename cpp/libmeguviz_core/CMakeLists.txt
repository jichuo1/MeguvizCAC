cmake_minimum_required(VERSION 3.16)
project(libmeguviz_core VERSION 1.5.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(MEGUVIZ_BUILD_SHARED "Build shared library instead of static" OFF)
option(MEGUVIZ_BUILD_TESTS "Build C++20 parity test harness" ON)

set(MEGUVIZ_SOURCES
    src/mgvz9_loader.cpp
    src/charlm_v150.cpp
    src/text_features.cpp
    src/ort_dynamic.cpp
    src/meguviz_core.cpp
)

if(MEGUVIZ_BUILD_SHARED)
    add_library(meguviz_core SHARED ${MEGUVIZ_SOURCES})
    target_compile_definitions(meguviz_core PRIVATE MEGUVIZ_BUILDING_DLL=1)
else()
    add_library(meguviz_core STATIC ${MEGUVIZ_SOURCES})
    target_compile_definitions(meguviz_core PUBLIC MEGUVIZ_STATIC=1)
endif()

target_include_directories(meguviz_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

if(MSVC)
    target_compile_options(meguviz_core PRIVATE /W4 /utf-8 /EHsc $<$<CONFIG:Release>:/O2>)
    target_compile_definitions(meguviz_core PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
else()
    target_compile_options(meguviz_core PRIVATE -Wall -Wextra -Wno-unused-parameter $<$<CONFIG:Release>:-O3>)
    if(UNIX AND NOT APPLE)
        target_link_libraries(meguviz_core PRIVATE dl)
    endif()
endif()

if(MEGUVIZ_BUILD_TESTS)
    add_executable(test_meguviz_core tests/test_meguviz_core.cpp)
    target_link_libraries(test_meguviz_core PRIVATE meguviz_core)
    if(MSVC)
        target_compile_options(test_meguviz_core PRIVATE /W4 /utf-8 /EHsc $<$<CONFIG:Release>:/O2>)
        target_compile_definitions(test_meguviz_core PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
    else()
        target_compile_options(test_meguviz_core PRIVATE -Wall -Wextra $<$<CONFIG:Release>:-O3>)
    endif()
endif()
