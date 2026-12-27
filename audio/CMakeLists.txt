cmake_minimum_required(VERSION 3.22)
project(halomesh_audio LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_CURRENT_BINARY_DIR)
    message(FATAL_ERROR "out-of-source build required")
endif()
if(NOT EXISTS "${CMAKE_CURRENT_BINARY_DIR}/.gitignore")
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/.gitignore" "*\n")
endif()

option(HALOMESH_BUILD_XDNA2 "Build XDNA 2 NPU audio backend plugin" ON)
option(HALOMESH_AUDIO_SANITIZE "Enable ASan and UBSan for audio targets" OFF)

set(HALOMESH_COMMON_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../common"
    CACHE PATH "Shared HaloMesh C++ common directory")
if(NOT EXISTS "${HALOMESH_COMMON_DIR}/include/halomesh_json.hpp" OR
   NOT EXISTS "${HALOMESH_COMMON_DIR}/src/safetensors.cpp")
    message(FATAL_ERROR "Missing shared HaloMesh common sources in HALOMESH_COMMON_DIR=${HALOMESH_COMMON_DIR}")
endif()

set(AUDIO_SOURCES src/audio.cpp src/mel.cpp src/wav.cpp src/validate.cpp "${HALOMESH_COMMON_DIR}/src/safetensors.cpp")
set(AUDIO_FLAGS -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fvisibility=hidden -fno-math-errno -fno-trapping-math -ffp-contract=off)
set(AUDIO_LINK_FLAGS)
if(HALOMESH_AUDIO_SANITIZE)
    list(APPEND AUDIO_FLAGS -fsanitize=address,undefined -fno-omit-frame-pointer -g)
    list(APPEND AUDIO_LINK_FLAGS -fsanitize=address,undefined)
endif()

add_library(halomesh_audio SHARED ${AUDIO_SOURCES})
target_include_directories(halomesh_audio PUBLIC include PRIVATE src "${HALOMESH_COMMON_DIR}/include")
target_compile_options(halomesh_audio PRIVATE ${AUDIO_FLAGS})
target_link_options(halomesh_audio PRIVATE ${AUDIO_LINK_FLAGS})
target_link_libraries(halomesh_audio PRIVATE dl pthread)

add_library(halomesh_audio_static STATIC ${AUDIO_SOURCES})
target_include_directories(halomesh_audio_static PUBLIC include "${HALOMESH_COMMON_DIR}/include" PRIVATE src)
target_compile_options(halomesh_audio_static PRIVATE ${AUDIO_FLAGS})
target_link_libraries(halomesh_audio_static PRIVATE dl pthread)

add_executable(halomesh_audio_cli src/main.cpp)
target_include_directories(halomesh_audio_cli PRIVATE include src)
target_compile_options(halomesh_audio_cli PRIVATE ${AUDIO_FLAGS})
target_link_options(halomesh_audio_cli PRIVATE ${AUDIO_LINK_FLAGS})
target_link_libraries(halomesh_audio_cli PRIVATE halomesh_audio_static dl pthread)

enable_testing()
add_library(mock_npu_backend SHARED tests/mock_npu_backend.cpp)
target_include_directories(mock_npu_backend PRIVATE include)
target_compile_options(mock_npu_backend PRIVATE ${AUDIO_FLAGS})
target_link_options(mock_npu_backend PRIVATE ${AUDIO_LINK_FLAGS})
set_target_properties(mock_npu_backend PROPERTIES PREFIX "" OUTPUT_NAME "mock_npu_backend")

add_executable(test_audio tests/test_audio.cpp)
target_include_directories(test_audio PRIVATE include src)
target_compile_options(test_audio PRIVATE ${AUDIO_FLAGS})
target_link_options(test_audio PRIVATE ${AUDIO_LINK_FLAGS})
target_link_libraries(test_audio PRIVATE halomesh_audio_static dl pthread)
add_dependencies(test_audio mock_npu_backend)
target_compile_definitions(test_audio PRIVATE
    HALOMESH_MOCK_BACKEND="$<TARGET_FILE:mock_npu_backend>")
add_test(NAME audio_unit COMMAND test_audio)
if(DEFINED ENV{HALOMESH_COHERE_MODEL} AND NOT "$ENV{HALOMESH_COHERE_MODEL}" STREQUAL "")
    set_tests_properties(audio_unit PROPERTIES
        ENVIRONMENT "HALOMESH_COHERE_MODEL=$ENV{HALOMESH_COHERE_MODEL}")
endif()

if(HALOMESH_BUILD_XDNA2)
    add_subdirectory(xdna2)
endif()
