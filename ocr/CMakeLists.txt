cmake_minimum_required(VERSION 3.22)
project(halomesh_ocr LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_CURRENT_BINARY_DIR)
    message(FATAL_ERROR "out-of-source build required")
endif()
if(NOT EXISTS "${CMAKE_CURRENT_BINARY_DIR}/.gitignore")
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/.gitignore" "*\n")
endif()

option(HALOMESH_OCR_AVX512BF16 "Enable Zen 5 AVX-512 BF16 VDPBF16PS microkernels" ON)
option(HALOMESH_OCR_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

find_package(Threads REQUIRED)

set(OCR_COMMON_FLAGS
    -std=c++20
    -Wall -Wextra -Werror
    -fvisibility=hidden
    -fno-math-errno -fno-trapping-math -ffp-contract=off)

if(HALOMESH_OCR_SANITIZE)
    list(APPEND OCR_COMMON_FLAGS -O1 -g -fno-omit-frame-pointer
         -fsanitize=address,undefined -fno-sanitize-recover=all)
    set(OCR_LINK_FLAGS -fsanitize=address,undefined)
else()
    list(APPEND OCR_COMMON_FLAGS -O3 -DNDEBUG)
    set(OCR_LINK_FLAGS "")
endif()

if(HALOMESH_OCR_AVX512BF16)
    list(APPEND OCR_COMMON_FLAGS -mtune=znver5
         -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512bf16 -mfma)
endif()

set(OCR_SOURCES
    src/safetensors.cpp
    src/kernels.cpp
    src/model.cpp
    src/vision.cpp
    src/llm.cpp
    src/tokenizer.cpp
    src/speculative.cpp
    src/ocr_api.cpp)

add_library(halomesh_ocr SHARED ${OCR_SOURCES})
target_include_directories(halomesh_ocr PUBLIC include PRIVATE src)
target_compile_options(halomesh_ocr PRIVATE ${OCR_COMMON_FLAGS})
target_link_options(halomesh_ocr PRIVATE ${OCR_LINK_FLAGS})
target_link_libraries(halomesh_ocr PRIVATE Threads::Threads dl)

add_library(halomesh_ocr_static STATIC ${OCR_SOURCES})
target_include_directories(halomesh_ocr_static PUBLIC include PRIVATE src)
target_compile_options(halomesh_ocr_static PRIVATE ${OCR_COMMON_FLAGS})
target_link_options(halomesh_ocr_static PRIVATE ${OCR_LINK_FLAGS})
target_link_libraries(halomesh_ocr_static PRIVATE Threads::Threads dl)

enable_testing()

function(hm_ocr_add_test name src)
    add_executable(${name} ${src})
    target_include_directories(${name} PRIVATE include src)
    target_compile_options(${name} PRIVATE ${OCR_COMMON_FLAGS})
    target_link_options(${name} PRIVATE ${OCR_LINK_FLAGS})
    target_link_libraries(${name} PRIVATE halomesh_ocr_static Threads::Threads dl)
    add_test(NAME ${name} COMMAND ${name})
    if(DEFINED ENV{HALOMESH_OCR_MODEL_DIR} AND NOT "$ENV{HALOMESH_OCR_MODEL_DIR}" STREQUAL "")
        set_tests_properties(${name} PROPERTIES
            ENVIRONMENT "HALOMESH_OCR_MODEL_DIR=$ENV{HALOMESH_OCR_MODEL_DIR}")
    endif()
endfunction()

hm_ocr_add_test(test_ocr_loader tests/test_loader.cpp)
hm_ocr_add_test(test_ocr_kernels tests/test_kernels.cpp)
hm_ocr_add_test(test_ocr_vision tests/test_vision.cpp)
hm_ocr_add_test(test_ocr_llm tests/test_llm.cpp)
hm_ocr_add_test(test_ocr_tokenizer tests/test_tokenizer.cpp)
hm_ocr_add_test(test_ocr_speculative tests/test_speculative.cpp)
hm_ocr_add_test(test_ocr_engine_e2e tests/test_engine_e2e.cpp)
