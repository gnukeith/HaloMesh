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

set(HALOMESH_COMMON_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../common"
    CACHE PATH "Shared HaloMesh C++ common directory")
if(NOT EXISTS "${HALOMESH_COMMON_DIR}/include/halomesh_json.hpp" OR
   NOT EXISTS "${HALOMESH_COMMON_DIR}/src/safetensors.cpp")
    message(FATAL_ERROR "Missing shared HaloMesh common sources in HALOMESH_COMMON_DIR=${HALOMESH_COMMON_DIR}")
endif()

set(OCR_SOURCES
    "${HALOMESH_COMMON_DIR}/src/safetensors.cpp"
    src/safetensors.cpp
    src/kernels.cpp
    src/model.cpp
    src/vision.cpp
    src/llm.cpp
    src/tokenizer.cpp
    src/speculative.cpp
    src/crop_plan.cpp
    src/crop_batch.cpp
    src/crop_distributor.cpp
    src/ocr_api.cpp)

add_library(halomesh_ocr_objects OBJECT ${OCR_SOURCES})
set_target_properties(halomesh_ocr_objects PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(halomesh_ocr_objects PRIVATE src include layout/include "${HALOMESH_COMMON_DIR}/include")
target_compile_options(halomesh_ocr_objects PRIVATE ${OCR_COMMON_FLAGS})

add_library(halomesh_ocr SHARED $<TARGET_OBJECTS:halomesh_ocr_objects>)
add_library(halomesh_ocr_static STATIC $<TARGET_OBJECTS:halomesh_ocr_objects>)
foreach(target halomesh_ocr halomesh_ocr_static)
    target_include_directories(${target} PUBLIC include)
    target_link_options(${target} PRIVATE ${OCR_LINK_FLAGS})
    target_link_libraries(${target} PRIVATE Threads::Threads dl)
endforeach()
target_include_directories(halomesh_ocr_static PUBLIC "${HALOMESH_COMMON_DIR}/include")

enable_testing()
if(HALOMESH_OCR_SANITIZE)
    set(HALOMESH_LAYOUT_SANITIZERS ON)
endif()
add_subdirectory(layout)
target_sources(halomesh_ocr PRIVATE $<TARGET_OBJECTS:halomesh_ocr_layout_objects>)
target_sources(halomesh_ocr_static PRIVATE $<TARGET_OBJECTS:halomesh_ocr_layout_objects>)

if(NOT "$ENV{HALOMESH_OCR_MODEL_DIR}" STREQUAL "" AND NOT "$ENV{HALOMESH_LAYOUT_MODEL_DIR}" STREQUAL "")
    add_executable(test_native_page tests/test_native_page.cpp)
    target_compile_options(test_native_page PRIVATE ${OCR_COMMON_FLAGS})
    target_link_options(test_native_page PRIVATE ${OCR_LINK_FLAGS})
    target_link_libraries(test_native_page PRIVATE halomesh_ocr Threads::Threads)
    add_test(NAME native_page COMMAND test_native_page)
    set_tests_properties(native_page PROPERTIES ENVIRONMENT
        "HALOMESH_OCR_MODEL_DIR=$ENV{HALOMESH_OCR_MODEL_DIR};HALOMESH_LAYOUT_MODEL_DIR=$ENV{HALOMESH_LAYOUT_MODEL_DIR}")
endif()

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
hm_ocr_add_test(test_decode_panels tests/test_decode_panels.cpp)
hm_ocr_add_test(test_reduction_order tests/test_reduction_order.cpp)
hm_ocr_add_test(test_ocr_vision tests/test_vision.cpp)
hm_ocr_add_test(test_vision_values tests/test_vision_values.cpp)
hm_ocr_add_test(test_ocr_llm tests/test_llm.cpp)
hm_ocr_add_test(test_ocr_tokenizer tests/test_tokenizer.cpp)
hm_ocr_add_test(test_ocr_speculative tests/test_speculative.cpp)
hm_ocr_add_test(test_ocr_engine_e2e tests/test_engine_e2e.cpp)

if(NOT "$ENV{HALOMESH_OCR_MODEL_DIR}" STREQUAL "")
    hm_ocr_add_test(test_model_precision tests/test_model_precision.cpp)
endif()
hm_ocr_add_test(test_ocr_crop_plan tests/test_crop_plan.cpp)
hm_ocr_add_test(test_ocr_crop_batch tests/test_crop_batch.cpp)
hm_ocr_add_test(test_ocr_resize_bicubic tests/test_resize_bicubic.cpp)
hm_ocr_add_test(test_ocr_qa_regression tests/test_qa_regression.cpp)
hm_ocr_add_test(test_ocr_crop_distributed tests/test_crop_distributed.cpp)
