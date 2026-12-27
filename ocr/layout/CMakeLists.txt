cmake_minimum_required(VERSION 3.22)
project(halomesh_ocr_layout LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_CURRENT_BINARY_DIR)
    message(FATAL_ERROR "out-of-source build required")
endif()
if(NOT EXISTS "${CMAKE_CURRENT_BINARY_DIR}/.gitignore")
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/.gitignore" "*\n")
endif()

option(HALOMESH_LAYOUT_SANITIZERS "Enable ASan + UBSan instrumentation" OFF)
option(HALOMESH_LAYOUT_ENABLE_AVX512 "Enable AVX-512F FP32 CPU kernels on x86_64" ON)
option(HALOMESH_LAYOUT_ENABLE_FMA "Enable hardware FMA instructions on x86_64" ON)

set(HALOMESH_OCR_ABI_DIR "" CACHE PATH "Directory containing halomesh_ocr.h")
if(HALOMESH_OCR_ABI_DIR STREQUAL "")
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../include/halomesh_ocr.h")
        set(HALOMESH_OCR_ABI_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../include")
    else()
        message(FATAL_ERROR
            "halomesh_ocr.h not found in ../include; set -DHALOMESH_OCR_ABI_DIR=<dir>")
    endif()
endif()
if(NOT EXISTS "${HALOMESH_OCR_ABI_DIR}/halomesh_ocr.h")
    message(FATAL_ERROR "halomesh_ocr.h missing in HALOMESH_OCR_ABI_DIR=${HALOMESH_OCR_ABI_DIR}")
endif()

set(HALOMESH_COMMON_DIR "" CACHE PATH "Shared HaloMesh C++ common directory")
if(HALOMESH_COMMON_DIR STREQUAL "")
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../common/include/halomesh_json.hpp")
        set(HALOMESH_COMMON_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../common")
    else()
        message(FATAL_ERROR
            "Shared HaloMesh common directory not found in ../../common; set -DHALOMESH_COMMON_DIR=<dir>")
    endif()
endif()
if(NOT EXISTS "${HALOMESH_COMMON_DIR}/include/halomesh_json.hpp" OR
   NOT EXISTS "${HALOMESH_COMMON_DIR}/src/safetensors.cpp")
    message(FATAL_ERROR "Missing shared HaloMesh common sources in HALOMESH_COMMON_DIR=${HALOMESH_COMMON_DIR}")
endif()

set(LAYOUT_SOURCES
    src/layout_log.cpp
    src/gelu.cpp
    src/safetensors.cpp
    src/config.cpp
    src/preprocess.cpp
    src/ops.cpp
    src/model.cpp
    src/postprocess.cpp
    src/layout_api.cpp
)

# Disable implicit FP contraction globally so uncontracted mul+add paths
# (layout_log, preprocess, FrozenBatchNorm, box_dot, deformable attention, S2R)
# match reference rounding without volatile barriers, while explicit std::fma
# remains hardware FMA.
set(LAYOUT_CXX_FLAGS
    -std=c++20
    -Wall
    -Wextra
    -Werror
    -fvisibility=hidden
    -fno-math-errno
    -fno-trapping-math
    -ffp-contract=off
)

set(LAYOUT_LINK_FLAGS "")

if(HALOMESH_LAYOUT_SANITIZERS)
    list(APPEND LAYOUT_CXX_FLAGS -O2 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all)
    list(APPEND LAYOUT_LINK_FLAGS -fsanitize=address,undefined)
else()
    list(APPEND LAYOUT_CXX_FLAGS -O3 -DNDEBUG)
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    if(HALOMESH_LAYOUT_ENABLE_AVX512)
        list(APPEND LAYOUT_CXX_FLAGS -mavx512f -mfma)
    elseif(HALOMESH_LAYOUT_ENABLE_FMA)
        list(APPEND LAYOUT_CXX_FLAGS -mfma)
    endif()
endif()

add_library(halomesh_ocr_layout_objects OBJECT ${LAYOUT_SOURCES})
set_target_properties(halomesh_ocr_layout_objects PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(halomesh_ocr_layout_objects PRIVATE src include "${HALOMESH_OCR_ABI_DIR}" "${HALOMESH_COMMON_DIR}/include")
target_compile_options(halomesh_ocr_layout_objects PRIVATE ${LAYOUT_CXX_FLAGS})

add_library(halomesh_ocr_layout SHARED $<TARGET_OBJECTS:halomesh_ocr_layout_objects>)
add_library(halomesh_ocr_layout_static STATIC $<TARGET_OBJECTS:halomesh_ocr_layout_objects>)
# Keep common/src/safetensors.cpp out of halomesh_ocr_layout_objects (parent ocr/
# embeds those objects alongside its own common safetensors object), and attach it
# directly to halomesh_ocr_layout and halomesh_ocr_layout_static so standalone and
# layout-test targets remain self-contained.
add_library(halomesh_layout_common_st OBJECT "${HALOMESH_COMMON_DIR}/src/safetensors.cpp")
set_target_properties(halomesh_layout_common_st PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(halomesh_layout_common_st PRIVATE "${HALOMESH_COMMON_DIR}/include")
target_compile_options(halomesh_layout_common_st PRIVATE ${LAYOUT_CXX_FLAGS})
foreach(target halomesh_ocr_layout halomesh_ocr_layout_static)
    target_sources(${target} PRIVATE $<TARGET_OBJECTS:halomesh_layout_common_st>)
    target_include_directories(${target} PUBLIC include "${HALOMESH_OCR_ABI_DIR}")
    target_link_options(${target} PRIVATE ${LAYOUT_LINK_FLAGS})
    target_link_libraries(${target} PRIVATE pthread)
endforeach()
target_include_directories(halomesh_ocr_layout_static PUBLIC "${HALOMESH_COMMON_DIR}/include")

enable_testing()

add_executable(test_layout_slice1 tests/test_layout_slice1.cpp)
target_include_directories(test_layout_slice1 PRIVATE include src "${HALOMESH_OCR_ABI_DIR}")
target_compile_options(test_layout_slice1 PRIVATE ${LAYOUT_CXX_FLAGS})
target_link_options(test_layout_slice1 PRIVATE ${LAYOUT_LINK_FLAGS})
target_link_libraries(test_layout_slice1 PRIVATE halomesh_ocr_layout_static pthread)
add_test(NAME layout_slice1 COMMAND test_layout_slice1)
if(DEFINED ENV{HALOMESH_LAYOUT_MODEL_DIR} AND NOT "$ENV{HALOMESH_LAYOUT_MODEL_DIR}" STREQUAL "")
    set_tests_properties(layout_slice1 PROPERTIES
        ENVIRONMENT "HALOMESH_LAYOUT_MODEL_DIR=$ENV{HALOMESH_LAYOUT_MODEL_DIR}")
endif()

add_executable(test_layout_slice2 tests/test_layout_slice2.cpp)
target_include_directories(test_layout_slice2 PRIVATE include src "${HALOMESH_OCR_ABI_DIR}")
target_compile_options(test_layout_slice2 PRIVATE ${LAYOUT_CXX_FLAGS})
target_link_options(test_layout_slice2 PRIVATE ${LAYOUT_LINK_FLAGS})
target_link_libraries(test_layout_slice2 PRIVATE halomesh_ocr_layout_static pthread)
add_test(NAME layout_slice2 COMMAND test_layout_slice2)

add_executable(test_layout_slice3 tests/test_layout_slice3.cpp)
target_include_directories(test_layout_slice3 PRIVATE include src "${HALOMESH_OCR_ABI_DIR}")
target_compile_options(test_layout_slice3 PRIVATE ${LAYOUT_CXX_FLAGS})
target_link_options(test_layout_slice3 PRIVATE ${LAYOUT_LINK_FLAGS})
target_link_libraries(test_layout_slice3 PRIVATE halomesh_ocr_layout_static pthread)
add_test(NAME layout_slice3 COMMAND test_layout_slice3)
if(DEFINED ENV{HALOMESH_LAYOUT_MODEL_DIR} AND NOT "$ENV{HALOMESH_LAYOUT_MODEL_DIR}" STREQUAL "")
    set_tests_properties(layout_slice3 PROPERTIES
        ENVIRONMENT "HALOMESH_LAYOUT_MODEL_DIR=$ENV{HALOMESH_LAYOUT_MODEL_DIR}")
endif()

add_executable(test_layout_slice4 tests/test_layout_slice4.cpp)
target_include_directories(test_layout_slice4 PRIVATE include src "${HALOMESH_OCR_ABI_DIR}")
target_compile_options(test_layout_slice4 PRIVATE ${LAYOUT_CXX_FLAGS})
target_link_options(test_layout_slice4 PRIVATE ${LAYOUT_LINK_FLAGS})
target_link_libraries(test_layout_slice4 PRIVATE halomesh_ocr_layout_static pthread)
add_test(NAME layout_slice4 COMMAND test_layout_slice4)
if(DEFINED ENV{HALOMESH_LAYOUT_MODEL_DIR} AND NOT "$ENV{HALOMESH_LAYOUT_MODEL_DIR}" STREQUAL "")
    set_tests_properties(layout_slice4 PROPERTIES
        ENVIRONMENT "HALOMESH_LAYOUT_MODEL_DIR=$ENV{HALOMESH_LAYOUT_MODEL_DIR}")
endif()

add_executable(test_layout_c_abi tests/test_c_abi.c)
target_include_directories(test_layout_c_abi PRIVATE include "${HALOMESH_OCR_ABI_DIR}")
if(HALOMESH_LAYOUT_SANITIZERS)
    target_compile_options(test_layout_c_abi PRIVATE -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all)
else()
    target_compile_options(test_layout_c_abi PRIVATE -std=c11 -O3 -DNDEBUG -Wall -Wextra -Werror)
endif()
target_link_options(test_layout_c_abi PRIVATE ${LAYOUT_LINK_FLAGS})
target_link_libraries(test_layout_c_abi PRIVATE halomesh_ocr_layout pthread)
add_test(NAME layout_c_abi COMMAND test_layout_c_abi)

foreach(kind gemm conv_im2col)
    set(test_name test_layout_${kind}_synthetic)
    add_executable(${test_name} tests/${test_name}.cpp)
    target_include_directories(${test_name} PRIVATE include src "${HALOMESH_OCR_ABI_DIR}")
    target_compile_options(${test_name} PRIVATE ${LAYOUT_CXX_FLAGS})
    target_link_options(${test_name} PRIVATE ${LAYOUT_LINK_FLAGS})
    target_link_libraries(${test_name} PRIVATE halomesh_ocr_layout_static pthread)
    add_test(NAME ${test_name} COMMAND ${test_name})
endforeach()

add_executable(test_layout_qa_regression tests/test_layout_qa_regression.cpp)
target_include_directories(test_layout_qa_regression PRIVATE include src "${HALOMESH_OCR_ABI_DIR}")
target_compile_options(test_layout_qa_regression PRIVATE ${LAYOUT_CXX_FLAGS})
target_link_options(test_layout_qa_regression PRIVATE ${LAYOUT_LINK_FLAGS})
target_link_libraries(test_layout_qa_regression PRIVATE halomesh_ocr_layout_static pthread)
add_test(NAME test_layout_qa_regression COMMAND test_layout_qa_regression)

add_executable(test_layout_f32_edges tests/test_layout_f32_edges.cpp)
target_include_directories(test_layout_f32_edges PRIVATE include src "${HALOMESH_OCR_ABI_DIR}")
target_compile_options(test_layout_f32_edges PRIVATE ${LAYOUT_CXX_FLAGS})
target_link_options(test_layout_f32_edges PRIVATE ${LAYOUT_LINK_FLAGS})
target_link_libraries(test_layout_f32_edges PRIVATE halomesh_ocr_layout_static pthread)
add_test(NAME layout_f32_edges COMMAND test_layout_f32_edges)
