include(CheckIncludeFileCXX)
include("${CMAKE_CURRENT_SOURCE_DIR}/toolchain.lock.cmake")

set(HALOMESH_XDNA2_XRT_ROOT "" CACHE PATH "Optional root containing XRT 2.25.0 dev headers and libs")
set(HALOMESH_XDNA2_AOT_DIR "" CACHE PATH "Optional directory with verified Pure BF16 AOT xclbin/switches")
option(HALOMESH_XDNA2_STATIC_XRT "Prefer static XRT 2.25.0 archives (libxrt_coreutil.a, libxrt_core.a, libaiebu.a)" ON)
option(HALOMESH_XDNA2_RESIDENT_DEV_CANDIDATE "Build opt-in resident-graph development candidate plugin (never production default)" OFF)
option(HALOMESH_AUDIO_ALLOW_HOST_ROWOPS "Dev/test only: compile HALOMESH_AUDIO_HOST_ROWOPS=1 host rowops path (forbidden in Release builds)" OFF)

# Probe host XRT 2.25.0 dev headers and libraries (never downloads or installs anything).
find_path(HALOMESH_XDNA2_XRT_INCLUDE_DIR
    NAMES xrt/xrt_device.h
    HINTS
        "${HALOMESH_XDNA2_XRT_ROOT}/include"
        "${HALOMESH_XDNA2_XRT_ROOT}/usr/include"
        "$ENV{XILINX_XRT}/include"
        /opt/xilinx/xrt/include
        /usr/include
    NO_CMAKE_FIND_ROOT_PATH
)

set(_xrt_lib_hints
    "${HALOMESH_XDNA2_XRT_ROOT}/lib/x86_64-linux-gnu"
    "${HALOMESH_XDNA2_XRT_ROOT}/usr/lib/x86_64-linux-gnu"
    "${HALOMESH_XDNA2_XRT_ROOT}/lib"
    "${HALOMESH_XDNA2_XRT_ROOT}/lib64"
    "${HALOMESH_XDNA2_XRT_ROOT}/usr/lib"
    "${HALOMESH_XDNA2_XRT_ROOT}/usr/lib64"
    "$ENV{XILINX_XRT}/lib"
    /opt/xilinx/xrt/lib
    /usr/lib/x86_64-linux-gnu
    /usr/lib64
    /usr/lib
)

if(HALOMESH_XDNA2_STATIC_XRT)
    set(_xrt_coreutil_names libxrt_coreutil.a xrt_coreutil)
    set(_xrt_core_names libxrt_core.a xrt_core)
else()
    set(_xrt_coreutil_names libxrt_coreutil.so.2.25.00 libxrt_coreutil.so xrt_coreutil)
    set(_xrt_core_names libxrt_core.so.2.25.00 libxrt_core.so xrt_core)
endif()

find_library(HALOMESH_XDNA2_XRT_COREUTIL_LIB
    NAMES ${_xrt_coreutil_names}
    HINTS ${_xrt_lib_hints}
    NO_CMAKE_FIND_ROOT_PATH
)
find_library(HALOMESH_XDNA2_XRT_CORE_LIB
    NAMES ${_xrt_core_names}
    HINTS ${_xrt_lib_hints}
    NO_CMAKE_FIND_ROOT_PATH
)
find_library(HALOMESH_XDNA2_AIEBU_LIB
    NAMES libaiebu.a aiebu
    HINTS ${_xrt_lib_hints}
    NO_CMAKE_FIND_ROOT_PATH
)
find_library(HALOMESH_XDNA2_DTRACE_LIB
    NAMES libcert_dtrace.a cert_dtrace
    HINTS ${_xrt_lib_hints}
    NO_CMAKE_FIND_ROOT_PATH
)
find_library(HALOMESH_XDNA2_UUID_LIB NAMES uuid libuuid.so.1 HINTS /lib64 /usr/lib64 /usr/lib/x86_64-linux-gnu)

set(HALOMESH_XDNA2_HAS_XRT OFF)
if(HALOMESH_XDNA2_XRT_INCLUDE_DIR AND HALOMESH_XDNA2_XRT_COREUTIL_LIB)
    set(HALOMESH_XDNA2_HAS_XRT ON)
    check_include_file_cxx("uuid/uuid.h" HALOMESH_XDNA2_HAVE_SYS_UUID_H)
    message(STATUS "HaloMesh XDNA2: XRT ${HALOMESH_XDNA2_PINNED_XRT_VERSION} SDK enabled "
                   "(include=${HALOMESH_XDNA2_XRT_INCLUDE_DIR}, coreutil=${HALOMESH_XDNA2_XRT_COREUTIL_LIB})")
else()
    message(STATUS "HaloMesh XDNA2: host XRT ${HALOMESH_XDNA2_PINNED_XRT_VERSION} dev headers/libs not found; "
                   "plugin will build fail-closed (no CPU/GPU fallback). "
                   "Pinned AOT image: ${HALOMESH_XDNA2_PINNED_AIE_IMAGE}")
endif()

set(XDNA2_FLAGS -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fvisibility=hidden -ffunction-sections -fdata-sections -fno-math-errno -fno-trapping-math -ffp-contract=off)
set(XDNA2_LINK_FLAGS -Wl,--gc-sections)
set(XDNA2_PLUGIN_LINK_FLAGS -Wl,--gc-sections -Wl,--exclude-libs,ALL -Wl,--no-undefined)
if(HALOMESH_AUDIO_SANITIZE)
    list(APPEND XDNA2_FLAGS -fsanitize=address,undefined -fno-omit-frame-pointer -g)
    list(APPEND XDNA2_LINK_FLAGS -fsanitize=address,undefined)
    list(APPEND XDNA2_PLUGIN_LINK_FLAGS -fsanitize=address,undefined)
    # ASan/UBSan runtime symbols are provided by the host executable under dlopen.
    list(REMOVE_ITEM XDNA2_PLUGIN_LINK_FLAGS -Wl,--no-undefined)
endif()

set(XDNA2_CORE_SOURCES
    src/sha256.cpp
    src/bucket_plan.cpp
    src/weights.cpp
    src/tokenizer.cpp
    src/ctc_spec.cpp
    src/session.cpp
    src/dpm.cpp
    src/projection.cpp
    src/graph_ring.cpp
    src/graph_rows.cpp
    src/graph.cpp
    src/graph_attention.cpp
    src/graph_encoder.cpp
    src/graph_runtime.cpp
    src/graph_bias_runtime.cpp
    src/graph_resident_package.cpp
    src/graph_resident.cpp
    src/graph_resident_weights.cpp
    src/execution_policy.cpp
    src/rowops_runtime.cpp
    src/bias_gemm_runtime.cpp
    src/combined_audio_runtime.cpp
    src/runtime.cpp
    ../src/safetensors.cpp
)

add_library(halomesh_audio_xdna2_core STATIC ${XDNA2_CORE_SOURCES})
set_target_properties(halomesh_audio_xdna2_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(halomesh_audio_xdna2_core
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../include"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../src"
)
target_compile_options(halomesh_audio_xdna2_core PRIVATE ${XDNA2_FLAGS})
if(HALOMESH_AUDIO_ALLOW_HOST_ROWOPS)
    if(CMAKE_CONFIGURATION_TYPES)
        string(TOUPPER "${CMAKE_CONFIGURATION_TYPES}" _hm_audio_cts)
        if(NOT _hm_audio_cts STREQUAL "DEBUG")
            message(FATAL_ERROR
                "HALOMESH_AUDIO_ALLOW_HOST_ROWOPS=ON is forbidden with multi-config "
                "generators that include non-Debug configs "
                "(CMAKE_CONFIGURATION_TYPES='${CMAKE_CONFIGURATION_TYPES}')")
        endif()
    else()
        string(TOUPPER "${CMAKE_BUILD_TYPE}" _hm_audio_bt)
        if(NOT _hm_audio_bt STREQUAL "DEBUG")
            message(FATAL_ERROR
                "HALOMESH_AUDIO_ALLOW_HOST_ROWOPS=ON requires CMAKE_BUILD_TYPE=Debug; "
                "forbidden in production Release builds (got '${CMAKE_BUILD_TYPE}')")
        endif()
    endif()
    target_compile_definitions(halomesh_audio_xdna2_core PRIVATE
        "$<$<CONFIG:Debug>:HALOMESH_AUDIO_ALLOW_HOST_ROWOPS=1>")
endif()

set(XDNA2_XRT_LIBS)
if(HALOMESH_XDNA2_HAS_XRT)
    target_compile_definitions(halomesh_audio_xdna2_core PUBLIC HALOMESH_XDNA2_HAS_XRT=1)
    # SYSTEM avoids third-party XRT header warnings breaking our -Werror gate.
    target_include_directories(halomesh_audio_xdna2_core SYSTEM PRIVATE "${HALOMESH_XDNA2_XRT_INCLUDE_DIR}")
    if(NOT HALOMESH_XDNA2_HAVE_SYS_UUID_H)
        target_include_directories(halomesh_audio_xdna2_core SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/compat")
    endif()
    list(APPEND XDNA2_XRT_LIBS "-Wl,--start-group" "${HALOMESH_XDNA2_XRT_COREUTIL_LIB}")
    if(HALOMESH_XDNA2_XRT_CORE_LIB)
        list(APPEND XDNA2_XRT_LIBS "${HALOMESH_XDNA2_XRT_CORE_LIB}")
    endif()
    if(HALOMESH_XDNA2_AIEBU_LIB)
        list(APPEND XDNA2_XRT_LIBS "${HALOMESH_XDNA2_AIEBU_LIB}")
    endif()
    if(HALOMESH_XDNA2_DTRACE_LIB)
        list(APPEND XDNA2_XRT_LIBS "${HALOMESH_XDNA2_DTRACE_LIB}")
    endif()
    list(APPEND XDNA2_XRT_LIBS "-Wl,--end-group")
    if(HALOMESH_XDNA2_UUID_LIB)
        list(APPEND XDNA2_XRT_LIBS "${HALOMESH_XDNA2_UUID_LIB}")
    endif()
    target_link_libraries(halomesh_audio_xdna2_core PUBLIC ${XDNA2_XRT_LIBS})
endif()

add_library(halomesh_audio_xdna2 SHARED src/plugin.cpp)
target_include_directories(halomesh_audio_xdna2
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../include"
)
target_compile_options(halomesh_audio_xdna2 PRIVATE ${XDNA2_FLAGS})
target_link_options(halomesh_audio_xdna2 PRIVATE ${XDNA2_PLUGIN_LINK_FLAGS})
target_link_libraries(halomesh_audio_xdna2 PRIVATE halomesh_audio_xdna2_core dl pthread)
set_target_properties(halomesh_audio_xdna2 PROPERTIES OUTPUT_NAME "halomesh_audio_xdna2")
if(HALOMESH_XDNA2_RESIDENT_DEV_CANDIDATE)
    target_compile_definitions(halomesh_audio_xdna2 PRIVATE HALOMESH_XDNA2_RESIDENT_DEV_CANDIDATE=1)
    set_target_properties(halomesh_audio_xdna2 PROPERTIES OUTPUT_NAME "halomesh_audio_xdna2_resident_dev")
    if(NOT HALOMESH_XDNA2_HAS_XRT)
        message(STATUS "HaloMesh XDNA2 resident dev candidate enabled without XRT; plugin load will fail closed")
    endif()
endif()

add_executable(test_xdna2 tests/test_xdna2.cpp)
target_include_directories(test_xdna2
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../src"
)
target_compile_options(test_xdna2 PRIVATE ${XDNA2_FLAGS})
target_link_options(test_xdna2 PRIVATE ${XDNA2_LINK_FLAGS})
target_link_libraries(test_xdna2 PRIVATE halomesh_audio_xdna2_core dl pthread)
add_dependencies(test_xdna2 halomesh_audio_xdna2)
target_compile_definitions(test_xdna2 PRIVATE
    HALOMESH_XDNA2_PLUGIN="$<TARGET_FILE:halomesh_audio_xdna2>"
)

add_test(NAME xdna2_unit COMMAND test_xdna2)
if(DEFINED ENV{HALOMESH_COHERE_MODEL} AND NOT "$ENV{HALOMESH_COHERE_MODEL}" STREQUAL "")
    set_tests_properties(xdna2_unit PROPERTIES
        ENVIRONMENT "HALOMESH_COHERE_MODEL=$ENV{HALOMESH_COHERE_MODEL}")
endif()

add_executable(test_xdna2_integration tests/test_integration.cpp tests/test_graph.cpp tests/test_graph_resident.cpp src/plugin.cpp)
target_compile_options(test_xdna2_integration PRIVATE ${XDNA2_FLAGS})
target_link_options(test_xdna2_integration PRIVATE ${XDNA2_LINK_FLAGS})
target_link_libraries(test_xdna2_integration PRIVATE halomesh_audio_xdna2_core dl pthread)
if(HALOMESH_XDNA2_RESIDENT_DEV_CANDIDATE)
    target_compile_definitions(test_xdna2_integration PRIVATE
        HALOMESH_XDNA2_RESIDENT_DEV_CANDIDATE=1
        HALOMESH_XDNA2_RESIDENT_DEV_TEST_HOOK=1)
endif()
add_test(NAME xdna2_integration COMMAND test_xdna2_integration)

add_executable(test_xdna2_execution_policy tests/test_execution_policy.cpp)
target_include_directories(test_xdna2_execution_policy
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../src"
)
target_compile_options(test_xdna2_execution_policy PRIVATE ${XDNA2_FLAGS})
target_link_options(test_xdna2_execution_policy PRIVATE ${XDNA2_LINK_FLAGS})
target_link_libraries(test_xdna2_execution_policy PRIVATE halomesh_audio_xdna2_core dl pthread)
add_test(NAME xdna2_execution_policy COMMAND test_xdna2_execution_policy)

add_executable(test_xdna2_combined_audio_runtime tests/test_combined_audio_runtime.cpp)
target_include_directories(test_xdna2_combined_audio_runtime
    PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/../include"
      "${CMAKE_CURRENT_SOURCE_DIR}/../src"
)
target_compile_options(test_xdna2_combined_audio_runtime PRIVATE ${XDNA2_FLAGS})
target_link_options(test_xdna2_combined_audio_runtime PRIVATE ${XDNA2_LINK_FLAGS})
target_link_libraries(test_xdna2_combined_audio_runtime PRIVATE halomesh_audio_xdna2_core dl pthread)
add_test(NAME xdna2_combined_audio_runtime COMMAND test_xdna2_combined_audio_runtime)

add_executable(test_xdna2_bias_gemm_runtime tests/test_bias_gemm_runtime.cpp)
target_include_directories(test_xdna2_bias_gemm_runtime
    PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/../include"
    "${CMAKE_CURRENT_SOURCE_DIR}/../src"
)
target_compile_options(test_xdna2_bias_gemm_runtime PRIVATE ${XDNA2_FLAGS})
target_link_options(test_xdna2_bias_gemm_runtime PRIVATE ${XDNA2_LINK_FLAGS})
target_link_libraries(test_xdna2_bias_gemm_runtime PRIVATE halomesh_audio_xdna2_core dl pthread)
add_test(NAME xdna2_bias_gemm_runtime COMMAND test_xdna2_bias_gemm_runtime)

add_executable(test_xdna2_rowops_runtime tests/test_rowops_runtime.cpp)
target_include_directories(test_xdna2_rowops_runtime
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../src"
)
target_compile_options(test_xdna2_rowops_runtime PRIVATE ${XDNA2_FLAGS})
target_link_options(test_xdna2_rowops_runtime PRIVATE ${XDNA2_LINK_FLAGS})
target_link_libraries(test_xdna2_rowops_runtime PRIVATE halomesh_audio_xdna2_core dl pthread)
add_test(NAME xdna2_rowops_runtime COMMAND test_xdna2_rowops_runtime)

add_executable(test_xdna2_gemm_unit_sharing tests/test_gemm_unit_sharing.cpp)
target_include_directories(test_xdna2_gemm_unit_sharing
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../src"
)
target_compile_options(test_xdna2_gemm_unit_sharing PRIVATE ${XDNA2_FLAGS})
target_link_options(test_xdna2_gemm_unit_sharing PRIVATE ${XDNA2_LINK_FLAGS})
target_link_libraries(test_xdna2_gemm_unit_sharing PRIVATE halomesh_audio_xdna2_core dl pthread)
add_test(NAME xdna2_gemm_unit_sharing COMMAND test_xdna2_gemm_unit_sharing)

add_executable(test_xdna2_gemm_binding tests/test_gemm_bf16_binding.cpp)
target_include_directories(test_xdna2_gemm_binding
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../src"
)
target_compile_options(test_xdna2_gemm_binding PRIVATE ${XDNA2_FLAGS})
target_link_options(test_xdna2_gemm_binding PRIVATE ${XDNA2_LINK_FLAGS})
target_link_libraries(test_xdna2_gemm_binding PRIVATE halomesh_audio_xdna2_core dl pthread)
add_test(NAME xdna2_gemm_binding COMMAND test_xdna2_gemm_binding)

add_executable(test_xdna2_graph_ring tests/test_graph_ring.cpp)
target_compile_options(test_xdna2_graph_ring PRIVATE ${XDNA2_FLAGS})
target_link_options(test_xdna2_graph_ring PRIVATE ${XDNA2_LINK_FLAGS})
target_link_libraries(test_xdna2_graph_ring PRIVATE halomesh_audio_xdna2_core dl pthread)
add_test(NAME xdna2_graph_ring COMMAND test_xdna2_graph_ring)

add_executable(test_xdna2_graph_rows tests/test_graph_rows.cpp)
target_compile_options(test_xdna2_graph_rows PRIVATE ${XDNA2_FLAGS})
target_link_options(test_xdna2_graph_rows PRIVATE ${XDNA2_LINK_FLAGS})
target_link_libraries(test_xdna2_graph_rows PRIVATE halomesh_audio_xdna2_core dl pthread)
add_test(NAME xdna2_graph_rows COMMAND test_xdna2_graph_rows)

add_executable(test_xdna2_bias_layout tests/test_bias_layout.cpp)
target_compile_options(test_xdna2_bias_layout PRIVATE ${XDNA2_FLAGS})
target_link_options(test_xdna2_bias_layout PRIVATE ${XDNA2_LINK_FLAGS})
target_link_libraries(test_xdna2_bias_layout PRIVATE halomesh_audio_xdna2_core dl pthread)
add_test(NAME xdna2_bias_layout COMMAND test_xdna2_bias_layout)

add_executable(test_xdna2_resident_package tests/test_graph_resident_package.cpp)
target_compile_options(test_xdna2_resident_package PRIVATE ${XDNA2_FLAGS})
target_link_options(test_xdna2_resident_package PRIVATE ${XDNA2_LINK_FLAGS})
target_link_libraries(test_xdna2_resident_package PRIVATE halomesh_audio_xdna2_core dl pthread)
add_test(NAME xdna2_resident_package COMMAND test_xdna2_resident_package)
