cmake_minimum_required(VERSION 3.22)
project(halomesh_runtime LANGUAGES C CXX)

set(TARGET_GPU_ARCH "gfx1151" CACHE STRING "RDNA 3/3.5 wave32 target")
option(HALOMESH_NEMO_NANO "Build the two-part Q8_0/MXFP4 GGUF runtime" OFF)
set(NEMO_PROFILE HM_NEMO_NANO=$<BOOL:${HALOMESH_NEMO_NANO}>)
option(HALOMESH_TIER1_EAGER_FUSIONS "Enable opt-in Tier-1 eager runtime fusions (default OFF)" OFF)
set(HM_TIER1_DEF 0)
if(HALOMESH_TIER1_EAGER_FUSIONS)
    set(HM_TIER1_DEF 1)
endif()
if(NOT TARGET_GPU_ARCH MATCHES "^gfx11[0-9a-f][0-9a-f]$")
    message(FATAL_ERROR "The 16-element BF16 WMMA fragments require a gfx11 target")
endif()
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
add_compile_definitions(__HIP_PLATFORM_AMD__)

find_program(HIPCC hipcc REQUIRED)
find_program(PYTHON3 python3 REQUIRED)
find_package(OpenSSL REQUIRED)
find_package(Threads REQUIRED)
find_library(AMD_HIP64 amdhip64 REQUIRED)
find_library(IBVERBS ibverbs REQUIRED)
set(HALOMESH_KERNEL_ARCHIVE "${CMAKE_CURRENT_SOURCE_DIR}/../build/libhalomesh_kernels.a"
    CACHE FILEPATH "Prebuilt HIP kernels for TARGET_GPU_ARCH")
set(HALOMESH_TRANSPORT_ARCHIVE "" CACHE FILEPATH "Prebuilt PIC transport, or empty to build locally")
if(NOT EXISTS "${HALOMESH_KERNEL_ARCHIVE}")
    message(FATAL_ERROR "Missing kernel archive: ${HALOMESH_KERNEL_ARCHIVE}")
endif()
if(HALOMESH_TRANSPORT_ARCHIVE)
    if(NOT EXISTS "${HALOMESH_TRANSPORT_ARCHIVE}")
        message(FATAL_ERROR "Missing transport archive: ${HALOMESH_TRANSPORT_ARCHIVE}")
    endif()
    add_library(halomesh_transport_pic STATIC IMPORTED)
    set_target_properties(halomesh_transport_pic PROPERTIES IMPORTED_LOCATION "${HALOMESH_TRANSPORT_ARCHIVE}")
else()
    add_library(halomesh_transport_pic STATIC
        "${CMAKE_CURRENT_SOURCE_DIR}/../transport/src/rdma_fabric.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/../transport/src/engram_io.cpp")
    set_target_properties(halomesh_transport_pic PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(halomesh_transport_pic PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/../transport/include")
    target_compile_options(halomesh_transport_pic PRIVATE -O3 -DNDEBUG -Wall -Wextra -Werror -fPIC
        -fno-fast-math -ffp-contract=off -fvisibility=hidden)
endif()

set(ROOT "${CMAKE_CURRENT_SOURCE_DIR}")
set(KERNEL_INC "${ROOT}/../include")
set(TRANSPORT_INC "${ROOT}/../transport/include")

add_custom_command(
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/unicode_tables.inc"
    COMMAND "${PYTHON3}" "${ROOT}/tools/gen_unicode_tables.py"
            "${CMAKE_CURRENT_BINARY_DIR}/unicode_tables.inc"
    DEPENDS "${ROOT}/tools/gen_unicode_tables.py"
    VERBATIM)
add_custom_target(unicode_tables DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/unicode_tables.inc")

add_custom_command(
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/runtime_ops.o"
    COMMAND "${HIPCC}" --offload-arch=${TARGET_GPU_ARCH} -std=c++20 -O3 -DNDEBUG
            -Wall -Wextra -Werror -fPIC -fvisibility=hidden
            -fno-fast-math -ffp-contract=off
            -DHM_TIER1_EAGER_FUSIONS=${HM_TIER1_DEF}
            -D${NEMO_PROFILE}
            -I${ROOT}/include -I${KERNEL_INC} -I${TRANSPORT_INC}
            -MMD -MF "${CMAKE_CURRENT_BINARY_DIR}/runtime_ops.d"
            -c "${ROOT}/src/runtime_ops.hip"
            -o "${CMAKE_CURRENT_BINARY_DIR}/runtime_ops.o"
    DEPENDS "${ROOT}/src/runtime_ops.hip" "${ROOT}/CMakeLists.txt"
    DEPFILE "${CMAKE_CURRENT_BINARY_DIR}/runtime_ops.d"
    VERBATIM)

add_custom_target(runtime_ops DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/runtime_ops.o")

set(SOURCES src/math.cpp src/tokenizer.cpp src/loader.cpp src/nemo.cpp src/nemo_gguf.cpp src/vision.cpp
            src/collectives.cpp src/cp_graph.cpp src/workspace.cpp src/schedule.cpp src/forward.cpp src/spec.cpp src/dspine2.cpp src/prefix.cpp src/snapshot.cpp src/engine.cpp)
set_source_files_properties(src/tokenizer.cpp PROPERTIES COMPILE_DEPENDS
    "${CMAKE_CURRENT_BINARY_DIR}/unicode_tables.inc")

add_library(halomesh_runtime SHARED ${SOURCES} "${CMAKE_CURRENT_BINARY_DIR}/runtime_ops.o")
add_dependencies(halomesh_runtime unicode_tables runtime_ops)
target_compile_definitions(halomesh_runtime PUBLIC ${NEMO_PROFILE} PRIVATE __HIP_PLATFORM_AMD__
    HM_TIER1_EAGER_FUSIONS=${HM_TIER1_DEF})
target_include_directories(halomesh_runtime PUBLIC "${ROOT}/include" PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}" "${KERNEL_INC}" "${TRANSPORT_INC}")
target_compile_options(halomesh_runtime PRIVATE -Wall -Wextra -Werror
    -fno-fast-math -ffp-contract=off -fvisibility=hidden)
target_compile_features(halomesh_runtime PRIVATE cxx_std_20)
set_property(TARGET halomesh_runtime APPEND PROPERTY LINK_DEPENDS "${ROOT}/runtime.map")
# A timed-out writer can finish after the gateway releases its dlopen handle.
target_link_options(halomesh_runtime PRIVATE -Wl,--exclude-libs,ALL -Wl,-z,nodelete
    "-Wl,--version-script=${ROOT}/runtime.map" -Wl,-z,defs)
target_link_libraries(halomesh_runtime PRIVATE
    "${HALOMESH_KERNEL_ARCHIVE}"
    halomesh_transport_pic
    ${AMD_HIP64} ${IBVERBS} OpenSSL::Crypto Threads::Threads dl)

add_executable(halomesh_worker src/worker.cpp)
target_include_directories(halomesh_worker PRIVATE "${KERNEL_INC}")
target_compile_options(halomesh_worker PRIVATE -Wall -Wextra -Werror
    -fno-fast-math -ffp-contract=off)
target_link_libraries(halomesh_worker PRIVATE halomesh_runtime)

add_executable(test_runtime tests/test_runtime.cpp tests/fabric_parity.cpp ${SOURCES}
    "${CMAKE_CURRENT_BINARY_DIR}/runtime_ops.o")
add_dependencies(test_runtime unicode_tables runtime_ops)
target_include_directories(test_runtime PRIVATE "${ROOT}/include" "${ROOT}/src"
    "${CMAKE_CURRENT_BINARY_DIR}" "${KERNEL_INC}" "${TRANSPORT_INC}")
target_compile_options(test_runtime PRIVATE -Wall -Wextra -Werror
    -fno-fast-math -ffp-contract=off)
target_compile_definitions(test_runtime PRIVATE ${NEMO_PROFILE} __HIP_PLATFORM_AMD__
    HM_TIER1_EAGER_FUSIONS=${HM_TIER1_DEF}
    HM_TEST_TARGET_ARCH="${TARGET_GPU_ARCH}"
    HM_TEST_BUILD_DIR="${CMAKE_CURRENT_BINARY_DIR}"
    HM_TEST_TOKEN_MAP_PATH="${ROOT}/../transport/data/engram_token_map.bin")
target_link_options(test_runtime PRIVATE -Wl,--wrap=hm_rdma_engine_exchange_inline
    -Wl,--wrap=hm_rdma_exchange_idle_worker
    -Wl,--wrap=hm_rdma_engine_scrub_begin -Wl,--wrap=hm_rdma_engine_scrub_finish
    -Wl,--wrap=hm_rdma_engine_scrub_exchange
    -Wl,--wrap=hm_rdma_engine_terminal_status_send
    -Wl,--wrap=hm_rdma_engine_terminal_status_recv
    -Wl,--wrap=hm_rdma_engine_health -Wl,--wrap=hipStreamSynchronize
    -Wl,--wrap=hm_rdma_engine_acquire_ex -Wl,--wrap=hm_rdma_engine_allreduce
    -Wl,--wrap=hm_rdma_allreduce_signal -Wl,--wrap=hm_rdma_allgather_bytes)
target_link_libraries(test_runtime PRIVATE
    "${HALOMESH_KERNEL_ARCHIVE}" halomesh_transport_pic
    ${AMD_HIP64} ${IBVERBS} OpenSSL::Crypto Threads::Threads dl)

# Keep the original CMake target and local runner name. Deploy a regular
# executable so copying just runtime_tests never leaves a dangling link.
set_target_properties(test_runtime PROPERTIES OUTPUT_NAME runtime_tests)
add_custom_command(TARGET test_runtime POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E create_symlink "$<TARGET_FILE_NAME:test_runtime>"
            "$<TARGET_FILE_DIR:test_runtime>/test_runtime")

add_executable(vision_exact tests/vision_exact.cpp)
target_include_directories(vision_exact PRIVATE "${ROOT}/src")
target_compile_options(vision_exact PRIVATE -Wall -Wextra -Werror
    -fno-fast-math -ffp-contract=off)
target_compile_features(vision_exact PRIVATE cxx_std_20)

# Keep the original six-shard math and identity suites in both builds.
# Also compile and test the two-shard schema independently of the runtime choice.
foreach(name IN ITEMS test_nemo_math test_nemo_identity test_nano_gguf)
    add_executable(${name} tests/${name}.cpp src/nemo_gguf.cpp)
    target_include_directories(${name} PRIVATE "${ROOT}/src")
    target_link_libraries(${name} PRIVATE OpenSSL::Crypto)
    target_compile_options(${name} PRIVATE -Wall -Wextra -Werror
        -fno-fast-math -ffp-contract=off)
    target_compile_features(${name} PRIVATE cxx_std_20)
endforeach()

target_compile_definitions(test_nano_gguf PRIVATE HM_NEMO_NANO=1)
add_executable(test_nemo_q8 tests/test_nemo_q8.cpp)
target_include_directories(test_nemo_q8 PRIVATE "${ROOT}/src")
target_compile_options(test_nemo_q8 PRIVATE -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)

add_executable(test_worker_config tests/test_worker_config.cpp)
target_compile_definitions(test_worker_config PRIVATE ${NEMO_PROFILE})
target_include_directories(test_worker_config PRIVATE "${ROOT}/src" "${ROOT}/include" "${KERNEL_INC}")
target_compile_options(test_worker_config PRIVATE -Wall -Wextra -Werror
    -fno-fast-math -ffp-contract=off)
target_compile_features(test_worker_config PRIVATE cxx_std_20)

enable_testing()
add_test(NAME test_nemo_q8 COMMAND test_nemo_q8)
add_test(NAME test_nano_gguf COMMAND test_nano_gguf)
add_test(NAME test_nemo_math COMMAND test_nemo_math)
add_test(NAME test_nemo_identity COMMAND test_nemo_identity)
set_tests_properties(test_nemo_identity PROPERTIES TIMEOUT 30)
add_test(NAME test_worker_config COMMAND test_worker_config)
# Header-only exactness / fusion / cancellation tests and the runtime-linked
# dispatch, lifecycle, eviction and Pod-13 reviewer tests share one object
# library so a single cross-build qualifies every vision peer slice.
foreach(name IN ITEMS test_vision_dpp_v2 test_vision_v1b test_vision_paired
                      test_vision_fused_independent)
    add_executable(${name} tests/${name}.cpp)
    target_include_directories(${name} PRIVATE "${ROOT}/src")
    target_compile_options(${name} PRIVATE -Wall -Wextra -Werror
        -fno-fast-math -ffp-contract=off)
    target_compile_features(${name} PRIVATE cxx_std_20)
    add_test(NAME ${name} COMMAND ${name})
endforeach()

add_library(vision_test_runtime OBJECT ${SOURCES})
add_dependencies(vision_test_runtime unicode_tables runtime_ops)
target_include_directories(vision_test_runtime PRIVATE "${ROOT}/include" "${ROOT}/src"
    "${CMAKE_CURRENT_BINARY_DIR}" "${KERNEL_INC}" "${TRANSPORT_INC}")
target_compile_options(vision_test_runtime PRIVATE -Wall -Wextra -Werror
    -fno-fast-math -ffp-contract=off)
target_compile_definitions(vision_test_runtime PRIVATE ${NEMO_PROFILE} __HIP_PLATFORM_AMD__)

function(vision_runtime_test name source)
    add_executable(${name} ${source} $<TARGET_OBJECTS:vision_test_runtime>
        "${CMAKE_CURRENT_BINARY_DIR}/runtime_ops.o")
    add_dependencies(${name} unicode_tables runtime_ops)
    target_include_directories(${name} PRIVATE "${ROOT}/include" "${ROOT}/src"
        "${CMAKE_CURRENT_BINARY_DIR}" "${KERNEL_INC}" "${TRANSPORT_INC}")
    target_compile_options(${name} PRIVATE -Wall -Wextra -Werror
        -fno-fast-math -ffp-contract=off)
    target_compile_definitions(${name} PRIVATE ${NEMO_PROFILE} __HIP_PLATFORM_AMD__)
    target_link_libraries(${name} PRIVATE "${HALOMESH_KERNEL_ARCHIVE}"
        halomesh_transport_pic ${AMD_HIP64} ${IBVERBS} OpenSSL::Crypto
        Threads::Threads dl)
    add_test(NAME ${name} COMMAND ${name})
endfunction()

vision_runtime_test(test_vision_lifecycle tests/test_vision_lifecycle.cpp)
vision_runtime_test(test_vision_eviction tests/test_vision_eviction.cpp)
vision_runtime_test(test_vision_dispatch tests/test_vision_dispatch.cpp)
vision_runtime_test(test_nemo_seq_lifecycle tests/test_nemo_seq_lifecycle.cpp)
target_link_options(test_vision_dispatch PRIVATE
    -Wl,--wrap=hm_rdma_engine_exchange_inline -Wl,--wrap=hm_rdma_exchange_idle_worker
    -Wl,--wrap=hm_rdma_broadcast_bytes)
vision_runtime_test(vision_pod13_integration tests/test_vision_pod13_integration.cpp)
target_link_options(vision_pod13_integration PRIVATE
    -Wl,--wrap=hm_rdma_engine_exchange_inline -Wl,--wrap=hm_rdma_broadcast_bytes)

add_test(NAME runtime_tests COMMAND test_runtime)
add_test(NAME vision_exact COMMAND vision_exact)

if(NOT CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_CURRENT_BINARY_DIR AND
   NOT EXISTS "${CMAKE_CURRENT_BINARY_DIR}/.gitignore")
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/.gitignore" "*\n")
endif()
