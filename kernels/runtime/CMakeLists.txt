cmake_minimum_required(VERSION 3.22)
project(halomesh_runtime LANGUAGES C CXX)

set(TARGET_GPU_ARCH "gfx1151" CACHE STRING "RDNA 3/3.5 wave32 target")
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
find_library(HSA_RUNTIME64 hsa-runtime64 REQUIRED)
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
            -I${ROOT}/include -I${KERNEL_INC} -I${TRANSPORT_INC}
            -MMD -MF "${CMAKE_CURRENT_BINARY_DIR}/runtime_ops.d"
            -c "${ROOT}/src/runtime_ops.hip"
            -o "${CMAKE_CURRENT_BINARY_DIR}/runtime_ops.o"
    DEPENDS "${ROOT}/src/runtime_ops.hip" "${ROOT}/CMakeLists.txt"
    DEPFILE "${CMAKE_CURRENT_BINARY_DIR}/runtime_ops.d"
    VERBATIM)

add_custom_target(runtime_ops DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/runtime_ops.o")

find_program(HIPCONFIG hipconfig REQUIRED)
execute_process(COMMAND "${HIPCONFIG}" --hipclangpath OUTPUT_VARIABLE HIP_LLVM
                OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
add_custom_command(
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/aql_layouts.inc"
    COMMAND "${PYTHON3}" "${ROOT}/tools/gen_aql_dispatch.py" "${HIP_LLVM}" "${TARGET_GPU_ARCH}"
            "${HALOMESH_KERNEL_ARCHIVE}" "${CMAKE_CURRENT_BINARY_DIR}/runtime_ops.o"
            "${CMAKE_CURRENT_BINARY_DIR}/aql_layouts.inc"
    DEPENDS "${ROOT}/tools/gen_aql_dispatch.py" "${HALOMESH_KERNEL_ARCHIVE}"
            "${CMAKE_CURRENT_BINARY_DIR}/runtime_ops.o"
    VERBATIM)
add_custom_target(aql_layouts DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/aql_layouts.inc")
add_dependencies(aql_layouts runtime_ops)

set(SOURCES src/aql_dispatch.cpp src/math.cpp src/tokenizer.cpp src/loader.cpp src/vision.cpp
            src/collectives.cpp src/aql_queue.cpp src/cp_graph.cpp src/workspace.cpp src/schedule.cpp src/forward.cpp src/spec.cpp src/prefix.cpp src/snapshot.cpp src/engine.cpp)
set_source_files_properties(src/tokenizer.cpp PROPERTIES COMPILE_DEPENDS
    "${CMAKE_CURRENT_BINARY_DIR}/unicode_tables.inc")

add_library(halomesh_runtime SHARED ${SOURCES} "${CMAKE_CURRENT_BINARY_DIR}/runtime_ops.o")
add_dependencies(halomesh_runtime unicode_tables runtime_ops)
target_compile_definitions(halomesh_runtime PRIVATE __HIP_PLATFORM_AMD__)
target_include_directories(halomesh_runtime PUBLIC "${ROOT}/include" PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}" "${KERNEL_INC}" "${TRANSPORT_INC}")
target_compile_options(halomesh_runtime PRIVATE -Wall -Wextra -Werror
    -fno-fast-math -ffp-contract=off -fvisibility=hidden)
target_compile_features(halomesh_runtime PRIVATE cxx_std_20)
set_property(TARGET halomesh_runtime APPEND PROPERTY LINK_DEPENDS "${ROOT}/runtime.map")
target_link_options(halomesh_runtime PRIVATE -Wl,--exclude-libs,ALL
    "-Wl,--version-script=${ROOT}/runtime.map" -Wl,-z,defs)
target_link_libraries(halomesh_runtime PRIVATE
    "${HALOMESH_KERNEL_ARCHIVE}"
    halomesh_transport_pic
    ${AMD_HIP64} ${HSA_RUNTIME64} ${IBVERBS} OpenSSL::Crypto Threads::Threads dl)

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
target_compile_definitions(test_runtime PRIVATE __HIP_PLATFORM_AMD__
    HM_TEST_TARGET_ARCH="${TARGET_GPU_ARCH}"
    HM_TEST_BUILD_DIR="${CMAKE_CURRENT_BINARY_DIR}"
    HM_TEST_TOKEN_MAP_PATH="${ROOT}/../transport/data/engram_token_map.bin")
target_link_options(test_runtime PRIVATE -Wl,--wrap=hm_rdma_engine_exchange_inline
    -Wl,--wrap=hm_rdma_engine_acquire_ex -Wl,--wrap=hm_rdma_engine_allreduce
    -Wl,--wrap=hm_rdma_allreduce_signal -Wl,--wrap=hm_rdma_allgather_bytes)
target_link_libraries(test_runtime PRIVATE
    "${HALOMESH_KERNEL_ARCHIVE}" halomesh_transport_pic
    ${AMD_HIP64} ${HSA_RUNTIME64} ${IBVERBS} OpenSSL::Crypto Threads::Threads dl)

# Keep the original CMake target and local runner name. Deploy a regular
# executable so copying just runtime_tests never leaves a dangling link.
set_target_properties(test_runtime PROPERTIES OUTPUT_NAME runtime_tests)
add_custom_command(TARGET test_runtime POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E create_symlink "$<TARGET_FILE_NAME:test_runtime>"
            "$<TARGET_FILE_DIR:test_runtime>/test_runtime")
foreach(target IN ITEMS halomesh_runtime test_runtime)
    add_dependencies(${target} aql_layouts)
    target_link_options(${target} PRIVATE -Wl,--wrap=hipLaunchKernel
        -Wl,--wrap=hipLaunchCooperativeKernel -Wl,--wrap=hipMemsetAsync -Wl,--wrap=hipMemcpyAsync)
endforeach()
# This CPU-only target uses the linked images' metadata but no HIP/HSA libraries.
add_executable(test_aql_dispatch EXCLUDE_FROM_ALL tests/test_aql_dispatch.cpp
    src/aql_queue.cpp src/aql_dispatch.cpp src/cp_graph.cpp src/forward.cpp)
add_dependencies(test_aql_dispatch aql_layouts)
target_include_directories(test_aql_dispatch PRIVATE "${ROOT}/include" "${ROOT}/src"
    "${CMAKE_CURRENT_BINARY_DIR}" "${KERNEL_INC}" "${TRANSPORT_INC}")
target_compile_options(test_aql_dispatch PRIVATE -Wall -Wextra -Werror -ffp-contract=off
    -ffunction-sections -fdata-sections)
target_link_options(test_aql_dispatch PRIVATE -Wl,--gc-sections)
enable_testing()
add_test(NAME runtime_tests COMMAND test_runtime)

if(NOT CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_CURRENT_BINARY_DIR AND
   NOT EXISTS "${CMAKE_CURRENT_BINARY_DIR}/.gitignore")
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/.gitignore" "*\n")
endif()
