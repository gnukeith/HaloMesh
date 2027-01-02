cmake_minimum_required(VERSION 3.22)
project(halomesh_runtime LANGUAGES C CXX)

set(TARGET_GPU_ARCH "gfx1151" CACHE STRING "RDNA 3/3.5 wave32 target")
option(HALOMESH_ENABLE_DF2_CAPTURE
    "Enable opt-in offline DF2TRC2 feature/teacher capture and halomesh_df2_capture executable" OFF)
if(HALOMESH_ENABLE_DF2_CAPTURE)
    set(HM_ENABLE_DF2_CAPTURE_VAL 1)
else()
    set(HM_ENABLE_DF2_CAPTURE_VAL 0)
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
            -I${ROOT}/include -I${KERNEL_INC} -I${TRANSPORT_INC}
            -MMD -MF "${CMAKE_CURRENT_BINARY_DIR}/runtime_ops.d"
            -c "${ROOT}/src/runtime_ops.hip"
            -o "${CMAKE_CURRENT_BINARY_DIR}/runtime_ops.o"
    DEPENDS "${ROOT}/src/runtime_ops.hip" "${ROOT}/CMakeLists.txt"
    DEPFILE "${CMAKE_CURRENT_BINARY_DIR}/runtime_ops.d"
    VERBATIM)

add_custom_target(runtime_ops DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/runtime_ops.o")

set(SOURCES src/math.cpp src/tokenizer.cpp src/loader.cpp src/vision.cpp
            src/collectives.cpp src/cp_graph.cpp src/workspace.cpp src/schedule.cpp src/forward.cpp src/spec.cpp src/prefix.cpp src/snapshot.cpp src/engine.cpp)
if(HALOMESH_ENABLE_DF2_CAPTURE)
    list(APPEND SOURCES src/df2_capture.cpp)
endif()
set_source_files_properties(src/tokenizer.cpp PROPERTIES COMPILE_DEPENDS
    "${CMAKE_CURRENT_BINARY_DIR}/unicode_tables.inc")

add_library(halomesh_runtime SHARED ${SOURCES} "${CMAKE_CURRENT_BINARY_DIR}/runtime_ops.o")
add_dependencies(halomesh_runtime unicode_tables runtime_ops)
target_compile_definitions(halomesh_runtime PRIVATE __HIP_PLATFORM_AMD__
    HM_ENABLE_DF2_CAPTURE=${HM_ENABLE_DF2_CAPTURE_VAL})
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
    ${AMD_HIP64} ${IBVERBS} OpenSSL::Crypto Threads::Threads dl)

add_executable(halomesh_worker src/worker.cpp)
target_include_directories(halomesh_worker PRIVATE "${KERNEL_INC}")
target_compile_options(halomesh_worker PRIVATE -Wall -Wextra -Werror
    -fno-fast-math -ffp-contract=off)
target_link_libraries(halomesh_worker PRIVATE halomesh_runtime)

if(HALOMESH_ENABLE_DF2_CAPTURE)
    add_executable(halomesh_df2_capture src/df2_capture_main.cpp src/df2_capture.cpp src/math.cpp)
    target_compile_definitions(halomesh_df2_capture PRIVATE __HIP_PLATFORM_AMD__ HM_ENABLE_DF2_CAPTURE=0)
    target_include_directories(halomesh_df2_capture PRIVATE "${ROOT}/include" "${ROOT}/src"
        "${KERNEL_INC}" "${TRANSPORT_INC}")
    target_compile_options(halomesh_df2_capture PRIVATE -Wall -Wextra -Werror
        -fno-fast-math -ffp-contract=off)
    target_compile_features(halomesh_df2_capture PRIVATE cxx_std_20)
    target_link_libraries(halomesh_df2_capture PRIVATE halomesh_runtime halomesh_transport_pic
        OpenSSL::Crypto Threads::Threads)

    add_executable(test_df2_capture tests/test_df2_capture.cpp src/df2_capture.cpp)
    target_include_directories(test_df2_capture PRIVATE "${ROOT}/include" "${ROOT}/src"
        "${KERNEL_INC}" "${TRANSPORT_INC}")
    target_compile_definitions(test_df2_capture PRIVATE __HIP_PLATFORM_AMD__ HM_ENABLE_DF2_CAPTURE=1)
    target_compile_options(test_df2_capture PRIVATE -Wall -Wextra -Werror
        -fno-fast-math -ffp-contract=off)
    target_compile_features(test_df2_capture PRIVATE cxx_std_20)
    target_link_libraries(test_df2_capture PRIVATE ${AMD_HIP64} OpenSSL::Crypto Threads::Threads dl)
    add_test(NAME df2_capture_host COMMAND test_df2_capture)
endif()

add_executable(test_runtime tests/test_runtime.cpp tests/fabric_parity.cpp ${SOURCES}
    "${CMAKE_CURRENT_BINARY_DIR}/runtime_ops.o")
add_dependencies(test_runtime unicode_tables runtime_ops)
target_include_directories(test_runtime PRIVATE "${ROOT}/include" "${ROOT}/src"
    "${CMAKE_CURRENT_BINARY_DIR}" "${KERNEL_INC}" "${TRANSPORT_INC}")
target_compile_options(test_runtime PRIVATE -Wall -Wextra -Werror
    -fno-fast-math -ffp-contract=off)
target_compile_definitions(test_runtime PRIVATE __HIP_PLATFORM_AMD__
    HM_ENABLE_DF2_CAPTURE=${HM_ENABLE_DF2_CAPTURE_VAL}
    HM_TEST_TARGET_ARCH="${TARGET_GPU_ARCH}"
    HM_TEST_BUILD_DIR="${CMAKE_CURRENT_BINARY_DIR}"
    HM_TEST_TOKEN_MAP_PATH="${ROOT}/../transport/data/engram_token_map.bin")
target_link_options(test_runtime PRIVATE -Wl,--wrap=hm_rdma_engine_exchange_inline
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
enable_testing()
add_test(NAME runtime_tests COMMAND test_runtime)

if(NOT CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_CURRENT_BINARY_DIR AND
   NOT EXISTS "${CMAKE_CURRENT_BINARY_DIR}/.gitignore")
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/.gitignore" "*\n")
endif()
