cmake_minimum_required(VERSION 3.22)
project(halomesh_kernels LANGUAGES C CXX)

set(TARGET_GPU_ARCH "gfx1151" CACHE STRING "RDNA 3/3.5 wave32 target")
set(TARGET_WGPS "20" CACHE STRING "Workgroup processors on the target GPU for persistent dispatch")
option(HALOMESH_TIER1_EAGER_FUSIONS "Enable opt-in Tier-1 eager MoE F5 fusions (default OFF)" OFF)
set(HM_TIER1_DEF 0)
if(HALOMESH_TIER1_EAGER_FUSIONS)
    set(HM_TIER1_DEF 1)
endif()
if(NOT TARGET_WGPS MATCHES "^[1-9][0-9]*$" OR TARGET_WGPS GREATER 1024)
    message(FATAL_ERROR "TARGET_WGPS must be an integer in 1..1024")
endif()
if(NOT TARGET_GPU_ARCH MATCHES "^gfx11[0-9a-f][0-9a-f]$")
    message(FATAL_ERROR "The 16-element BF16 WMMA fragments require a gfx11 target")
endif()
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
find_program(HIPCC hipcc REQUIRED)
message(STATUS "HIP compiler ${HIPCC}, target ${TARGET_GPU_ARCH}")
if(NOT CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_CURRENT_BINARY_DIR AND
   NOT EXISTS "${CMAKE_CURRENT_BINARY_DIR}/.gitignore")
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/.gitignore" "*\n")
endif()

# Use the explicit hipcc driver for device objects, including the first
# compile. No GPU discovery or native architecture probe on the build host.
function(hip_object name)
    add_custom_command(OUTPUT ${name}.o
        COMMAND "${HIPCC}" --offload-arch=${TARGET_GPU_ARCH} -std=c++20 -O3 -DNDEBUG
            -Wall -Wextra -fPIC -fvisibility=hidden -I${CMAKE_CURRENT_SOURCE_DIR}/include
            -DHM_TARGET_ARCH="${TARGET_GPU_ARCH}" -DHM_TARGET_WGPS=${TARGET_WGPS}
            -DHM_TIER1_EAGER_FUSIONS=${HM_TIER1_DEF} -MMD -MF ${name}.d
            -c ${CMAKE_CURRENT_SOURCE_DIR}/hip/${name}.hip -o ${name}.o
        DEPENDS hip/${name}.hip CMakeLists.txt
        DEPFILE ${name}.d VERBATIM)
endfunction()

set(objects attention.o index.o dense.o linear.o cache.o ops.o)
foreach(name IN ITEMS attention index dense linear cache ops halomesh_kernel_bench)
    hip_object(${name})
endforeach()
add_custom_target(device_objects DEPENDS ${objects})
foreach(kind IN ITEMS SHARED STATIC)
    set(lib halomesh_kernels_${kind})
    add_library(${lib} ${kind} ${objects})
    add_dependencies(${lib} device_objects)
    set_target_properties(${lib} PROPERTIES LINKER_LANGUAGE CXX OUTPUT_NAME halomesh_kernels)
    target_include_directories(${lib} PUBLIC include)
    target_link_libraries(${lib} PUBLIC amdhip64)
endforeach()

# The node needs only this executable and the HIP runtime.
add_executable(halomesh_kernel_bench halomesh_kernel_bench.o)
set_target_properties(halomesh_kernel_bench PROPERTIES LINKER_LANGUAGE CXX)
target_link_libraries(halomesh_kernel_bench PRIVATE halomesh_kernels_STATIC)

enable_testing()
add_subdirectory(runtime/tests)

# A build host without the target device must explicitly select host-only CTest.
option(HALOMESH_ACCELERATOR_TESTS "Register the mandatory device tests in CTest" ON)
if(NOT HALOMESH_ACCELERATOR_TESTS MATCHES "^(ON|OFF)$")
    message(FATAL_ERROR "HALOMESH_ACCELERATOR_TESTS must be ON or OFF")
endif()
set(accelerator_tests index_shared)
foreach(test IN ITEMS reference_math swiglu v3 v6 v9 v10 v14 v15 v16 u2 pages index index_513 index_shared mismatch)
    add_executable(test_${test} tests/test_${test}.cpp)
    target_compile_features(test_${test} PRIVATE cxx_std_20)
    target_include_directories(test_${test} PRIVATE include)
    target_compile_options(test_${test} PRIVATE -Wall -Wextra -ffp-contract=off)
    if(NOT test STREQUAL "mismatch" AND
       (NOT test IN_LIST accelerator_tests OR HALOMESH_ACCELERATOR_TESTS))
        add_test(NAME ${test} COMMAND test_${test})
    endif()
endforeach()
target_link_libraries(test_v6 PRIVATE halomesh_kernels_STATIC)
target_link_libraries(test_v9 PRIVATE halomesh_kernels_STATIC)
target_link_libraries(test_v10 PRIVATE halomesh_kernels_STATIC)
target_link_libraries(test_v14 PRIVATE halomesh_kernels_STATIC)
target_link_libraries(test_v16 PRIVATE halomesh_kernels_STATIC)
target_link_libraries(test_index_shared PRIVATE halomesh_kernels_STATIC)
# It is the only test the host compiler builds against the host HIP API, so
# take those headers from the already-required hipcc instead of assuming the
# default include search path finds them.
get_filename_component(HIP_BIN_DIR "${HIPCC}" DIRECTORY)
get_filename_component(HIP_ROOT_DIR "${HIP_BIN_DIR}" DIRECTORY)
target_include_directories(test_index_shared PRIVATE "${HIP_ROOT_DIR}/include")
if(HALOMESH_ACCELERATOR_TESTS)
    if(NOT TEST index_shared)
        message(FATAL_ERROR "accelerator configuration without the mandatory device test")
    endif()
    set_tests_properties(index_shared PROPERTIES LABELS accelerator)
elseif(TEST index_shared)
    message(FATAL_ERROR "Host-only configuration registered index_shared")
else()
    message(WARNING "Host-only CTest excludes index_shared. Use -DHALOMESH_ACCELERATOR_TESTS=ON for required device coverage.")
endif()
target_compile_definitions(test_v16 PRIVATE HM_TIER1_EAGER_FUSIONS=${HM_TIER1_DEF})
target_link_libraries(test_u2 PRIVATE halomesh_kernels_STATIC)
add_test(NAME mismatch COMMAND ${CMAKE_COMMAND} -DBENCH=$<TARGET_FILE:test_mismatch>
    -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/mismatch.cmake)

add_executable(test_abi tests/abi.c)
target_compile_features(test_abi PRIVATE c_std_11)
target_include_directories(test_abi PRIVATE include)
add_test(NAME abi COMMAND test_abi)
