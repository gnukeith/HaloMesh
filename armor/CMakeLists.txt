cmake_minimum_required(VERSION 3.22)
project(halomesh_armor LANGUAGES C CXX)
find_package(OpenMP REQUIRED)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_CURRENT_BINARY_DIR)
    message(FATAL_ERROR "out-of-source build required")
endif()
if(NOT EXISTS "${CMAKE_CURRENT_BINARY_DIR}/.gitignore")
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/.gitignore" "*\n")
endif()

set(HALOMESH_COMMON_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../common"
    CACHE PATH "Shared HaloMesh C++ common directory")
if(NOT EXISTS "${HALOMESH_COMMON_DIR}/include/halomesh_json.hpp" OR
   NOT EXISTS "${HALOMESH_COMMON_DIR}/src/safetensors.cpp")
    message(FATAL_ERROR "Missing shared HaloMesh common sources in HALOMESH_COMMON_DIR=${HALOMESH_COMMON_DIR}")
endif()

set(ARMOR_SOURCES src/armor.cpp src/prerails.cpp src/consent.cpp src/kernels.cpp src/model.cpp src/thread_pool.cpp
    src/tp3_transport.cpp src/tp3_model.cpp src/tokenizer.cpp "${HALOMESH_COMMON_DIR}/src/safetensors.cpp")
set(ARMOR_CXX_FLAGS -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fvisibility=hidden
    -mtune=znver5 -fno-math-errno -fno-trapping-math
    -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512bf16 -mfma)

add_library(halomesh_armor SHARED ${ARMOR_SOURCES})
target_include_directories(halomesh_armor PUBLIC include PRIVATE src "${HALOMESH_COMMON_DIR}/include")
target_compile_options(halomesh_armor PRIVATE ${ARMOR_CXX_FLAGS})
target_link_libraries(halomesh_armor PRIVATE OpenMP::OpenMP_CXX pthread)

add_library(halomesh_armor_static STATIC ${ARMOR_SOURCES})
target_include_directories(halomesh_armor_static PUBLIC include "${HALOMESH_COMMON_DIR}/include" PRIVATE src)
target_compile_options(halomesh_armor_static PRIVATE ${ARMOR_CXX_FLAGS})
target_link_libraries(halomesh_armor_static PRIVATE OpenMP::OpenMP_CXX pthread)

add_executable(halomesh_armor_bench src/main.cpp)
target_include_directories(halomesh_armor_bench PRIVATE include src)
target_compile_options(halomesh_armor_bench PRIVATE ${ARMOR_CXX_FLAGS})
target_link_libraries(halomesh_armor_bench PRIVATE halomesh_armor_static OpenMP::OpenMP_CXX)

enable_testing()
add_executable(test_armor_unit tests/test_armor_unit.cpp)
target_include_directories(test_armor_unit PRIVATE include src)
target_compile_options(test_armor_unit PRIVATE ${ARMOR_CXX_FLAGS})
target_link_libraries(test_armor_unit PRIVATE halomesh_armor_static OpenMP::OpenMP_CXX)
add_test(NAME armor_unit COMMAND test_armor_unit)

add_executable(test_tokenizer_merges tests/test_tokenizer_merges.cpp)
target_include_directories(test_tokenizer_merges PRIVATE include src)
target_compile_options(test_tokenizer_merges PRIVATE ${ARMOR_CXX_FLAGS})
target_link_libraries(test_tokenizer_merges PRIVATE halomesh_armor_static)
add_test(NAME tokenizer_merges COMMAND test_tokenizer_merges)

add_executable(test_armor_c2 tests/test_armor_c2.cpp)
target_include_directories(test_armor_c2 PRIVATE include src)
target_compile_options(test_armor_c2 PRIVATE ${ARMOR_CXX_FLAGS})
target_link_libraries(test_armor_c2 PRIVATE halomesh_armor_static OpenMP::OpenMP_CXX)
add_test(NAME armor_c2_unit COMMAND test_armor_c2)

add_executable(test_zen5_12x32 tests/test_zen5_12x32.cpp)
target_include_directories(test_zen5_12x32 PRIVATE include src)
target_compile_options(test_zen5_12x32 PRIVATE ${ARMOR_CXX_FLAGS})
target_link_libraries(test_zen5_12x32 PRIVATE halomesh_armor_static OpenMP::OpenMP_CXX)
add_test(NAME zen5_12x32 COMMAND test_zen5_12x32)

add_executable(test_spin_barrier_pool tests/test_spin_barrier_pool.cpp)
target_include_directories(test_spin_barrier_pool PRIVATE include src)
target_compile_options(test_spin_barrier_pool PRIVATE ${ARMOR_CXX_FLAGS})
target_link_libraries(test_spin_barrier_pool PRIVATE halomesh_armor_static OpenMP::OpenMP_CXX)
add_test(NAME spin_barrier_pool COMMAND test_spin_barrier_pool)

add_executable(test_tp3_sharding tests/test_tp3_sharding.cpp)
target_include_directories(test_tp3_sharding PRIVATE include src)
target_compile_options(test_tp3_sharding PRIVATE ${ARMOR_CXX_FLAGS})
target_link_libraries(test_tp3_sharding PRIVATE halomesh_armor_static OpenMP::OpenMP_CXX)
add_test(NAME tp3_sharding COMMAND test_tp3_sharding)

add_executable(test_armor_real tests/test_armor_real.cpp)
target_include_directories(test_armor_real PRIVATE include src)
target_compile_options(test_armor_real PRIVATE ${ARMOR_CXX_FLAGS})
target_link_libraries(test_armor_real PRIVATE halomesh_armor_static OpenMP::OpenMP_CXX)
add_test(NAME armor_real_model COMMAND test_armor_real)

add_executable(test_guard_cache tests/test_guard_cache.cpp)
target_include_directories(test_guard_cache PRIVATE include src)
target_compile_options(test_guard_cache PRIVATE ${ARMOR_CXX_FLAGS})
target_link_libraries(test_guard_cache PRIVATE halomesh_armor_static OpenMP::OpenMP_CXX)
add_test(NAME guard_cache COMMAND test_guard_cache)
set_tests_properties(guard_cache PROPERTIES SKIP_RETURN_CODE 77)

add_executable(test_armor_accuracy tests/test_armor_accuracy.cpp)
target_include_directories(test_armor_accuracy PRIVATE include src)
target_compile_options(test_armor_accuracy PRIVATE ${ARMOR_CXX_FLAGS})
target_link_libraries(test_armor_accuracy PRIVATE halomesh_armor_static OpenMP::OpenMP_CXX)
add_test(NAME armor_accuracy COMMAND test_armor_accuracy)
set_tests_properties(armor_accuracy PROPERTIES SKIP_RETURN_CODE 77)
if(DEFINED ENV{HALOMESH_D1_MODEL} AND NOT "$ENV{HALOMESH_D1_MODEL}" STREQUAL "")
    set_tests_properties(armor_real_model guard_cache armor_accuracy PROPERTIES
        ENVIRONMENT "HALOMESH_D1_MODEL=$ENV{HALOMESH_D1_MODEL}")
endif()

# The default Armor library keeps its local CPU ABI and has no RDMA link dependency.
add_library(halomesh_armor_tp3 STATIC src/tp3_consent.cpp src/tp3_guard.cpp)
target_compile_options(halomesh_armor_tp3 PRIVATE ${ARMOR_CXX_FLAGS})
target_include_directories(halomesh_armor_tp3 PUBLIC include ../kernels/transport/include PRIVATE src)
target_link_libraries(halomesh_armor_tp3 PUBLIC halomesh_armor_static)
add_executable(test_tp3_consent tests/test_tp3_consent.cpp)
target_compile_options(test_tp3_consent PRIVATE ${ARMOR_CXX_FLAGS})
target_include_directories(test_tp3_consent PRIVATE src)
target_link_libraries(test_tp3_consent PRIVATE halomesh_armor_tp3)
add_test(NAME tp3_consent COMMAND test_tp3_consent)

add_executable(test_tp3_review_edges tests/test_tp3_review_edges.cpp)
target_compile_options(test_tp3_review_edges PRIVATE ${ARMOR_CXX_FLAGS})
target_include_directories(test_tp3_review_edges PRIVATE src)
target_link_libraries(test_tp3_review_edges PRIVATE halomesh_armor_tp3)
add_test(NAME tp3_review_edges COMMAND test_tp3_review_edges)

add_executable(test_tp3_review_purge tests/test_tp3_review_purge.cpp)
target_compile_options(test_tp3_review_purge PRIVATE ${ARMOR_CXX_FLAGS})
target_include_directories(test_tp3_review_purge PRIVATE src)
target_link_libraries(test_tp3_review_purge PRIVATE halomesh_armor_tp3)
add_test(NAME tp3_review_purge COMMAND test_tp3_review_purge)

add_executable(test_tp3_review_peer tests/test_tp3_review_peer.cpp)
target_compile_options(test_tp3_review_peer PRIVATE ${ARMOR_CXX_FLAGS})
target_include_directories(test_tp3_review_peer PRIVATE src)
target_link_libraries(test_tp3_review_peer PRIVATE halomesh_armor_tp3)
add_test(NAME tp3_review_peer COMMAND test_tp3_review_peer)

add_executable(armor_tp3_compare tests/tp3_compare.cpp)
target_compile_options(armor_tp3_compare PRIVATE ${ARMOR_CXX_FLAGS})
target_include_directories(armor_tp3_compare PRIVATE src)
target_link_libraries(armor_tp3_compare PRIVATE halomesh_armor_tp3)
add_test(NAME tp3_c2_synthetic COMMAND armor_tp3_compare --synthetic)

option(HALOMESH_ARMOR_DEDICATED_ROCE "Build the dedicated Armor engine owner" OFF)
set(HALOMESH_TRANSPORT_ARCHIVE "" CACHE FILEPATH
    "Optional libhalomesh_transport.a built with -DHALOMESH_ARMOR_DEDICATED_ROCE=ON for RoCE link tests")
if(HALOMESH_ARMOR_DEDICATED_ROCE)
    add_library(halomesh_armor_roce STATIC src/roce_lifecycle.cpp)
    target_compile_options(halomesh_armor_roce PRIVATE ${ARMOR_CXX_FLAGS})
    target_include_directories(halomesh_armor_roce PRIVATE src)
    target_link_libraries(halomesh_armor_roce PUBLIC halomesh_armor_tp3)
    add_executable(test_roce_lifecycle tests/test_roce_lifecycle.cpp)
    target_compile_options(test_roce_lifecycle PRIVATE ${ARMOR_CXX_FLAGS})
    target_link_libraries(test_roce_lifecycle PRIVATE halomesh_armor_roce)
    add_test(NAME tp3_roce_lifecycle COMMAND test_roce_lifecycle)
    set_tests_properties(tp3_roce_lifecycle PROPERTIES TIMEOUT 15)

    if(HALOMESH_TRANSPORT_ARCHIVE)
        if(NOT EXISTS "${HALOMESH_TRANSPORT_ARCHIVE}")
            message(FATAL_ERROR "Missing HALOMESH_TRANSPORT_ARCHIVE: ${HALOMESH_TRANSPORT_ARCHIVE}")
        endif()
        find_package(OpenSSL REQUIRED)
        find_library(IBVERBS_LIB ibverbs REQUIRED)
        add_executable(test_tp3_public tests/test_tp3_public.c)
        target_compile_options(test_tp3_public PRIVATE -std=c11 -O2 -Wall -Wextra -Werror)
        target_link_libraries(test_tp3_public PRIVATE halomesh_armor_tp3 "${HALOMESH_TRANSPORT_ARCHIVE}"
            ${IBVERBS_LIB} OpenSSL::Crypto OpenMP::OpenMP_CXX pthread m)
        add_test(NAME tp3_public_c_abi COMMAND test_tp3_public)

        add_executable(test_roce_link tests/test_roce_link.cpp)
        target_compile_options(test_roce_link PRIVATE ${ARMOR_CXX_FLAGS})
        target_link_libraries(test_roce_link PRIVATE halomesh_armor_roce "${HALOMESH_TRANSPORT_ARCHIVE}"
            ${IBVERBS_LIB} OpenSSL::Crypto)
        add_test(NAME tp3_roce_link COMMAND test_roce_link)

        add_executable(test_tp3_roce_stock tests/test_tp3_roce_stock.cpp)
        target_compile_options(test_tp3_roce_stock PRIVATE ${ARMOR_CXX_FLAGS})
        target_include_directories(test_tp3_roce_stock PRIVATE ../kernels/transport/include)
        target_link_libraries(test_tp3_roce_stock PRIVATE "${HALOMESH_TRANSPORT_ARCHIVE}"
            ${IBVERBS_LIB} OpenSSL::Crypto pthread)
        add_test(NAME tp3_roce_stock COMMAND test_tp3_roce_stock)
    endif()
endif()
