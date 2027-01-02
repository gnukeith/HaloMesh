cmake_minimum_required(VERSION 3.22)
project(halomesh_armor LANGUAGES CXX)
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

set(ARMOR_SOURCES src/armor.cpp src/kernels.cpp src/model.cpp src/thread_pool.cpp
    src/tp3_transport.cpp src/tp3_model.cpp src/tokenizer.cpp src/safetensors.cpp)
set(ARMOR_CXX_FLAGS -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fvisibility=hidden
    -mtune=znver5 -fno-math-errno -fno-trapping-math
    -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512bf16 -mfma)

add_library(halomesh_armor SHARED ${ARMOR_SOURCES})
target_include_directories(halomesh_armor PUBLIC include PRIVATE src)
target_compile_options(halomesh_armor PRIVATE ${ARMOR_CXX_FLAGS})
target_link_libraries(halomesh_armor PRIVATE OpenMP::OpenMP_CXX pthread)

add_library(halomesh_armor_static STATIC ${ARMOR_SOURCES})
target_include_directories(halomesh_armor_static PUBLIC include PRIVATE src)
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
