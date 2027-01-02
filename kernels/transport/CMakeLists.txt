cmake_minimum_required(VERSION 3.16)
project(halomesh_transport LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(PkgConfig REQUIRED)
pkg_check_modules(IBVERBS REQUIRED libibverbs)
find_package(OpenSSL REQUIRED)
find_package(Threads REQUIRED)

add_library(halomesh_transport STATIC
    src/rdma_fabric.cpp
    src/engram_io.cpp
    src/engram_hmf8.cpp
    src/hmb16_codec.cpp
    src/engram_policy.cpp
)
set_target_properties(halomesh_transport PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(halomesh_transport PUBLIC include)
target_include_directories(halomesh_transport PRIVATE ${IBVERBS_INCLUDE_DIRS})
target_link_directories(halomesh_transport PUBLIC ${IBVERBS_LIBRARY_DIRS})
target_link_libraries(halomesh_transport PUBLIC ${IBVERBS_LIBRARIES} Threads::Threads OpenSSL::Crypto)
target_compile_options(halomesh_transport PRIVATE -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)

add_executable(ar_bench src/ar_bench.cpp)
target_link_libraries(ar_bench PRIVATE halomesh_transport)
target_compile_options(ar_bench PRIVATE -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)

add_executable(rdma_coherency_torture bench/rdma_coherency_torture.cpp)
target_link_libraries(rdma_coherency_torture PRIVATE halomesh_transport)
target_compile_options(rdma_coherency_torture PRIVATE -Wall -Wextra -Werror)

enable_testing()
add_executable(test_transport tests/test_transport.cpp)
target_link_libraries(test_transport PRIVATE halomesh_transport)
target_compile_definitions(test_transport PRIVATE
    HM_TRANSPORT_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data"
)
target_compile_options(test_transport PRIVATE -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)
add_test(NAME transport_tests COMMAND test_transport)
add_test(NAME coherency_torture COMMAND rdma_coherency_torture)

add_executable(reduce_bench bench/reduce_bench.cpp)
target_link_libraries(reduce_bench PRIVATE halomesh_transport)
target_compile_options(reduce_bench PRIVATE -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)

add_executable(test_collectives tests/test_collectives.cpp)
target_link_libraries(test_collectives PRIVATE halomesh_transport)
target_include_directories(test_collectives PRIVATE ${IBVERBS_INCLUDE_DIRS})
target_compile_options(test_collectives PRIVATE -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)
add_test(NAME collective_simulation COMMAND test_collectives)

add_executable(test_engram_hmf8_hmb16_policy tests/test_engram_hmf8_hmb16_policy.cpp)
target_link_libraries(test_engram_hmf8_hmb16_policy PRIVATE halomesh_transport)
target_compile_options(test_engram_hmf8_hmb16_policy PRIVATE -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)
add_test(NAME engram_hmf8_hmb16_policy_tests COMMAND test_engram_hmf8_hmb16_policy)

add_executable(engram_hmf8_bench bench/engram_hmf8_bench.cpp)
target_link_libraries(engram_hmf8_bench PRIVATE halomesh_transport)
target_compile_options(engram_hmf8_bench PRIVATE -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)

add_executable(test_engram_hmf8_integration tests/test_engram_hmf8_integration.cpp)
target_link_libraries(test_engram_hmf8_integration PRIVATE halomesh_transport)
target_compile_options(test_engram_hmf8_integration PRIVATE -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)
add_test(NAME engram_hmf8_integration_tests COMMAND test_engram_hmf8_integration)
