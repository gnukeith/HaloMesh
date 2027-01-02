# Standalone CPU CI also runs this gate without a HIP toolchain or device.
cmake_minimum_required(VERSION 3.22)
project(halomesh_index_caller LANGUAGES CXX)
enable_testing()
find_program(PYTHON3 python3 REQUIRED)
add_test(NAME dist_index_caller
    COMMAND "${CMAKE_COMMAND}" -E env "CXX=${CMAKE_CXX_COMPILER}"
            "${PYTHON3}" -B "${CMAKE_CURRENT_SOURCE_DIR}/test_dist_index_caller.py")
set_tests_properties(dist_index_caller PROPERTIES LABELS host)
