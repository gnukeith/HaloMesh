execute_process(COMMAND "${BENCH}" RESULT_VARIABLE status OUTPUT_VARIABLE report)
if(NOT status EQUAL 1 OR NOT report STREQUAL "{\"correct\": false}\n")
    message(FATAL_ERROR "Mismatch returned ${status} and printed ${report}")
endif()
