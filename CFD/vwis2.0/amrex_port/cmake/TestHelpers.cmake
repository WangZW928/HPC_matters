include_guard()

function(avwis_add_test_executable target)
    cmake_parse_arguments(PARSE_ARGV 1 test "" "" "SOURCES;LIBRARIES")
    add_executable(${target} ${test_SOURCES})
    target_link_libraries(${target} PRIVATE ${test_LIBRARIES})
    avwis_enable_cuda(${target} DEVICE_LINK ${test_SOURCES})
endfunction()

function(avwis_add_mpi_test name target ranks)
    cmake_parse_arguments(PARSE_ARGV 3 test "" "" "")
    add_test(NAME "${name}"
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks} ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:${target}> ${MPIEXEC_POSTFLAGS} ${test_UNPARSED_ARGUMENTS})
endfunction()

function(avwis_add_python_test name script)
    cmake_parse_arguments(PARSE_ARGV 2 test "" "" "")
    add_test(NAME "${name}"
             COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/${script}" ${test_UNPARSED_ARGUMENTS})
endfunction()
