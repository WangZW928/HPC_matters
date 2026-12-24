option(AVWIS_BUILD_CHANNEL "Build the MAC and native turbulent-channel applications" ON)
if (NOT AVWIS_BUILD_CHANNEL OR AMReX_HIP OR AMReX_SYCL OR NOT AMReX_PRECISION STREQUAL "DOUBLE")
    return()
endif()

# MAC channel operators shared by the application and verification targets.
set(AVWIS_CHANNEL_SOURCES
    src/channel/mac/AVWiSChannelMomentum.cpp
    src/channel/mac/AVWiSChannelSlab.cpp
    src/channel/mac/AVWiSChannelProjection.cpp
    src/channel/mac/AVWiSChannelDiagnostics.cpp
    src/channel/mac/AVWiSChannelCheckpoint.cpp)
add_library(avwis_turbulent_channel_support STATIC ${AVWIS_CHANNEL_SOURCES})
target_include_directories(avwis_turbulent_channel_support PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src/common
    ${CMAKE_CURRENT_SOURCE_DIR}/src/channel/mac)
target_link_libraries(avwis_turbulent_channel_support PUBLIC AMReX::amrex)
target_compile_features(avwis_turbulent_channel_support PUBLIC cxx_std_17)

add_executable(avwis_turbulent_channel applications/channel/mac/AVWiSTurbulentChannel.cpp)
target_link_libraries(avwis_turbulent_channel PRIVATE avwis_turbulent_channel_support)
if (AMReX_CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(avwis_turbulent_channel_support PRIVATE CUDA::cufft)
endif()

avwis_enable_cuda(avwis_turbulent_channel_support DEVICE_LINK ${AVWIS_CHANNEL_SOURCES})
avwis_enable_cuda(avwis_turbulent_channel DEVICE_LINK
    applications/channel/mac/AVWiSTurbulentChannel.cpp)

set(vwis_turbulent_channel_source
    applications/channel/native/VWiSTurbulentChannel.cpp
    applications/channel/native/VWiSTurbulentChannelCheckpoint.cpp)
add_executable(avwis_vwis_turbulent_channel ${vwis_turbulent_channel_source})
target_link_libraries(avwis_vwis_turbulent_channel PRIVATE
    avwis_general_run_io avwis_turbulent_channel_support)
avwis_enable_cuda(avwis_vwis_turbulent_channel DEVICE_LINK ${vwis_turbulent_channel_source})

if (BUILD_TESTING)
    set(channel_contract_source tests/contracts/AVWiSTurbulentChannelContract.cpp)
    add_executable(avwis_turbulent_channel_contract ${channel_contract_source})
    target_link_libraries(avwis_turbulent_channel_contract PRIVATE avwis_turbulent_channel_support)
    avwis_enable_cuda(avwis_turbulent_channel_contract DEVICE_LINK ${channel_contract_source})
    add_test(NAME avwis_turbulent_channel_contract COMMAND avwis_turbulent_channel_contract)
    add_test(NAME avwis_mac_time_audit
             COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/mac_time_audit.py
                     --exe $<TARGET_FILE:avwis_turbulent_channel>)
    set_tests_properties(avwis_mac_time_audit PROPERTIES TIMEOUT 150
        ENVIRONMENT "AMREX_THE_ARENA_INIT_SIZE=134217728")
    add_test(NAME avwis_turbulent_channel_audit
             COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/turbulent_channel_audit.py
                     --exe $<TARGET_FILE:avwis_turbulent_channel>
                     --work ${CMAKE_CURRENT_BINARY_DIR}/turbulent_channel_audit)
    set_tests_properties(avwis_turbulent_channel_contract avwis_turbulent_channel_audit
        PROPERTIES TIMEOUT 150 ENVIRONMENT "AMREX_THE_ARENA_INIT_SIZE=134217728")
    if (AMReX_MPI)
        set(channel_mpi_ranks 3)
        set(channel_mpi_backend CPU)
        if (AMReX_CUDA)
            option(AVWIS_TEST_CHANNEL_DUAL_GPU "Default to a two-rank channel MPI audit" OFF)
            set(channel_mpi_default 0)
            if (AVWIS_TEST_CHANNEL_DUAL_GPU)
                set(channel_mpi_default 2)
            endif()
            set(AVWIS_TEST_CHANNEL_GPUS "${channel_mpi_default}" CACHE STRING
                "Rank count for the CUDA channel MPI audit (0 disables the audit)")
            if (NOT AVWIS_TEST_CHANNEL_GPUS MATCHES "^(0|[2-9]|[1-9][0-9]+)$")
                message(FATAL_ERROR "AVWIS_TEST_CHANNEL_GPUS must be 0 or an integer of at least 2")
            endif()
            set(channel_mpi_ranks "${AVWIS_TEST_CHANNEL_GPUS}")
            set(channel_mpi_backend CUDA)
        endif()
        if (channel_mpi_ranks GREATER 0)
            find_package(MPI REQUIRED COMPONENTS CXX)
            set(channel_mpi_flags)
            foreach(flag IN LISTS MPIEXEC_PREFLAGS)
                list(APPEND channel_mpi_flags "--mpi-preflag=${flag}")
            endforeach()
            foreach(flag IN LISTS MPIEXEC_POSTFLAGS)
                list(APPEND channel_mpi_flags "--mpi-postflag=${flag}")
            endforeach()
            add_test(NAME avwis_turbulent_channel_mpi
                     COMMAND ${Python3_EXECUTABLE} -B
                             "${CMAKE_CURRENT_SOURCE_DIR}/tests/turbulent_channel_mpi.py"
                             --exe $<TARGET_FILE:avwis_turbulent_channel>
                             --work "${CMAKE_CURRENT_BINARY_DIR}/turbulent_channel_mpi"
                             --ranks ${channel_mpi_ranks} --backend ${channel_mpi_backend}
                             --mpi-exec "${MPIEXEC_EXECUTABLE}"
                             --mpi-numproc-flag=${MPIEXEC_NUMPROC_FLAG} ${channel_mpi_flags})
            set_tests_properties(avwis_turbulent_channel_mpi PROPERTIES
                                 TIMEOUT 360 PROCESSORS ${channel_mpi_ranks} RUN_SERIAL TRUE)
        endif()
    endif()

    if (AMReX_CUDA)
        set(vwis_channel_audit_backend cuda)
    else()
        set(vwis_channel_audit_backend cpu)
    endif()
    add_test(NAME avwis_vwis_turbulent_channel_audit
             COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/vwis_turbulent_channel_audit.py"
                 --mac $<TARGET_FILE:avwis_turbulent_channel> --vwis $<TARGET_FILE:avwis_vwis_turbulent_channel>
                 --backend ${vwis_channel_audit_backend} --work "${CMAKE_CURRENT_BINARY_DIR}/vwis_turbulent_channel_audit")
    set_tests_properties(avwis_vwis_turbulent_channel_audit PROPERTIES TIMEOUT 300)
endif()
