set(AVWIS_EXPECTED_BACKEND "auto" CACHE STRING "AMReX backend required by this AVWiS build")
set_property(CACHE AVWIS_EXPECTED_BACKEND PROPERTY STRINGS auto cpu mpi cuda)
set(avwis_supported_backends auto cpu mpi cuda)
if (NOT AVWIS_EXPECTED_BACKEND IN_LIST avwis_supported_backends)
    message(FATAL_ERROR "Set AVWIS_EXPECTED_BACKEND to auto, cpu, mpi, or cuda.")
endif()

if (AMReX_CUDA)
    set(avwis_detected_backend cuda)
elseif (AMReX_HIP OR AMReX_SYCL)
    string(TOLOWER "${AMReX_GPU_BACKEND}" avwis_detected_backend)
elseif (AMReX_MPI)
    set(avwis_detected_backend mpi)
else()
    set(avwis_detected_backend cpu)
endif()
if (NOT AVWIS_EXPECTED_BACKEND STREQUAL "auto" AND
    NOT AVWIS_EXPECTED_BACKEND STREQUAL avwis_detected_backend)
    message(FATAL_ERROR
        "AVWIS_EXPECTED_BACKEND=${AVWIS_EXPECTED_BACKEND} but AMReX_DIR='${AMReX_DIR}' "
        "provides the ${avwis_detected_backend} backend (MPI=${AMReX_MPI}, GPU=${AMReX_GPU_BACKEND}).")
endif()

# AMReX::amrex aliases the last configured AMReX dimension.
if (NOT AMReX_SPACEDIM MATCHES "(^|;)3$" OR
    NOT AMReX_PRECISION STREQUAL "DOUBLE" OR NOT AMReX_LSOLVERS)
    message(FATAL_ERROR
        "AVWiS requires 3D double-precision AMReX with linear solvers. "
        "AMReX_DIR='${AMReX_DIR}' provides dimensions '${AMReX_SPACEDIM}', "
        "precision '${AMReX_PRECISION}', and linear solvers '${AMReX_LSOLVERS}'.")
endif()
message(STATUS "AVWiS AMReX backend: ${avwis_detected_backend} (MPI=${AMReX_MPI})")
