# CUDA AMReX headers require a CUDA compiler in the consuming translation units.
# Targets that perform device linking opt in explicitly.
function(avwis_enable_cuda target)
    if (AMReX_CUDA)
        cmake_parse_arguments(cuda "DEVICE_LINK" "" "" ${ARGN})
        set_source_files_properties(${cuda_UNPARSED_ARGUMENTS} PROPERTIES LANGUAGE CUDA)
        set_target_properties(${target} PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        if (cuda_DEVICE_LINK)
            set_target_properties(${target} PROPERTIES CUDA_RESOLVE_DEVICE_SYMBOLS ON)
        endif()
    endif()
endfunction()
