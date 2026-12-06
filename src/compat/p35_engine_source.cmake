# Retain the installed CMake project/dependency cache; replace exactly one
# target source with an instrumented project-owned copy. Other builds ignore
# this hook even if CMAKE_PROJECT_INCLUDE remains in the shared cache.
if(PROJECT_NAME STREQUAL "gemma4e_open_extension" AND
   (FLM_EXTENSION_ENGINE_HEADER STREQUAL "p35_engine_overrides.hpp" OR
    FLM_EXTENSION_ENGINE_HEADER STREQUAL "p35_engine_shadow_overrides.hpp" OR
    FLM_EXTENSION_ENGINE_HEADER STREQUAL "p35_engine_rms_shadow_overrides.hpp"))
    function(p35_replace_engine_source)
        set(_original "${CMAKE_CURRENT_SOURCE_DIR}/src/detail/gemma4e_npu/gemma4e_npu.cpp")
        if(NOT EXISTS "${P35_TRACE_CPP}")
            message(FATAL_ERROR "P35_TRACE_CPP source copy missing")
        endif()
        get_target_property(_sources gemma4e_open_extension SOURCES)
        list(FIND _sources "${_original}" _index)
        if(_index EQUAL -1)
            message(FATAL_ERROR "Original engine translation unit missing")
        endif()
        list(REMOVE_ITEM _sources "${_original}")
        list(APPEND _sources "${P35_TRACE_CPP}")
        set_property(TARGET gemma4e_open_extension PROPERTY SOURCES "${_sources}")
        target_include_directories(gemma4e_open_extension PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src/detail/gemma4e_npu")
    endfunction()
    cmake_language(DEFER CALL p35_replace_engine_source)
endif()
