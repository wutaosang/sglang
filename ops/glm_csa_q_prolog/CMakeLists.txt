cmake_minimum_required(VERSION 3.16)

set(CMAKE_ASC_RUN_MODE "npu" CACHE STRING "Run mode: npu, sim")
set(CMAKE_ASC_ARCHITECTURES "dav-3510" CACHE STRING "NPU architecture: dav-3510")

option(BUILD_TORCH_SO
    "Build PyTorch TORCH_LIBRARY shared library (libglm_csa_q_prolog_cce.so)"
    OFF)
# OFF (default): launch on the current NPU stream directly. ON: dispatch via torch_npu
# OpCommand::RunOpApi + stream(false). On torch_npu 2.13 / CANN 9.2.0 the RunOpApi path captures
# into NPUGraph but the kernel is not re-executed on replay (output stays at the captured value),
# while the direct launch replays correctly.
option(Q_PROLOG_USE_OPCOMMAND "Dispatch via torch_npu OpCommand::RunOpApi (see comment above)" OFF)

find_package(ASC REQUIRED)

project(glm_csa_q_prolog LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ============================================================================
# Target 1: Standalone direct-invoke accuracy & latency binary
# ============================================================================

add_executable(glm_csa_q_prolog
    src/glm_csa_q_prolog.asc
    src/q_prolog_launch.asc
)

target_include_directories(glm_csa_q_prolog PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(glm_csa_q_prolog PRIVATE
    m
)

target_compile_options(glm_csa_q_prolog PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=${CMAKE_ASC_ARCHITECTURES}>
    $<$<COMPILE_LANGUAGE:ASC>:-O3>
)

# ============================================================================
# Target 2: PyTorch TORCH_LIBRARY shared library for sglang
#   Artifact : libglm_csa_q_prolog_cce.so
#   Python   : torch.ops.load_library("/path/to/libglm_csa_q_prolog_cce.so")
#              q, q_lora = torch.ops.cce.glm_csa_q_prolog(...)
# ============================================================================

if(BUILD_TORCH_SO)
    if(UNIX)
        set(_asc_proc "${CMAKE_SYSTEM_PROCESSOR}")
        if(NOT _asc_proc)
            execute_process(COMMAND uname -m
                OUTPUT_VARIABLE _asc_proc
                OUTPUT_STRIP_TRAILING_WHITESPACE)
        endif()
        set(SYSTEM_PREFIX "${_asc_proc}-linux")
    endif()

    if(DEFINED ENV{ASCEND_HOME_PATH} AND NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
        set(ASCEND_DIR "$ENV{ASCEND_HOME_PATH}")
    elseif(EXISTS "/usr/local/Ascend/ascend-toolkit/latest")
        set(ASCEND_DIR "/usr/local/Ascend/ascend-toolkit/latest")
    elseif(EXISTS "/usr/local/Ascend/latest")
        set(ASCEND_DIR "/usr/local/Ascend/latest")
    else()
        message(FATAL_ERROR "Ascend toolkit not found. Source set_env.sh or set ASCEND_HOME_PATH.")
    endif()

    find_package(Python3 COMPONENTS Interpreter REQUIRED)

    execute_process(
        COMMAND ${Python3_EXECUTABLE} -c "import torch; print(torch.utils.cmake_prefix_path)"
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE TORCH_CMAKE_PREFIX_PATH
        RESULT_VARIABLE _torch_rc
    )
    if(NOT _torch_rc EQUAL 0 OR "${TORCH_CMAKE_PREFIX_PATH}" STREQUAL "")
        message(FATAL_ERROR "Failed to locate PyTorch via ${Python3_EXECUTABLE}")
    endif()
    find_package(Torch REQUIRED HINTS ${TORCH_CMAKE_PREFIX_PATH})

    execute_process(
        COMMAND ${Python3_EXECUTABLE} -c "import os, torch_npu; print(os.path.dirname(torch_npu.__file__))"
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE TORCH_NPU_PATH
        RESULT_VARIABLE _torch_npu_rc
    )
    if(NOT _torch_npu_rc EQUAL 0 OR "${TORCH_NPU_PATH}" STREQUAL "")
        message(FATAL_ERROR "Failed to locate torch_npu via ${Python3_EXECUTABLE}")
    endif()
    set(TORCH_NPU_INCLUDE_DIRS "${TORCH_NPU_PATH}/include")
    set(TORCH_NPU_LIBRARIES "${TORCH_NPU_PATH}/lib")

    add_library(glm_csa_q_prolog_cce SHARED
        src/q_prolog_launch.asc
        op_extension/q_prolog_torch.cpp
        op_extension/register.cpp
    )

    target_include_directories(glm_csa_q_prolog_cce PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/op_extension
        ${TORCH_INCLUDE_DIRS}
        ${TORCH_NPU_INCLUDE_DIRS}
        ${ASCEND_DIR}/include
        ${ASCEND_DIR}/${SYSTEM_PREFIX}/include
    )

    if(Q_PROLOG_USE_OPCOMMAND AND EXISTS "${TORCH_NPU_INCLUDE_DIRS}/torch_npu/csrc/framework/OpCommand.h")
        target_compile_definitions(glm_csa_q_prolog_cce PRIVATE Q_PROLOG_USE_OPCOMMAND=1)
        message(STATUS "glm_csa_q_prolog_cce: dispatch=OpCommand::RunOpApi (NOT recorded by NPUGraph capture; see q_prolog_torch.cpp)")
    else()
        target_compile_definitions(glm_csa_q_prolog_cce PRIVATE Q_PROLOG_USE_OPCOMMAND=0)
        message(STATUS "glm_csa_q_prolog_cce: dispatch=direct launch on current NPU stream (NPUGraph-capturable)")
    endif()

    target_compile_options(glm_csa_q_prolog_cce PRIVATE
        $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=${CMAKE_ASC_ARCHITECTURES}>
        $<$<COMPILE_LANGUAGE:ASC>:-O3>
        $<$<COMPILE_LANGUAGE:CXX>:-O3>
    )

    # Apply PyTorch ABI flags strictly to CXX sources; src/q_prolog_launch.asc crosses via pure C ABI.
    if(TORCH_CXX_FLAGS)
        set_source_files_properties(
            op_extension/q_prolog_torch.cpp
            op_extension/register.cpp
            PROPERTIES COMPILE_FLAGS "${TORCH_CXX_FLAGS}"
        )
    endif()

    target_link_directories(glm_csa_q_prolog_cce PRIVATE
        ${TORCH_NPU_LIBRARIES}
        ${ASCEND_DIR}/lib64
        ${ASCEND_DIR}/${SYSTEM_PREFIX}/lib64
    )

    target_link_libraries(glm_csa_q_prolog_cce PRIVATE
        ${TORCH_LIBRARIES}
        torch_npu
        ascendcl
        m
        dl
    )

    # Link with the ASC toolchain driver instead of the system linker. bisheng injects an
    # AscendProfCallbackGuard into every .asc object (StartAscendProf / ReportAscendProf / ...);
    # those symbols are only provided by the CANN runtime libraries that the bisheng driver adds
    # itself at link time. The standalone executable gets them for free, while the default CMake
    # link step drops the unused libs (--as-needed) and the dlopen()-ed .so then fails to load
    # with "undefined symbol: ReportAscendProf".
    set_target_properties(glm_csa_q_prolog_cce PROPERTIES
        LINKER_LANGUAGE ASC
        OUTPUT_NAME "glm_csa_q_prolog_cce"
        BUILD_RPATH "${TORCH_NPU_LIBRARIES};${ASCEND_DIR}/lib64;${ASCEND_DIR}/${SYSTEM_PREFIX}/lib64"
    )

    message(STATUS "TORCH_LIBRARY module 'libglm_csa_q_prolog_cce.so' configured (arch=${CMAKE_ASC_ARCHITECTURES})")
endif()
