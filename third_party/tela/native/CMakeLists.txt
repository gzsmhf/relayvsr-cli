# Vendored subset of tela's native runtime (model-agnostic core / kernels / gpu /
# plan / lora / nn / vram / common). Upstream: https://github.com/sfumato-ai/tela
# Licensed under the Business Source License 1.1 — see ../LICENSE and
# ../THIRD_PARTY_NOTICES.txt. This file is a trimmed copy of upstream
# native/CMakeLists.txt that defines only the targets RelayVSR links against.

cmake_minimum_required(VERSION 3.28)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86 89 120)
endif()

project(tela LANGUAGES CXX CUDA)

option(TELA_WARNINGS_AS_ERRORS "Treat compiler warnings as errors on tela targets" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(MSVC)
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/utf-8;/Zc:preprocessor;/Zc:__cplusplus;/bigobj>")
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

find_package(CUDAToolkit REQUIRED)

find_package(Threads REQUIRED)

set(TELA_HAS_SM120A_ENABLED OFF)
set(_tela_120a_archs)
set(_tela_archs)
foreach(_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
  if(NOT _arch MATCHES "^(native|all|all-major)$")
    list(APPEND _tela_archs ${_arch})
    continue()
  endif()
  foreach(_cc 120 121)
    try_compile(_compiled SOURCE_FROM_CONTENT sm_${_cc}.cu
                "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == ${_cc}0\n#error tela: sm_${_cc} is built\n#endif\nint main() { return 0; }\n"
                NO_CACHE LOG_DESCRIPTION "Does ${_arch} build sm_${_cc}?"
                CMAKE_FLAGS -DCMAKE_CUDA_ARCHITECTURES=${_arch} OUTPUT_VARIABLE _diagnostic)
    if(_diagnostic MATCHES "tela: sm_${_cc} is built")
      list(APPEND _tela_archs ${_cc})
    endif()
  endforeach()
endforeach()
foreach(_arch IN LISTS _tela_archs)
  if(_arch MATCHES "^(12[01])(a|f)?$")
    list(APPEND _tela_120a_archs ${CMAKE_MATCH_1})
  endif()
endforeach()
list(REMOVE_DUPLICATES _tela_120a_archs)
if(_tela_120a_archs AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
  set(TELA_HAS_SM120A_ENABLED ON)
endif()
set(_tela_cuda_archs_list ${CMAKE_CUDA_ARCHITECTURES})
if(CMAKE_CUDA_ARCHITECTURES STREQUAL "native" AND _tela_archs)
  set(_tela_cuda_archs_list ${_tela_archs})
endif()
list(JOIN _tela_cuda_archs_list "," _tela_cuda_archs_str)
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated/tela_cuda_archs.h"
     CONTENT "#pragma once\n#define TELA_CUDA_ARCHITECTURES_STR \"@_tela_cuda_archs_str@\"\n"
     @ONLY)

function(tela_apply_warnings target)
  get_target_property(_type ${target} TYPE)
  if(_type STREQUAL "INTERFACE_LIBRARY")
    return()
  endif()
  if(MSVC)
    set(_msvc_flags /W4 /utf-8 /Zc:preprocessor /Zc:__cplusplus /bigobj /wd4100 /wd4244 /wd4267 /wd4324)
    if(TELA_WARNINGS_AS_ERRORS)
      list(APPEND _msvc_flags /WX)
    endif()
    target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${_msvc_flags}>")
    target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/Zc:preprocessor,/Zc:__cplusplus,/bigobj,/permissive>")
  else()
    set(_cxx_flags -Wall -Wextra -Wno-missing-field-initializers)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      list(APPEND _cxx_flags -Wno-dangling-reference)
    endif()
    if(TELA_WARNINGS_AS_ERRORS)
      list(APPEND _cxx_flags -Werror)
    endif()
    target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${_cxx_flags}>")
  endif()
  target_compile_options(${target} PRIVATE
    "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:--ptxas-options=--warn-on-local-memory-usage>"
  )
endfunction()

function(tela_library name)
  file(GLOB_RECURSE _sources CONFIGURE_DEPENDS ${ARGN})
  add_library(${name} STATIC ${_sources})
  tela_apply_warnings(${name})
endfunction()

# ---------------------------------------------------------------------------
# tela_core
# ---------------------------------------------------------------------------
set(_tela_os_sources
  src/core/os/mem.cpp
  src/core/os/proc.cpp
  src/core/os/term.cpp
  src/core/os/fs.cpp
)

add_library(tela_core STATIC
  src/core/arena.cpp
  src/core/check.cpp
  src/core/fetch.cpp
  src/core/heap.cpp
  src/core/log.cpp
  ${_tela_os_sources}
  src/core/perf.cpp
  src/core/pinned_uploader.cpp
  src/core/ring.cpp
  src/core/safetensors.cpp
  src/core/spill_file.cpp
)
tela_apply_warnings(tela_core)
target_include_directories(tela_core PUBLIC src include)
target_include_directories(tela_core SYSTEM PRIVATE third_party)
target_link_libraries(tela_core PUBLIC CUDA::cudart)
if(UNIX AND NOT APPLE)
  target_link_libraries(tela_core PRIVATE ${CMAKE_DL_LIBS})
elseif(WIN32)
  target_link_libraries(tela_core PRIVATE shell32)
endif()

# ---------------------------------------------------------------------------
# tela_kernels
# ---------------------------------------------------------------------------
file(GLOB_RECURSE _tela_kernel_sources CONFIGURE_DEPENDS src/kernels/*.cpp src/kernels/*.cu)
list(FILTER _tela_kernel_sources EXCLUDE REGEX "(^|/)w4a4_c\\.cu$")
set(_tela_kernel_120a_sources ${_tela_kernel_sources})
list(FILTER _tela_kernel_sources EXCLUDE REGEX "_120a\\.cu$")
list(FILTER _tela_kernel_120a_sources INCLUDE REGEX "_120a\\.cu$")
add_library(tela_kernels STATIC ${_tela_kernel_sources})
target_link_libraries(tela_kernels PUBLIC tela_core CUDA::cublasLt)
target_include_directories(tela_kernels PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_include_directories(tela_kernels SYSTEM PRIVATE third_party/cutlass/include)
tela_apply_warnings(tela_kernels)
if(_tela_kernel_120a_sources AND TELA_HAS_SM120A_ENABLED)
  add_library(tela_kernels_120a OBJECT ${_tela_kernel_120a_sources})
  target_include_directories(tela_kernels_120a PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
  target_include_directories(tela_kernels_120a SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/cutlass/include)
  set_target_properties(tela_kernels_120a PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.9" AND CMAKE_VERSION VERSION_GREATER_EQUAL "3.31")
    set_target_properties(tela_kernels_120a PROPERTIES CUDA_ARCHITECTURES "120f-real")
  elseif(CMAKE_VERSION VERSION_LESS "3.31")
    set_target_properties(tela_kernels_120a PROPERTIES CUDA_ARCHITECTURES OFF)
    foreach(_a IN LISTS _tela_120a_archs)
      target_compile_options(tela_kernels_120a PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:-gencode=arch=compute_${_a}a,code=sm_${_a}a>"
      )
    endforeach()
  else()
    set(_tela_120_real_archs)
    foreach(_a IN LISTS _tela_120a_archs)
      list(APPEND _tela_120_real_archs "${_a}a-real")
    endforeach()
    set_target_properties(tela_kernels_120a PROPERTIES CUDA_ARCHITECTURES "${_tela_120_real_archs}")
  endif()
  target_link_libraries(tela_kernels_120a PRIVATE tela_core)
  tela_apply_warnings(tela_kernels_120a)
  target_compile_definitions(tela_kernels PRIVATE TELA_HAVE_SM120_ARCH=1)
  target_sources(tela_kernels PRIVATE $<TARGET_OBJECTS:tela_kernels_120a>)
endif()

file(GLOB tela_spark_sources CONFIGURE_DEPENDS src/kernels/attn/spark/*.cu)
list(FILTER tela_spark_sources EXCLUDE REGEX "reblock(_project)?\\.cu$")
set_source_files_properties(${tela_spark_sources} PROPERTIES COMPILE_OPTIONS --use_fast_math)

# ---------------------------------------------------------------------------
# tela_gpu / tela_plan / tela_lora / tela_nn / tela_vram / tela_common
# ---------------------------------------------------------------------------
tela_library(tela_gpu src/gpu/*.cpp)
target_link_libraries(tela_gpu PUBLIC tela_kernels)

tela_library(tela_plan src/plan/*.cpp src/plan/*.cu)
target_link_libraries(tela_plan PUBLIC tela_kernels)

tela_library(tela_lora src/lora/*.cpp src/lora/*.cu)
target_link_libraries(tela_lora PUBLIC tela_kernels)
target_include_directories(tela_lora SYSTEM PRIVATE third_party)

add_library(tela_nn STATIC
  src/nn/norm.cpp
  src/nn/linear.cpp
  src/nn/mlp.cpp
)
target_link_libraries(tela_nn PUBLIC tela_kernels tela_lora)
tela_apply_warnings(tela_nn)

add_library(tela_vram STATIC
  src/models/common/vram.cpp
)
target_include_directories(tela_vram PUBLIC src)
target_link_libraries(tela_vram PUBLIC tela_core CUDA::cudart)
tela_apply_warnings(tela_vram)

add_library(tela_common STATIC
  src/models/common/blob_store.cpp
  src/models/common/dial.cpp
  src/models/common/graph.cpp
  src/models/common/horizon_basis.cu
  src/models/common/plato_key.cpp
  src/models/common/sampler.cu
  src/models/common/guidance.cu
  src/models/common/quantize.cpp
  src/models/common/hessian.cu
  src/models/common/tokenizer.cpp
  src/models/common/tokenizer_load.cpp
  src/models/common/fit.cpp
  src/models/common/tile.cpp
  src/models/common/resample.cpp
)
target_link_libraries(tela_common PUBLIC tela_vram tela_nn tela_gpu tela_plan)
target_include_directories(tela_common SYSTEM PRIVATE third_party)
target_compile_definitions(tela_common PRIVATE TELA_ASSETS_DIR="${PROJECT_SOURCE_DIR}/assets")
tela_apply_warnings(tela_common)
