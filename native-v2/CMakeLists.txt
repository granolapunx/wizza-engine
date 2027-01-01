# ==============================================================================
# Wizza Native Runtime v5 — Unified Multi-TU CMake + Ninja Build System
# Strictly KERNEL32.DLL-only PE imports on Windows (/MT + static CUDA runtime).
# Targets: wizza_runtime, wizza-runtime, qwen4, qwen4-pipeline, muse, nemo, wave_a_test
# ==============================================================================
cmake_minimum_required(VERSION 3.24)
project(wizza_native_v2 VERSION 5.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# Enforce static CRT (/MT) and static CUDA runtime (-lcudart_static) -> KERNEL32.DLL only!
if(MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
endif()
set(CMAKE_CUDA_RUNTIME_LIBRARY "Static")

# RTX target selection is shared with both HyperCore builds.
option(WIZZA_FAST_MATH "Enable --use_fast_math on safe hot CUDA kernels (default OFF until benchmarked)" OFF)
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/WizzaRTX.cmake")

enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

message(STATUS "Wizza Native v2: CUDA ${CMAKE_CUDA_COMPILER_VERSION} arches=${CMAKE_CUDA_ARCHITECTURES} fast_math=${WIZZA_FAST_MATH}")

set(WIZZA_OUT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../bin" CACHE PATH "Wizza output directory")
# Plugin stems must match the Python and native loaders on both platforms.
set(WIZZA_SHLIB_PREFIX "")

# Helper flags for host & CUDA compilation
function(wizza_apply_common_opts target_name)
  target_compile_options(${target_name} PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/O2;/EHsc;/utf-8>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O3;-fPIC>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-O3;--threads=2;-Xcompiler=/O2,/MT,/EHsc,/utf-8,/bigobj>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O3;--threads=2;-Xcompiler=-O3,-fPIC>
  )
  if(WIN32)
    target_link_options(${target_name} PRIVATE /OPT:REF /OPT:ICF)
  else()
    target_link_libraries(${target_name} PRIVATE dl pthread rt)
  endif()
endfunction()

# ---- 1. wizza_platform (IOCP / O_DIRECT Multi-Thread Async File Reader) ------
add_library(wizza_platform STATIC
  runtime/src/platform/direct_file.cpp
)
target_include_directories(wizza_platform PUBLIC runtime/src runtime/include)
wizza_apply_common_opts(wizza_platform)
set_target_properties(wizza_platform PROPERTIES POSITION_INDEPENDENT_CODE ON)

# ---- 2. wizza_core_host (OBJECT lib so MSVC/ld keeps all dllexport symbols) ---
add_library(wizza_core_host OBJECT
  runtime/src/inference/execution.cpp
  runtime/src/inference/greedy.cpp
  runtime/src/inference/sampled.cpp
  runtime/src/inference/plugin_binding.cpp
)
target_include_directories(wizza_core_host PUBLIC runtime/include runtime/src)
wizza_apply_common_opts(wizza_core_host)
set_target_properties(wizza_core_host PROPERTIES POSITION_INDEPENDENT_CODE ON)

# ---- 3. wizza_q4_vnni (Separate AVX-512 VNNI Host TU for Qwen4/FlashNext) ----
if(WIZZA_HOST_X86)
  add_library(wizza_q4_vnni STATIC
    qwen4/qwen4_cpu_vnni.cpp
  )
  target_include_directories(wizza_q4_vnni PUBLIC qwen4 runtime/src runtime/include)
  target_compile_definitions(wizza_q4_vnni PUBLIC WIZZA_HAVE_VNNI_TU=1)
  if(MSVC)
    target_compile_options(wizza_q4_vnni PRIVATE /O2 /MT /arch:AVX512 /fp:precise /utf-8)
  else()
    target_compile_options(wizza_q4_vnni PRIVATE
      -O3 -fPIC -ffp-contract=off
      -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mf16c -mfma)
  endif()
  set_target_properties(wizza_q4_vnni PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

# ---- 4. wizza_runtime.{dll,so} -----------------------------------------------
add_library(wizza_runtime SHARED
  runtime/src/models/runtime_adapter.cu
  $<TARGET_OBJECTS:wizza_core_host>
)
target_include_directories(wizza_runtime PRIVATE runtime/include runtime/src)
target_link_libraries(wizza_runtime PRIVATE wizza_platform Threads::Threads)
wizza_apply_common_opts(wizza_runtime)
set_target_properties(wizza_runtime PROPERTIES
  OUTPUT_NAME "wizza_runtime"
  PREFIX "${WIZZA_SHLIB_PREFIX}"
  RUNTIME_OUTPUT_DIRECTORY "${WIZZA_OUT_ROOT}/wizza-runtime-v2"
  LIBRARY_OUTPUT_DIRECTORY "${WIZZA_OUT_ROOT}/wizza-runtime-v2"
  ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)

# ---- 5. wizza-runtime{.exe,} Unified 4-Model Central Host CLI ----------------
add_executable(wizza_runtime_host
  runtime/src/models/wizza_runtime_host.cpp
)
target_include_directories(wizza_runtime_host PRIVATE runtime/include runtime/src)
wizza_apply_common_opts(wizza_runtime_host)
set_target_properties(wizza_runtime_host PROPERTIES
  OUTPUT_NAME "wizza-runtime"
  RUNTIME_OUTPUT_DIRECTORY "${WIZZA_OUT_ROOT}/wizza-runtime-v2"
)

# ---- 6. qwen4.{dll,so} & qwen4-pipeline.{dll,so} (Unified 40L + 48L) ---------
function(wizza_add_qwen4_target tgt out_name)
  add_library(${tgt} SHARED qwen4/qwen4.cu)
  target_include_directories(${tgt} PRIVATE qwen4 runtime/include runtime/src)
  target_link_libraries(${tgt} PRIVATE wizza_platform Threads::Threads)
  if(WIZZA_HOST_X86)
    target_link_libraries(${tgt} PRIVATE wizza_q4_vnni)
    target_compile_definitions(${tgt} PRIVATE WIZZA_HAVE_VNNI_TU=1)
    if(MSVC)
      target_compile_options(${tgt} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/arch:AVX2>)
    else()
      target_compile_options(${tgt} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-mavx2,-mfma>)
    endif()
  endif()
  if(WIZZA_FAST_MATH)
    target_compile_options(${tgt} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>)
  endif()
  wizza_apply_common_opts(${tgt})
  set_target_properties(${tgt} PROPERTIES
    OUTPUT_NAME "${out_name}"
    PREFIX "${WIZZA_SHLIB_PREFIX}"
    RUNTIME_OUTPUT_DIRECTORY "${WIZZA_OUT_ROOT}/qwen4-native-v2"
    LIBRARY_OUTPUT_DIRECTORY "${WIZZA_OUT_ROOT}/qwen4-native-v2"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  )
endfunction()

wizza_add_qwen4_target(wizza_qwen4 "qwen4")
wizza_add_qwen4_target(wizza_qwen4_pipeline "qwen4-pipeline")

# ---- 7. muse.{dll,so} & nemo.{dll,so} (Unified Fast-Math Dense & Sparse) -----
add_library(wizza_muse SHARED muse/muse.cu)
target_include_directories(wizza_muse PRIVATE muse runtime/include runtime/src)
target_link_libraries(wizza_muse PRIVATE wizza_platform Threads::Threads)
target_compile_options(wizza_muse PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>)
wizza_apply_common_opts(wizza_muse)
set_target_properties(wizza_muse PROPERTIES
  OUTPUT_NAME "muse"
  PREFIX "${WIZZA_SHLIB_PREFIX}"
  RUNTIME_OUTPUT_DIRECTORY "${WIZZA_OUT_ROOT}/muse-native-v2"
  LIBRARY_OUTPUT_DIRECTORY "${WIZZA_OUT_ROOT}/muse-native-v2"
  ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)

add_library(wizza_nemo SHARED nemo/nemo.cu)
target_include_directories(wizza_nemo PRIVATE nemo runtime/include runtime/src)
target_link_libraries(wizza_nemo PRIVATE wizza_platform Threads::Threads)
if(WIZZA_HOST_X86)
  add_library(wizza_nemo_vnni STATIC
    nemo/nemo_cpu_vnni.cpp
  )
  target_include_directories(wizza_nemo_vnni PUBLIC nemo runtime/src runtime/include)
  if(MSVC)
    target_compile_options(wizza_nemo_vnni PRIVATE /O2 /MT /arch:AVX512 /fp:precise /utf-8)
  else()
    target_compile_options(wizza_nemo_vnni PRIVATE
      -O3 -fPIC -ffp-contract=off
      -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mf16c -mfma)
  endif()
  set_target_properties(wizza_nemo_vnni PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_compile_definitions(wizza_nemo PRIVATE WIZZA_NEMO_HAVE_VNNI=1)
  target_link_libraries(wizza_nemo PRIVATE wizza_nemo_vnni)
endif()
target_compile_options(wizza_nemo PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>)
wizza_apply_common_opts(wizza_nemo)
set_target_properties(wizza_nemo PROPERTIES
  OUTPUT_NAME "nemo"
  PREFIX "${WIZZA_SHLIB_PREFIX}"
  RUNTIME_OUTPUT_DIRECTORY "${WIZZA_OUT_ROOT}/nemo-native-v2"
  LIBRARY_OUTPUT_DIRECTORY "${WIZZA_OUT_ROOT}/nemo-native-v2"
  ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)

# ---- 8. Wave A Verification Test (Excluded from default release all target) --
add_executable(wave_a_test EXCLUDE_FROM_ALL runtime/tests/wave_a_test.cu)
target_include_directories(wave_a_test PRIVATE runtime/include runtime/src)
target_link_libraries(wave_a_test PRIVATE wizza_platform Threads::Threads)
wizza_apply_common_opts(wave_a_test)

# QA is opt-in. Run from the build tree, with assertions enabled in Release.
enable_testing()
add_executable(rtx_policy_test EXCLUDE_FROM_ALL
  runtime/tests/rtx_policy_test.cpp runtime/src/core/arch_defaults.cpp)
add_executable(execution_test EXCLUDE_FROM_ALL
  runtime/tests/execution_test.cpp $<TARGET_OBJECTS:wizza_core_host>)
add_executable(runtime_test EXCLUDE_FROM_ALL runtime/tests/runtime_test.cu)
foreach(name IN ITEMS index_loan_test split_schedule_test)
  add_executable(${name} EXCLUDE_FROM_ALL runtime/tests/${name}.cpp)
endforeach()
foreach(name IN ITEMS core_v3_kernels_test mvp2_kernels_test qwen_tiles_test)
  add_executable(${name} EXCLUDE_FROM_ALL runtime/tests/${name}.cu)
endforeach()
add_executable(rtx_route_test EXCLUDE_FROM_ALL runtime/tests/rtx_route_test.cpp
  runtime/src/spec/suffix_drafter.cpp runtime/src/spec/draft_source.cpp)
target_compile_features(rtx_route_test PRIVATE cxx_std_20)
add_executable(rtx_width_test EXCLUDE_FROM_ALL runtime/tests/rtx_width_test.cpp
  runtime/src/spec/draft_policy.cpp)
target_compile_definitions(rtx_width_test PRIVATE WIZZA_VERIFY_MAX_T=16)
target_compile_features(rtx_width_test PRIVATE cxx_std_20)
add_executable(rtx_micro_test EXCLUDE_FROM_ALL runtime/tests/rtx_micro_test.cpp)
target_compile_features(rtx_micro_test PRIVATE cxx_std_20)
set(WIZZA_RTX_TESTS rtx_micro_test rtx_width_test rtx_route_test rtx_policy_test execution_test runtime_test
  index_loan_test split_schedule_test core_v3_kernels_test mvp2_kernels_test qwen_tiles_test)
foreach(test IN LISTS WIZZA_RTX_TESTS)
  target_include_directories(${test} PRIVATE runtime/include runtime/src)
  target_link_libraries(${test} PRIVATE wizza_platform Threads::Threads)
  wizza_apply_common_opts(${test})
  target_compile_options(${test} PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/UNDEBUG>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-UNDEBUG>
    $<$<COMPILE_LANGUAGE:CUDA>:-UNDEBUG>)
  add_test(NAME ${test} COMMAND ${test})
endforeach()
add_test(NAME wave_a_test COMMAND wave_a_test)
add_custom_target(rtx_tests DEPENDS wave_a_test ${WIZZA_RTX_TESTS})
