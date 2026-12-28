cmake_minimum_required(VERSION 3.28)

# 目标硬件：RTX 3060 = sm_86。必须在 add_subdirectory(tela) 之前定下来，
# 否则 tela 会按自己的默认值（86 89 120）编译，多出两套 sm_120a 目标文件。
set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "CUDA architectures" FORCE)

project(relayvsr LANGUAGES CXX CUDA)
enable_testing()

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

# ---------------------------------------------------------------------------
# tela 运行时（已 vendor 到 third_party/tela，见其 LICENSE）
#
# 只链接模型无关的 tela_common；它传递依赖 tela_nn / tela_kernels / tela_core /
# tela_gpu / tela_plan / tela_lora / tela_vram。
#
# 默认使用仓库内 vendored 的 tela 运行时子集，无需另装 tela。
# 仍可用 -DTELA_ROOT=<外部 tela 仓库根目录> 指向完整 tela 仓库。
#
# EXCLUDE_FROM_ALL 是关键：不加它，默认 `all` 会把 tela 的全部 target
# 一起编译。加上之后，只有被本项目 target 依赖的库才会被构建。
set(TELA_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/tela" CACHE PATH "tela 仓库根目录（默认使用仓库内 vendored 子集）")
if(NOT EXISTS "${TELA_ROOT}/native/CMakeLists.txt")
  message(FATAL_ERROR "找不到 tela：${TELA_ROOT}/native/CMakeLists.txt（用 -DTELA_ROOT=... 指定）")
endif()

set(TELA_TESTS OFF CACHE BOOL "不构建 tela 的测试" FORCE)
set(TELA_ROOFLINE_BENCH OFF CACHE BOOL "不构建 tela 的 roofline benchmark" FORCE)
add_subdirectory("${TELA_ROOT}/native" tela_build EXCLUDE_FROM_ALL)

# ---------------------------------------------------------------------------
# 目标
# ---------------------------------------------------------------------------
add_executable(relayvsr_smoke tests/l0/smoke.cpp)
target_include_directories(relayvsr_smoke PRIVATE src)
target_link_libraries(relayvsr_smoke PRIVATE tela_common)

add_executable(convrot_spike tests/l0/convrot_spike.cpp)
target_include_directories(convrot_spike PRIVATE src)
target_link_libraries(convrot_spike PRIVATE tela_common)

# 模型配置解析：从权重 metadata 的 config JSON + 张量 shape 推导全部结构参数。
# nlohmann/json 借用 tela 的 third_party（header-only）。
add_library(relay_config STATIC src/models/relayvsr/config.cpp)
target_include_directories(relay_config PUBLIC src)
target_include_directories(relay_config SYSTEM PRIVATE "${TELA_ROOT}/native/third_party")
target_link_libraries(relay_config PUBLIC tela_core)

add_executable(config_check tests/l0/config_check.cpp)
target_link_libraries(config_check PRIVATE relay_config)

# DiT 权重加载：5.16 GB 一次性驻留 Arena，PinnedUploader 批量上传。
add_library(relay_dit_weights STATIC src/models/relayvsr/dit_weights.cpp)
target_link_libraries(relay_dit_weights PUBLIC relay_config tela_core)

add_executable(dit_weights_check tests/l0/dit_weights_check.cpp)
target_link_libraries(dit_weights_check PRIVATE relay_dit_weights)

# Flash 权重加载：F32 → BF16 host 转换 + 统计精度损失 + 上传。
add_library(relay_flash_weights STATIC src/models/relayvsr/flash_weights.cpp)
target_link_libraries(relay_flash_weights PUBLIC relay_config tela_core)

add_executable(flash_weights_check tests/l0/flash_weights_check.cpp)
target_link_libraries(flash_weights_check PRIVATE relay_flash_weights)

# 基础算子（CUDA）：pixel_unshuffle / pixel_shuffle，后续 T3.x 继续往里加。
add_library(relay_ops STATIC src/models/relayvsr/ops.cu)
target_include_directories(relay_ops PUBLIC src)
# ops.cu 的 patch_embed_gemm 用 linear::dense_gemm（cuBLASLt，在 tela_kernels 里）。
target_link_libraries(relay_ops PUBLIC tela_core tela_kernels)
# CUDA 源不继承 CXX 的 /utf-8；头文件里有中文注释，不加会报 C4819。
if(MSVC)
  target_compile_options(relay_ops PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/Zc:preprocessor,/Zc:__cplusplus,/bigobj,/permissive>")
endif()

# 测试公共支持：tests/l0/dump_reader.h（读 parity_dump.py 的导出，需要 nlohmann）。
add_library(relay_test_support INTERFACE)
target_include_directories(relay_test_support INTERFACE tests "${TELA_ROOT}/native/third_party")

add_executable(ops_pixel_shuffle_check tests/l0/ops_pixel_shuffle_check.cpp)
target_link_libraries(ops_pixel_shuffle_check PRIVATE relay_ops relay_test_support)

add_executable(ops_bicubic_check tests/l0/ops_bicubic_check.cpp)
target_link_libraries(ops_bicubic_check PRIVATE relay_ops relay_test_support)

add_executable(ops_rope_check tests/l0/ops_rope_check.cpp)
target_link_libraries(ops_rope_check PRIVATE relay_ops relay_test_support)

# time embedding / modulate 对拍要用 tela 的 nn::Linear / nn::AdaNorm。
add_executable(ops_time_check tests/l0/ops_time_check.cpp)
target_link_libraries(ops_time_check PRIVATE relay_ops relay_test_support tela_common)

add_executable(ops_patch_check tests/l0/ops_patch_check.cpp)
target_link_libraries(ops_patch_check PRIVATE relay_ops relay_test_support)

add_executable(ops_lq_proj_check tests/l0/ops_lq_proj_check.cpp)
target_link_libraries(ops_lq_proj_check PRIVATE relay_ops relay_test_support)

add_executable(ops_flash_encoders_check tests/l0/ops_flash_encoders_check.cpp)
target_link_libraries(ops_flash_encoders_check PRIVATE relay_ops relay_test_support)

# 窗口注意力（T4.x）：先 naive（T4.1），T4.3 再加 tile 版进同一个库。
add_library(relay_window_attn STATIC src/models/relayvsr/window_attn.cu)
target_include_directories(relay_window_attn PUBLIC src)
target_link_libraries(relay_window_attn PUBLIC tela_core)
if(MSVC)
  target_compile_options(relay_window_attn PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/Zc:preprocessor,/Zc:__cplusplus,/bigobj,/permissive>")
endif()

add_executable(ops_window_attn_check tests/l0/ops_window_attn_check.cpp)
target_link_libraries(ops_window_attn_check PRIVATE relay_window_attn relay_test_support)

# T4.2：三处调用点真实形状对拍（RoPE 用 relay_ops 的 apply_rope1）
add_executable(ops_window_attn_calls_check tests/l0/ops_window_attn_calls_check.cpp)
target_link_libraries(ops_window_attn_calls_check PRIVATE relay_window_attn relay_ops relay_test_support)

# T4.4：窗口注意力 naive vs tile 性能基准
add_executable(bench_window_attn tools/bench_window_attn.cpp)
target_link_libraries(bench_window_attn PRIVATE relay_window_attn)

# T5.1：Flash 解码器（condition 路径）
add_library(relay_flash STATIC src/models/relayvsr/flash.cpp)
target_link_libraries(relay_flash PUBLIC relay_ops relay_window_attn relay_flash_weights tela_common)

add_executable(flash_condition_check tests/l0/flash_condition_check.cpp)
target_link_libraries(flash_condition_check PRIVATE relay_flash relay_flash_weights relay_config relay_test_support)

# T5.2：Flash video 路径 + history
add_executable(flash_video_check tests/l0/flash_video_check.cpp)
target_link_libraries(flash_video_check PRIVATE relay_flash relay_flash_weights relay_config relay_test_support)

# T5.3：decode_frame 完整输出（spatial_head / residual / pixel_shuffle(16) / detail / bicubic）
add_executable(flash_finish_check tests/l0/flash_finish_check.cpp)
target_link_libraries(flash_finish_check PRIVATE relay_flash relay_flash_weights relay_config relay_test_support)

# T5.4：Flash decode 的窗口 / 帧循环 + 帧收集
add_executable(flash_decode_check tests/l0/flash_decode_check.cpp)
target_link_libraries(flash_decode_check PRIVATE relay_flash relay_flash_weights relay_config relay_test_support)

# T5.5：真实尺寸端到端对拍（84×152 → 1344×2432，31 帧跨窗口）
add_executable(flash_e2e_check tests/l0/flash_e2e_check.cpp)
target_link_libraries(flash_e2e_check PRIVATE relay_flash relay_flash_weights relay_config relay_test_support)

# T6.2：DiT 跨 chunk K/V cache（int8 + 每行 BF16 scale）
add_library(relay_cache STATIC src/models/relayvsr/cache.cpp)
target_include_directories(relay_cache PUBLIC src)
target_link_libraries(relay_cache PUBLIC relay_ops tela_core)

# T6.1：Wan DiT 单层 block（int8 线性 + 窗口自注意力 + cross-attn + GELU-tanh FFN + modulate）
add_library(relay_dit_block STATIC src/models/relayvsr/dit.cpp)
target_link_libraries(relay_dit_block PUBLIC relay_ops relay_window_attn relay_dit_weights relay_cache tela_common)

add_executable(dit_block_check tests/l0/dit_block_check.cpp)
target_link_libraries(dit_block_check PRIVATE relay_dit_block relay_dit_weights relay_config relay_test_support)

add_executable(dit_cache_check tests/l0/dit_cache_check.cpp)
target_link_libraries(dit_cache_check PRIVATE relay_dit_block relay_cache relay_dit_weights relay_config
                                             relay_test_support)

add_executable(dit_chunk_check tests/l0/dit_chunk_check.cpp)
target_link_libraries(dit_chunk_check PRIVATE relay_dit_block relay_cache relay_dit_weights relay_config
                                             relay_test_support)

add_executable(dit_full_check tests/l0/dit_full_check.cpp)
target_link_libraries(dit_full_check PRIVATE relay_dit_block relay_cache relay_dit_weights relay_config
                                            relay_test_support)

add_executable(dit_e2e_check tests/l0/dit_e2e_check.cpp)
target_link_libraries(dit_e2e_check PRIVATE relay_dit_block relay_cache relay_dit_weights relay_config
                                           relay_test_support)

# T7.2：视频 I/O（ffmpeg 子进程：读帧 / 探测 / 写 mp4 + 音轨复制）
add_library(relay_media STATIC src/engine/media.cpp)
target_include_directories(relay_media PUBLIC src)
target_link_libraries(relay_media PUBLIC tela_core)

# T7.1/T7.2：pipeline 调度/噪声/1 步 euler + 整链（mp4 → DiT → Flash → mp4）
add_library(relay_pipeline STATIC src/models/relayvsr/pipeline.cpp)
target_include_directories(relay_pipeline PUBLIC src)
target_link_libraries(relay_pipeline PUBLIC relay_ops relay_dit_block relay_flash relay_media tela_core tela_vram)

add_executable(pipeline_check tests/l0/pipeline_check.cpp)
target_link_libraries(pipeline_check PRIVATE relay_pipeline relay_test_support)

add_executable(pipeline_video_check tests/l0/pipeline_video_check.cpp)
target_link_libraries(pipeline_video_check PRIVATE relay_pipeline relay_test_support tela_core)

# T7.3：CLI（relayvsr --video --out [--detail --frames --seed]）与参数/错误信息测试
add_executable(relayvsr src/apps/relayvsr/main.cpp)
target_include_directories(relayvsr SYSTEM PRIVATE "${TELA_ROOT}/native/third_party")
target_link_libraries(relayvsr PRIVATE relay_pipeline tela_core)

add_executable(cli_check tests/l0/cli_check.cpp)
target_link_libraries(cli_check PRIVATE relay_media tela_core)
add_dependencies(cli_check relayvsr)

# T9.1：单进程 batch（PipelineSession 权重常驻）。
add_executable(batch_check tests/l0/batch_check.cpp)
target_link_libraries(batch_check PRIVATE relay_media tela_core relay_test_support)
add_dependencies(batch_check relayvsr)

# T8.2：流式写出（ClipWriter）+ 流式 Flash 解码（decode_stream）
add_executable(stream_check tests/l0/stream_check.cpp)
target_link_libraries(stream_check PRIVATE relay_flash relay_flash_weights relay_config relay_ops relay_media
                                           relay_test_support tela_core)

# T8.1：CUDA Graph（DiT 单 chunk + Flash 逐帧）
add_executable(graph_check tests/l0/graph_check.cpp)
target_link_libraries(graph_check PRIVATE relay_dit_block relay_dit_weights relay_flash relay_flash_weights
                                          relay_config relay_ops relay_test_support tela_common tela_core)

# T8.3：[relay:perf] 结构化遥测
add_executable(perf_check tests/l0/perf_check.cpp)
target_link_libraries(perf_check PRIVATE relay_pipeline tela_core)

# T8.4：L0 原语 oracle（新算子 / 小算子）+ L1 整模型权重加载与小规模前向
add_executable(ops_primitives_check tests/l0/ops_primitives_check.cpp)
target_link_libraries(ops_primitives_check PRIVATE relay_ops tela_core)

add_executable(l1_model_check tests/l1/model_check.cpp)
target_link_libraries(l1_model_check PRIVATE relay_dit_block relay_flash relay_dit_weights relay_flash_weights
                                              relay_config relay_ops tela_core tela_common)

# ---------------------------------------------------------------------------
# T8.4 CTest：L0 = 内核/原语 oracle；L1 = 整模型权重加载与前向
#   路径可通过 -DRELAY_TEST_DUMP_DIR=... / -DRELAY_DIT_CKPT=... / -DRELAY_FLASH_CKPT=... 覆盖。
#   缺少对应 dump 或权重的测试在 configure 时禁用（不产生假绿）。
# ---------------------------------------------------------------------------
set(RELAY_TEST_DUMP_DIR "${CMAKE_SOURCE_DIR}/tools/dump" CACHE PATH "parity dump directory")
set(RELAY_TEST_WORK_DIR "${CMAKE_BINARY_DIR}/ctest_work" CACHE PATH "writable dir for CLI/media ctest cases")
set(RELAY_DIT_CKPT "$ENV{RELAY_DIT_CKPT}" CACHE FILEPATH "DiT checkpoint for ctest (default: RELAY_DIT_CKPT env)")
set(RELAY_FLASH_CKPT "$ENV{RELAY_FLASH_CKPT}" CACHE FILEPATH "Flash checkpoint for ctest (default: RELAY_FLASH_CKPT env)")

function(relay_add_test name label)
  cmake_parse_arguments(ARG "" "" "ARGS;REQUIRES" ${ARGN})
  add_test(NAME ${name} COMMAND ${name} ${ARG_ARGS})
  set_tests_properties(${name} PROPERTIES LABELS "${label}" RUN_SERIAL TRUE TIMEOUT 1200)
  foreach(req IN LISTS ARG_REQUIRES)
    if(NOT EXISTS "${req}")
      set_tests_properties(${name} PROPERTIES DISABLED TRUE)
      message(STATUS "[relayvsr] ctest ${name} disabled (missing ${req})")
      break()
    endif()
  endforeach()
endfunction()

set(_rd "${RELAY_TEST_DUMP_DIR}")
relay_add_test(relayvsr_smoke l0)
relay_add_test(config_check l0 ARGS "${RELAY_DIT_CKPT}" "${RELAY_FLASH_CKPT}"
               REQUIRES "${RELAY_DIT_CKPT}" "${RELAY_FLASH_CKPT}")
relay_add_test(dit_weights_check l1 ARGS "${RELAY_DIT_CKPT}" REQUIRES "${RELAY_DIT_CKPT}")
relay_add_test(flash_weights_check l1 ARGS "${RELAY_FLASH_CKPT}" REQUIRES "${RELAY_FLASH_CKPT}")
relay_add_test(l1_model_check l1 ARGS "${RELAY_DIT_CKPT}" "${RELAY_FLASH_CKPT}"
               REQUIRES "${RELAY_DIT_CKPT}" "${RELAY_FLASH_CKPT}")
relay_add_test(convrot_spike l0 ARGS "${_rd}/convrot_spike" REQUIRES "${_rd}/convrot_spike/manifest.json")

relay_add_test(ops_pixel_shuffle_check l0 ARGS "${_rd}/pixel_shuffle"
               REQUIRES "${_rd}/pixel_shuffle/manifest.json")
relay_add_test(ops_bicubic_check l0 ARGS "${_rd}/bicubic" REQUIRES "${_rd}/bicubic/manifest.json")
relay_add_test(ops_rope_check l0 ARGS "${_rd}/rope" REQUIRES "${_rd}/rope/manifest.json")
relay_add_test(ops_time_check l0 ARGS "${_rd}/time" "${RELAY_DIT_CKPT}"
               REQUIRES "${_rd}/time/manifest.json" "${RELAY_DIT_CKPT}")
relay_add_test(ops_patch_check l0 ARGS "${_rd}/patch" REQUIRES "${_rd}/patch/manifest.json")
relay_add_test(ops_lq_proj_check l0 ARGS "${_rd}/lq_proj" REQUIRES "${_rd}/lq_proj/manifest.json")
relay_add_test(ops_flash_encoders_check l0 ARGS "${_rd}/flash_encoders"
               REQUIRES "${_rd}/flash_encoders/manifest.json")
relay_add_test(ops_window_attn_check l0 ARGS "${_rd}/window_attn"
               REQUIRES "${_rd}/window_attn/manifest.json")
relay_add_test(ops_window_attn_calls_check l0 ARGS "${_rd}/window_attn_calls"
               REQUIRES "${_rd}/window_attn_calls/manifest.json")
relay_add_test(ops_primitives_check l0)

relay_add_test(flash_condition_check l0 ARGS "${_rd}/flash_condition" "${RELAY_FLASH_CKPT}"
               REQUIRES "${_rd}/flash_condition/manifest.json" "${RELAY_FLASH_CKPT}")
relay_add_test(flash_video_check l0 ARGS "${_rd}/flash_video" "${RELAY_FLASH_CKPT}"
               REQUIRES "${_rd}/flash_video/manifest.json" "${RELAY_FLASH_CKPT}")
relay_add_test(flash_finish_check l0 ARGS "${_rd}/flash_finish" "${RELAY_FLASH_CKPT}"
               REQUIRES "${_rd}/flash_finish/manifest.json" "${RELAY_FLASH_CKPT}")
relay_add_test(flash_decode_check l0 ARGS "${_rd}/flash_decode" "${RELAY_FLASH_CKPT}"
               REQUIRES "${_rd}/flash_decode/manifest.json" "${RELAY_FLASH_CKPT}")
relay_add_test(flash_e2e_check l0 ARGS "${_rd}/flash_e2e" "${RELAY_FLASH_CKPT}"
               REQUIRES "${_rd}/flash_e2e/manifest.json" "${RELAY_FLASH_CKPT}")
relay_add_test(dit_block_check l0 ARGS "${_rd}/dit_block" "${RELAY_DIT_CKPT}"
               REQUIRES "${_rd}/dit_block/manifest.json" "${RELAY_DIT_CKPT}")
relay_add_test(dit_cache_check l0 ARGS "${_rd}/dit_cache" "${RELAY_DIT_CKPT}"
               REQUIRES "${_rd}/dit_cache/manifest.json" "${RELAY_DIT_CKPT}")
relay_add_test(dit_chunk_check l0 ARGS "${_rd}/dit_chunks" "${RELAY_DIT_CKPT}"
               REQUIRES "${_rd}/dit_chunks/manifest.json" "${RELAY_DIT_CKPT}")
relay_add_test(dit_full_check l0 ARGS "${_rd}/dit_full" "${RELAY_DIT_CKPT}"
               REQUIRES "${_rd}/dit_full/manifest.json" "${RELAY_DIT_CKPT}")
relay_add_test(dit_e2e_check l0 ARGS "${_rd}/dit_e2e" "${RELAY_DIT_CKPT}"
               REQUIRES "${_rd}/dit_e2e/manifest.json" "${RELAY_DIT_CKPT}")
relay_add_test(pipeline_check l0 ARGS "${_rd}/pipeline" REQUIRES "${_rd}/pipeline/manifest.json")
relay_add_test(pipeline_video_check l0
               ARGS "${RELAY_DIT_CKPT}" "${RELAY_FLASH_CKPT}" "${RELAY_TEST_WORK_DIR}/pipeline_video"
               REQUIRES "${RELAY_DIT_CKPT}" "${RELAY_FLASH_CKPT}")
relay_add_test(cli_check l0
               ARGS "${RELAY_DIT_CKPT}" "${RELAY_FLASH_CKPT}" "${RELAY_TEST_WORK_DIR}/cli"
               REQUIRES "${RELAY_DIT_CKPT}" "${RELAY_FLASH_CKPT}")
relay_add_test(batch_check l0
               ARGS "${RELAY_DIT_CKPT}" "${RELAY_FLASH_CKPT}" "${RELAY_TEST_WORK_DIR}/batch"
               REQUIRES "${RELAY_DIT_CKPT}" "${RELAY_FLASH_CKPT}")
relay_add_test(stream_check l0
               ARGS "${_rd}/flash_decode" "${RELAY_FLASH_CKPT}" "${RELAY_TEST_WORK_DIR}/stream"
               REQUIRES "${_rd}/flash_decode/manifest.json" "${RELAY_FLASH_CKPT}")
relay_add_test(graph_check l0
               ARGS "${_rd}/dit_full" "${_rd}/flash_decode" "${RELAY_DIT_CKPT}" "${RELAY_FLASH_CKPT}"
               REQUIRES "${_rd}/dit_full/manifest.json" "${_rd}/flash_decode/manifest.json"
                        "${RELAY_DIT_CKPT}" "${RELAY_FLASH_CKPT}")
relay_add_test(perf_check l0)

message(STATUS "[relayvsr] TELA_ROOT=${TELA_ROOT}")
message(STATUS "[relayvsr] CMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "[relayvsr] CMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}")
