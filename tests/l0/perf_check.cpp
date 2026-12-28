// T8.3 验收：[relay:perf] 结构化遥测与 core/perf 接入。
//
// 覆盖：
//   - 无融合 / 无图 / 无回退时：cuda_graph=N/A、fallback=none、阶段耗时与 peak_vram 字段；
//   - 融合状态 ON/OFF(reason)、CUDA Graph ON(nodes, replays)、无回退；
//   - Graph 降级 / fusion 降级 / note 回退原因的 fallback=... 聚合与 token 清洗；
//   - reset 后状态清空；format 输出不含换行。
//
// 用法：perf_check

#include "core/perf.h"
#include "models/relayvsr/pipeline.h"

#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
  std::printf("[perf] %-66s %s\n", what.c_str(), ok ? "ok" : "FAIL");
  if (!ok) ++failures;
}

bool contains(const std::string& text, const std::string& needle) {
  return text.find(needle) != std::string::npos;
}

relay::PipelineStats sample_stats() {
  relay::PipelineStats stats;
  stats.read_ms = 12.0;
  stats.stage_a_ms = 34.0;
  stats.stage_b_ms = 67.0;
  stats.decode_ms = 55.0;
  stats.total_ms = 100.0;
  stats.peak_vram_bytes = std::size_t(512) << 20;
  return stats;
}

}  // namespace

int main() {
  try {
    // 1) fresh state
    tela::perf::state().reset();
    {
      const std::string line = relay::format_perf_summary(sample_stats());
      check(line.rfind("[relay:perf] cuda_graph=N/A", 0) == 0, "fresh: starts with [relay:perf] cuda_graph=N/A");
      check(contains(line, " fallback=none"), "fresh: fallback=none");
      check(contains(line,
                     " read=12.0ms dit=34.0ms vae=67.0ms decode=55.0ms total=100.0ms peak_vram=512.0MiB"),
            "fresh: stage timings and peak_vram fields");
      check(line.find('\n') == std::string::npos, "fresh: single line (no newline)");
    }

    // 2) fusion statuses + graph ON, clean fallback
    tela::perf::state().reset();
    tela::perf::state().record_fusion("modulate", true);
    tela::perf::state().record_fusion("swiglu", true);
    tela::perf::state().record_fusion("lq_norm_silu", false, tela::perf::OffReason{"bf16_unfused", false});
    tela::perf::state().record_fusion("rgb24_output", true);
    tela::perf::state().record_graph_capture(290);
    tela::perf::state().record_graph_replay(290);
    {
      const std::string line = relay::format_perf_summary(sample_stats());
      check(contains(line, "cuda_graph=ON(nodes=290,replays=2)"), "fusion: cuda_graph summary");
      check(contains(line, " modulate=ON"), "fusion: modulate=ON");
      check(contains(line, " swiglu=ON"), "fusion: swiglu=ON");
      check(contains(line, " lq_norm_silu=OFF(bf16_unfused)"), "fusion: lq_norm_silu=OFF(bf16_unfused)");
      check(contains(line, " rgb24_output=ON"), "fusion: rgb24_output=ON");
      check(contains(line, " fallback=none"), "fusion: clean run has fallback=none");
      check(!contains(line, "fallback=;"), "fusion: no empty fallback token");
    }

    // 3) fallback aggregation: graph warn, fusion warn, notes (count + reason + sanitized spaces)
    tela::perf::state().reset();
    tela::perf::state().record_fusion("lq_norm_silu", false, tela::perf::OffReason{"bf16_unfused", false});
    tela::perf::state().record_fusion("fused_probe", false, tela::perf::OffReason{"shape unsupported", true});
    tela::perf::state().record_graph_off(tela::perf::k_off_capture_failed);
    tela::perf::state().note("cuda_graph_error", "cudaErrorInvalidValue");
    tela::perf::state().note("cuda_graph_error", "second reason ignored for first-occurrence summary");
    tela::perf::state().note("host_pin_fallback", "pageable bounce");
    {
      const std::string line = relay::format_perf_summary(sample_stats());
      check(contains(line, "cuda_graph=OFF(capture_failed)"), "fallback: cuda_graph OFF reason");
      check(contains(line, " lq_norm_silu=OFF(bf16_unfused)"), "fallback: non-warn fusion OFF stays status only");
      check(contains(line, " fused_probe=OFF(shape_unsupported)"), "fallback: fusion reason sanitized");
      check(contains(line, " fallback=cuda_graph:capture_failed;fused_probe:shape_unsupported;"
                           "cuda_graph_error(x2:cudaErrorInvalidValue);host_pin_fallback(x1:pageable_bounce)"),
            "fallback: aggregated graph/fusion/notes reasons");
      check(!contains(line, "fallback=;") && !contains(line, "  "), "fallback: no empty/duplicate space tokens");
      check(line.find('\n') == std::string::npos, "fallback: single line (no newline)");
    }

    // 4) reset clears fusions / notes / graph
    tela::perf::state().reset();
    {
      const std::string line = relay::format_perf_summary(sample_stats());
      check(!contains(line, "modulate=") && !contains(line, "fused_probe=") && !contains(line, "cuda_graph_error"),
            "reset: clears fusions and notes");
      check(contains(line, "cuda_graph=N/A") && contains(line, "fallback=none"), "reset: clean graph/fallback");
    }

    std::printf("[perf] %s (%d failure%s)\n", failures == 0 ? "ALL OK" : "FAILED", failures,
                failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
  } catch (const std::exception& e) {
    std::printf("[perf] EXCEPTION: %s\n", e.what());
    return 1;
  }
}
