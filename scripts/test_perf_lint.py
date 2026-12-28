#!/usr/bin/env python3
"""Self-tests for scripts/perf_lint.py; no compiler, CUDA toolkit, or GPU required."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import perf_lint  # noqa: E402


def write_case(root: Path, rel: str, content: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_is_dit_regex_matches_relayvsr_family() -> None:
    for rel in (
        "src/models/relayvsr/dit.cpp",
        "src/models/relayvsr/dit_graph.cpp",
        "src/models/relayvsr/dit_weights.cpp",
        "src/models/future_family/dit_blocks.cpp",
    ):
        assert perf_lint.DIT_FILE_RE.match(rel), f"expected DIT_FILE_RE match for {rel}"
    for rel in (
        "src/models/relayvsr/pipeline.cpp",
        "src/models/relayvsr/config.cpp",
        "src/engine/media.cpp",
    ):
        assert not perf_lint.DIT_FILE_RE.match(rel), f"unexpected DIT_FILE_RE match for {rel}"


def test_note_shadowing_scans_unmasked_strings() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_note_") as td:
        root = Path(td)
        bad = write_case(
            root,
            "src/models/relayvsr/dit.cpp",
            "\n".join(
                [
                    'perf::state().note("cuda_graph", "OFF(streamed_blocks)");',
                    'perf::state().note("modulate", "disabled");',
                    'perf::state().note("peak_vram", "manual");',
                    'perf::state().note("cuda_graph_error", "cudaErrorStreamCaptureUnsupported");',
                    '// perf::state().note("cuda_graph", "comment_ignored");',
                ]
            )
            + "\n",
        )
        findings = perf_lint.scan_file(bad, root=root)
        shadow = [f for f in findings if f.rule == "note-shadowing-perf-field"]
        assert [f.line for f in shadow] == [1, 2, 3], f"expected lines [1, 2, 3], got {shadow}"


def test_raw_relay_perf_log_in_dit() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_raw_") as td:
        root = Path(td)
        bad_dit = write_case(
            root,
            "src/models/relayvsr/dit_sampler.cpp",
            "\n".join(
                [
                    'log("[relay:perf]", "event=foo reason=bar");',
                    'std::printf("[relay:perf:warn] manual\\n");',
                    '// log("[relay:perf]", "comment_ignored");',
                    'std::printf("relayvsr", "normal_info_ok");',
                ]
            )
            + "\n",
        )
        findings = perf_lint.scan_file(bad_dit, root=root)
        raw = [f for f in findings if f.rule == "raw-relay-perf-log"]
        assert [f.line for f in raw] == [1, 2], f"expected lines [1, 2], got {raw}"

        ok_pipeline = write_case(
            root,
            "src/models/relayvsr/pipeline.cpp",
            'std::printf("[relay:perf] summary\\n");\n',
        )
        pipe_raw = [f for f in perf_lint.scan_file(ok_pipeline, root=root) if f.rule == "raw-relay-perf-log"]
        assert not pipe_raw, f"pipeline summary emitter must be allowed, got {pipe_raw}"


def test_hot_path_sync_alloc_and_annotations() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_hot_") as td:
        root = Path(td)
        bad = write_case(
            root,
            "src/models/relayvsr/pipeline.cpp",
            "\n".join(
                [
                    "CUDA_CHECK(cudaStreamSynchronize(stream));",
                    "CUDA_CHECK(cudaMalloc(&ptr_, bytes));",
                    "tela::gpu::sync_download(stream);",
                    "CUDA_CHECK(cudaMalloc(&ptr_, bytes)); // perf-lint-ok: cold one-time setup",
                    "CUDA_CHECK(cudaStreamSynchronize(stream)); // perf-lint-ok:",
                    "// perf-lint-ok: annotated line above",
                    "CUDA_CHECK(cudaStreamSynchronize(stream));",
                    "CUDA_CHECK(cudaStreamSynchronize(stream));",
                ]
            )
            + "\n",
        )
        findings = perf_lint.scan_file(bad, root=root)
        hit_lines = [f.line for f in findings if f.rule == "hot-path-sync-alloc"]
        assert hit_lines == [1, 2, 5, 8], f"expected lines [1, 2, 5, 8], got {hit_lines}"


def test_device_sync_and_sticky_cuda_error() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_cuda_") as td:
        root = Path(td)
        clear_line = "if (err != cudaSuccess) { (void)cudaGetLastError(); failed = true; }"
        bad = write_case(
            root,
            "src/models/relayvsr/dit.cpp",
            "\n".join(
                [
                    "cudaDeviceSynchronize();",
                    "if (err != cudaSuccess) { failed = true; }",
                    "bool ok = err == cudaSuccess;",
                    "// gap",
                    "// gap",
                    "// gap",
                    "// gap",
                    "// gap",
                    "// gap",
                    "// gap",
                    "// gap",
                    clear_line,
                ]
            )
            + "\n",
        )
        findings = perf_lint.scan_file(bad, root=root)
        assert [f.line for f in findings if f.rule == "device-sync"] == [1]
        assert [f.line for f in findings if f.rule == "sticky-cuda-error"] == [2]


def test_msvc_nested_lambda_capture() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_lambda_") as td:
        root = Path(td)
        path = write_case(
            root,
            "src/models/relayvsr/ops.cu",
            "\n".join(
                [
                    "void f() {",
                    "  auto outer = [&](auto x) {",
                    "    constexpr int kBlock = 32;",
                    "    auto inner = [&]() { return kBlock + x; };",
                    "    return inner();",
                    "  };",
                    "}",
                ]
            )
            + "\n",
        )
        text = path.read_text(encoding="utf-8")
        cf, mk = perf_lint.strip_comments_and_mask(text)
        findings = perf_lint.find_msvc_nested_lambda_captures("src/models/relayvsr/ops.cu", mk, text.splitlines())
        assert [f.line for f in findings if f.rule == "msvc-nested-lambda-capture"] == [4]


def test_annotation_requires_reason() -> None:
    assert perf_lint.is_allowed(["// perf-lint-ok: cold path"], 0)
    assert not perf_lint.is_allowed(["// perf-lint-ok:"], 0)
    assert perf_lint.is_allowed(["// perf-lint-ok: above"], 1)


def test_empty_tree_fails_closed() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_empty_") as td:
        findings, counts = perf_lint.scan_tree(Path(td))
        assert findings == []
        assert counts["dit_files"] == 0
        assert all(v == 0 for v in counts.values())


def test_live_repo_clean_and_counts_cover_layout() -> None:
    findings, counts = perf_lint.scan_tree(perf_lint.ROOT)
    assert not findings, f"live repo has perf_lint findings: {findings}"
    assert counts["dit_files"] >= 4, f"expected >= 4 dit files, got {counts}"
    assert counts["hot_files"] >= 18, f"expected >= 18 hot files, got {counts}"
    assert counts["app_files"] >= 1, f"expected CLI app files, got {counts}"
    assert counts["cu_files"] >= 2, f"expected CUDA kernel files, got {counts}"
    assert counts["engine_files"] >= 2, f"expected media engine files, got {counts}"


def main() -> int:
    tests = (
        test_is_dit_regex_matches_relayvsr_family,
        test_note_shadowing_scans_unmasked_strings,
        test_raw_relay_perf_log_in_dit,
        test_hot_path_sync_alloc_and_annotations,
        test_device_sync_and_sticky_cuda_error,
        test_msvc_nested_lambda_capture,
        test_annotation_requires_reason,
        test_empty_tree_fails_closed,
        test_live_repo_clean_and_counts_cover_layout,
    )
    for test in tests:
        test()
    print(f"PASS test_perf_lint ({len(tests)}/{len(tests)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
