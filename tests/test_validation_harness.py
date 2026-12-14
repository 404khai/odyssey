import importlib
import json
import subprocess
import sys

import numpy as np
import pytest

from odyssey import validation
from scripts import validate_all


def test_float_io_manifest_and_stale_outputs(tmp_path):
    values = np.array([[1.0, -2.5], [3.25, 4.0]], dtype=np.float64)
    path = tmp_path / "tensor.bin"
    validation.write_f32(path, values)
    assert path.read_bytes() == values.astype("<f4").tobytes()
    np.testing.assert_array_equal(validation.read_f32(path, (2, 2)), values)
    manifest = {"shape": [2, 2], "seed": 3}
    validation.write_manifest(tmp_path / "manifest.json", manifest)
    assert json.loads((tmp_path / "manifest.json").read_text()) == manifest
    (tmp_path / "y_out.bin").touch()
    validation.clear_outputs(tmp_path, "y_out.bin", "h_out.bin")
    assert not (tmp_path / "y_out.bin").exists()
    assert path.exists()


def test_comparison_metrics_and_failures():
    a = np.array([1.0, 2.0])
    b = np.array([1.0, 2.5])
    result = validation.compare_arrays(a, b, tolerance=0.5, relative=True)
    assert result["max_error"] == 0.5
    assert result["mean_error"] == 0.25
    assert result["max_relative_error"] == pytest.approx(0.25)
    assert result["pass"] is True
    assert validation.compare_arrays(a, b, tolerance=0.49)["status"] == "FAIL"
    assert (
        validation.compare_arrays(np.array([np.nan]), a[:1], tolerance=1)["pass"]
        is False
    )
    assert (
        validation.compare_arrays(np.array([]), np.array([]), tolerance=0)["pass"]
        is True
    )
    with pytest.raises(ValueError, match="different shapes"):
        validation.compare_arrays(a, b[:1], tolerance=1)


def test_root_precedence(tmp_path, monkeypatch):
    default = tmp_path / "phalanx"
    legacy = tmp_path / "runtime"
    explicit = tmp_path / "explicit"
    monkeypatch.setattr(validation, "PHALANX_ROOT", default)
    monkeypatch.setattr(validation, "REPO_ROOT", tmp_path / "odyssey")
    monkeypatch.setenv("PHALANX_ROOT", str(tmp_path / "env"))
    assert validation.resolve_phalanx_root(explicit) == explicit
    assert validation.resolve_phalanx_root() == tmp_path / "env"
    monkeypatch.delenv("PHALANX_ROOT")
    legacy.mkdir()
    assert validation.resolve_phalanx_root() == legacy
    default.mkdir()
    assert validation.resolve_phalanx_root() == default


def test_cargo_invocation_uses_absolute_work_dir(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        validation.subprocess, "run", lambda *a, **kw: calls.append((a, kw))
    )
    validation.run_phalanx_bin(
        "validate_rope", tmp_path, phalanx_root=tmp_path, release=True
    )
    assert calls == [
        (
            (
                [
                    "cargo",
                    "run",
                    "--quiet",
                    "--bin",
                    "validate_rope",
                    "--release",
                    "--",
                    str(tmp_path),
                ],
            ),
            {"cwd": tmp_path, "check": True},
        )
    ]


def test_all_summary_failure_and_missing_bin(tmp_path, monkeypatch, capsys):
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "block_validation.json").touch()
    monkeypatch.setattr(
        validate_all,
        "available_binaries",
        lambda root: {"validate_rope", "validate_rmsnorm"},
    )
    calls = []

    def run(cmd, *, check):
        calls.append(cmd)
        return subprocess.CompletedProcess(
            cmd, 1 if "validate_rmsnorm.py" in cmd[1] else 0
        )

    monkeypatch.setattr(validate_all.subprocess, "run", run)
    result = validate_all.main(
        ["--phalanx-root", str(tmp_path), "--report-dir", str(reports), "--release"]
    )
    output = capsys.readouterr().out
    assert result == 1
    assert "rope       PASS" in output
    assert "rmsnorm    FAIL" in output
    assert "block      SKIPPED-MISSING-BIN" in output
    assert not (reports / "block_validation.json").exists()
    assert len(calls) == 2
    assert all("--release" in call and str(tmp_path) in call for call in calls)


def test_all_missing_binaries_is_an_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(validate_all, "available_binaries", lambda root: set())
    assert (
        validate_all.main(
            ["--phalanx-root", str(tmp_path), "--report-dir", str(tmp_path / "reports")]
        )
        == 2
    )
    output = capsys.readouterr()
    assert output.out.count("SKIPPED-MISSING-BIN") == len(validate_all.COMPONENTS)
    assert "No Phalanx validator binaries are available" in output.err


def test_all_dispatches_model_to_decoder_binary(tmp_path, monkeypatch):
    monkeypatch.setattr(
        validate_all, "available_binaries", lambda root: {"validate_decoder"}
    )
    calls = []

    def run(cmd, *, check):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(validate_all.subprocess, "run", run)
    assert (
        validate_all.main(
            ["--phalanx-root", str(tmp_path), "--report-dir", str(tmp_path / "reports")]
        )
        == 0
    )
    assert len(calls) == 1
    assert calls[0][1].endswith("validate_model.py")


def test_metadata_discovers_cargo_bins(tmp_path, monkeypatch):
    manifest = tmp_path / "Cargo.toml"
    metadata = {
        "packages": [
            {
                "manifest_path": str(manifest),
                "targets": [
                    {"name": "validate_rope", "kind": ["bin"]},
                    {"name": "phalanx", "kind": ["lib"]},
                ],
            }
        ]
    }
    monkeypatch.setattr(
        validate_all.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a, 0, json.dumps(metadata)),
    )
    assert validate_all.available_binaries(tmp_path) == {"validate_rope"}


@pytest.mark.parametrize("component", validate_all.COMPONENTS)
def test_validators_remove_stale_outputs_and_write_reports(
    component, tmp_path, monkeypatch
):
    module = importlib.import_module(f"scripts.validate_{component}")
    work = tmp_path / "work"
    work.mkdir()
    outputs = ("q_out.bin", "k_out.bin") if component == "rope" else ("y_out.bin",)
    if component == "tokenizer":
        outputs = ("tokenizer_out.json",)
    if component == "block":
        outputs += ("h_out.bin",)
    if component == "model":
        outputs = ("logits.bin",)
    for output in outputs:
        (work / output).write_bytes(b"stale")

    def run(binary, work_dir, *, phalanx_root, release):
        assert binary == (
            "validate_decoder" if component == "model" else f"validate_{component}"
        )
        assert phalanx_root == tmp_path
        assert not release
        assert all(not (work_dir / output).exists() for output in outputs)
        for output in outputs:
            source = output.replace("_out.bin", "_ody.bin").replace(
                "_out.json", "_ody.json"
            )
            if component == "model":
                source = "logits_ody.bin"
            (work_dir / output).write_bytes((work_dir / source).read_bytes())

    monkeypatch.setattr(module, "run_phalanx_bin", run)
    if component in {"tokenizer", "embeddings"}:
        monkeypatch.setattr(
            module, "available_binaries", lambda root: {f"validate_{component}"}
        )
    if component == "model":
        binary = tmp_path / "src" / "bin" / "validate_decoder.rs"
        binary.parent.mkdir(parents=True)
        binary.touch()
    report = tmp_path / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            f"validate_{component}.py",
            "--phalanx-root",
            str(tmp_path),
            "--keep-work-dir",
            str(work),
            "--report",
            str(report),
        ],
    )
    assert module.main() == 0
    assert json.loads(report.read_text())["status"] == "PASS"
