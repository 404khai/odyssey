from __future__ import annotations

import json

import numpy as np
import pytest

from scripts import validate_embeddings, validate_tokenizer


@pytest.mark.parametrize("module", [validate_tokenizer, validate_embeddings])
def test_vectors_only_and_missing_binary_are_not_pass(module, tmp_path, monkeypatch):
    work = tmp_path / "work"
    report = tmp_path / "report.json"
    common = ["--keep-work-dir", str(work), "--report", str(report)]
    assert module.main([*common, "--vectors-only"]) == 2
    assert json.loads(report.read_text())["status"] == "SKIPPED"
    monkeypatch.setattr(module, "available_binaries", lambda root: set())
    assert module.main([*common, "--phalanx-root", str(tmp_path)]) == 2
    assert json.loads(report.read_text())["status"] == "SKIPPED"


@pytest.mark.parametrize("module", [validate_tokenizer, validate_embeddings])
def test_mismatch_and_malformed_output_fail(module, tmp_path, monkeypatch):
    binary = f"validate_{module.__name__.split('_')[-1]}"
    monkeypatch.setattr(module, "available_binaries", lambda root: {binary})
    work = tmp_path / "work"
    report = tmp_path / "report.json"
    args = [
        "--keep-work-dir",
        str(work),
        "--report",
        str(report),
        "--phalanx-root",
        str(tmp_path),
    ]

    def run(_binary, work_dir, **kwargs):
        if module is validate_tokenizer:
            (work_dir / "tokenizer_out.json").write_text("[]")
        else:
            expected = np.fromfile(work_dir / "y_ody.bin", dtype="<f4")
            (expected + 1).astype("<f4").tofile(work_dir / "y_out.bin")

    monkeypatch.setattr(module, "run_phalanx_bin", run)
    assert module.main(args) == 1
    assert json.loads(report.read_text())["status"] == "FAIL"

    def malformed(_binary, work_dir, **kwargs):
        name = "tokenizer_out.json" if module is validate_tokenizer else "y_out.bin"
        (work_dir / name).write_bytes(b"invalid")

    monkeypatch.setattr(module, "run_phalanx_bin", malformed)
    assert module.main(args) == 1
    assert json.loads(report.read_text())["status"] == "FAIL"


def test_embedding_vectors_are_little_endian_and_match_lookup(tmp_path):
    work = tmp_path / "work"
    assert (
        validate_embeddings.main(
            [
                "--vectors-only",
                "--keep-work-dir",
                str(work),
                "--report",
                str(tmp_path / "r.json"),
            ]
        )
        == 2
    )
    manifest = json.loads((work / "manifest.json").read_text())
    weights = np.fromfile(work / "weight.bin", "<f4").reshape(
        manifest["vocab_size"], manifest["hidden_size"]
    )
    ids = np.fromfile(work / "ids.bin", "<i8")
    expected = np.fromfile(work / "y_ody.bin", "<f4").reshape(
        -1, manifest["hidden_size"]
    )
    np.testing.assert_array_equal(expected, weights[ids])
