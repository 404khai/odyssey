"""Validate the decoder harness contract without claiming runtime parity."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from scripts import validate_model


def test_missing_runtime_binary_is_explicit(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(
        sys, "argv", ["validate_model", "--phalanx-root", str(tmp_path)]
    )
    assert validate_model.main() == 2
    assert "cross-runtime validation unavailable" in capsys.readouterr().err


def test_harness_writes_contract_and_compares(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    binary = tmp_path / "src" / "bin" / "validate_model.rs"
    binary.parent.mkdir(parents=True)
    binary.touch()
    work = tmp_path / "work"
    work.mkdir()
    (work / "logits_out.bin").write_bytes(b"stale")
    report = tmp_path / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate_model",
            "--phalanx-root",
            str(tmp_path),
            "--keep-work-dir",
            str(work),
            "--report",
            str(report),
            "--tied",
        ],
    )

    def fake_runtime(binary, work_dir, *, phalanx_root, release):
        assert binary == "validate_model"
        assert not (work_dir / "logits_out.bin").exists()
        manifest = json.loads((work_dir / "manifest.json").read_text())
        assert manifest["weight_tying"]
        assert (work_dir / "token_ids.bin").stat().st_size == 2 * 8 * 4
        assert (work_dir / "layers.0.attention.wq.weight.bin").is_file()
        assert not (work_dir / "output.weight.bin").exists()
        (work_dir / "logits_out.bin").write_bytes(
            (work_dir / "logits_ody.bin").read_bytes()
        )

    monkeypatch.setattr(validate_model, "run_phalanx_bin", fake_runtime)
    assert validate_model.main() == 0
    assert json.loads(report.read_text())["status"] == "PASS"
