"""Shared utilities for Odyssey/Phalanx numerical validation."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from odyssey.config import REPO_ROOT

PHALANX_ROOT = REPO_ROOT.parent / "phalanx"


def resolve_phalanx_root(root: Path | None = None) -> Path:
    if root is not None:
        return root.expanduser().resolve()
    if os.environ.get("PHALANX_ROOT"):
        return Path(os.environ["PHALANX_ROOT"]).expanduser().resolve()
    if PHALANX_ROOT.is_dir():
        return PHALANX_ROOT
    legacy = REPO_ROOT.parent / "runtime"
    return legacy if legacy.is_dir() else PHALANX_ROOT


def write_f32(path: Path, array: NDArray[Any]) -> None:
    path.write_bytes(np.ascontiguousarray(array, dtype="<f4").tobytes())


def read_f32(path: Path, shape: tuple[int, ...]) -> NDArray[np.float32]:
    return np.frombuffer(path.read_bytes(), dtype="<f4").reshape(shape).copy()


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def clear_outputs(work_dir: Path, *names: str) -> None:
    for name in names:
        (work_dir / name).unlink(missing_ok=True)


def run_phalanx_bin(
    binary: str, work_dir: Path, *, phalanx_root: Path, release: bool
) -> None:
    cmd = ["cargo", "run", "--quiet", "--bin", binary]
    if release:
        cmd.append("--release")
    cmd.extend(["--", str(work_dir.resolve())])
    subprocess.run(cmd, cwd=phalanx_root, check=True)


def compare_arrays(
    odyssey: NDArray[Any],
    phalanx: NDArray[Any],
    *,
    tolerance: float,
    relative: bool = False,
) -> dict[str, float | bool | str]:
    if odyssey.shape != phalanx.shape:
        raise ValueError("Cannot compare arrays with different shapes")
    reference = odyssey.astype(np.float64)
    diff = np.abs(reference - phalanx.astype(np.float64))
    max_err = float(diff.max()) if diff.size else 0.0
    mean_err = float(diff.mean()) if diff.size else 0.0
    passed = bool(np.isfinite(diff).all()) and max_err <= tolerance
    result: dict[str, float | bool | str] = {
        "max_error": max_err,
        "mean_error": mean_err,
        "tolerance": tolerance,
        "pass": passed,
        "status": "PASS" if passed else "FAIL",
    }
    if relative:
        rel = diff / (np.abs(reference) + 1e-8)
        result["max_relative_error"] = float(rel.max()) if rel.size else 0.0
    return result
