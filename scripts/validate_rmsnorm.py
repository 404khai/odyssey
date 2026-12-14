#!/usr/bin/env python3
"""Cross-implementation RMSNorm validation: Odyssey (PyTorch) vs Phalanx (Rust).

Workflow
--------
Architecture Spec → Odyssey Implementation → this script → Phalanx Runtime
→ Numerical Comparison → PASS / FAIL

Procedure
1. Generate identical random ``x`` and ``γ`` (float32, fixed seed).
2. Apply Odyssey ``OdysseyRMSNorm``.
3. Serialize inputs + manifest for the Phalanx ``validate_rmsnorm`` binary.
4. Run Phalanx RMSNorm on the same tensors.
5. Compare max / mean absolute error against a tolerance (default 1e-6).

Example
-------
    python scripts/validate_rmsnorm.py
    python scripts/validate_rmsnorm.py --tolerance 1e-6 --seed 0
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import cast

import numpy as np
import torch

from model import NormConfig, OdysseyRMSNorm
from odyssey.config import REPO_ROOT
from odyssey.validation import (
    clear_outputs,
    compare_arrays,
    read_f32,
    resolve_phalanx_root,
    run_phalanx_bin,
    write_f32,
    write_manifest,
)

DEFAULT_REPORT = REPO_ROOT / "experiments" / "ODY-0005" / "rmsnorm_validation.json"


def run_odyssey(
    x: torch.Tensor, gamma: torch.Tensor, config: NormConfig
) -> torch.Tensor:
    norm = OdysseyRMSNorm(config)
    with torch.no_grad():
        norm.weight.copy_(gamma)
    return cast(torch.Tensor, norm(x))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seq", type=int, default=16)
    parser.add_argument("--hidden-size", type=int, default=768)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--phalanx-root", type=Path, default=None)
    parser.add_argument("--release", action="store_true")
    parser.add_argument("--keep-work-dir", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    args.phalanx_root = resolve_phalanx_root(args.phalanx_root)
    if not args.phalanx_root.is_dir():
        print(f"Phalanx root not found: {args.phalanx_root}", file=sys.stderr)
        return 2

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    shape = (args.batch, args.seq, args.hidden_size)
    x = torch.randn(shape, dtype=torch.float32)
    gamma = torch.randn(args.hidden_size, dtype=torch.float32) * 0.1 + 1.0

    config = NormConfig(
        type="rmsnorm",
        hidden_size=args.hidden_size,
        epsilon=args.eps,
        device="cpu",
        dtype="float32",
    )

    y_ody = run_odyssey(x, gamma, config)

    work = (
        Path(tempfile.mkdtemp(prefix="rmsnorm_val_"))
        if args.keep_work_dir is None
        else args.keep_work_dir
    )
    work.mkdir(parents=True, exist_ok=True)
    clear_outputs(work, "y_out.bin")

    manifest = {
        "shape": list(shape),
        "hidden_size": args.hidden_size,
        "eps": args.eps,
        "seed": args.seed,
    }
    write_manifest(work / "manifest.json", manifest)
    write_f32(work / "x_in.bin", x.numpy())
    write_f32(work / "gamma.bin", gamma.numpy())
    write_f32(work / "y_ody.bin", y_ody.detach().numpy())

    run_phalanx_bin(
        "validate_rmsnorm", work, phalanx_root=args.phalanx_root, release=args.release
    )

    y_ph = read_f32(work / "y_out.bin", shape)
    cmp = compare_arrays(y_ody.detach().numpy(), y_ph, tolerance=args.tolerance)
    passed = bool(cmp["pass"])

    report = {
        "component": "RMSNorm",
        "odyssey_spec": "1.0.0",
        "manifest": manifest,
        "comparison": cmp,
        "max_error": cmp["max_error"],
        "mean_error": cmp["mean_error"],
        "tolerance": args.tolerance,
        "status": "PASS" if passed else "FAIL",
        "work_dir": str(work),
        "message": (
            "Odyssey and Phalanx are mathematically identical."
            if passed
            else "RMSNorm outputs diverge beyond tolerance."
        ),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("RMSNorm Validation")
    print()
    print("Max Error")
    print(f"{float(cmp['max_error']):.8f}")
    print()
    print("Mean Error")
    print(f"{float(cmp['mean_error']):.8f}")
    print()
    print(report["status"])
    print()
    print(report["message"])
    print()
    print(f"report: {args.report}")

    if args.keep_work_dir is None:
        shutil.rmtree(work, ignore_errors=True)

    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
