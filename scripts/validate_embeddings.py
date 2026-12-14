#!/usr/bin/env python3
"""Compare Odyssey embeddings against Phalanx.

Protocol: manifest.json describes dimensions; weight.bin contains row-major
little-endian f32 [vocab_size, hidden_size], ids.bin contains little-endian i64
[batch, seq], and the runtime writes f32 y_out.bin [batch, seq, hidden_size].
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from model.config import EmbeddingConfig
from model.embeddings import OdysseyEmbedding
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
from scripts.validate_all import available_binaries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--vocab-size", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=16)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seq", type=int, default=8)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--phalanx-root", type=Path)
    parser.add_argument("--release", action="store_true")
    parser.add_argument("--keep-work-dir", type=Path)
    parser.add_argument("--vectors-only", action="store_true")
    parser.add_argument(
        "--report", type=Path, default=REPO_ROOT / "validation-reports/embeddings.json"
    )
    args = parser.parse_args(argv)
    if args.vectors_only and args.keep_work_dir is None:
        parser.error("--vectors-only requires --keep-work-dir")
    if min(args.batch, args.seq, args.vocab_size, args.hidden_size) < 1:
        parser.error("dimensions must be positive")
    if not np.isfinite(args.tolerance) or args.tolerance < 0:
        parser.error("tolerance must be finite and non-negative")
    rng = np.random.default_rng(args.seed)
    weight = rng.standard_normal((args.vocab_size, args.hidden_size)).astype(np.float32)
    ids = rng.integers(0, args.vocab_size, (args.batch, args.seq), dtype=np.int64)
    ids.flat[0] = 0
    ids.flat[-1] = args.vocab_size - 1
    model = OdysseyEmbedding(
        EmbeddingConfig(
            vocab_size=args.vocab_size, hidden_size=args.hidden_size, padding_idx=None
        )
    )
    with torch.no_grad():
        model.weight.copy_(torch.from_numpy(weight))
        expected = model(torch.from_numpy(ids)).numpy()
    manifest = {
        "vocab_size": args.vocab_size,
        "hidden_size": args.hidden_size,
        "batch": args.batch,
        "seq": args.seq,
        "seed": args.seed,
    }
    with tempfile.TemporaryDirectory(prefix="embeddings_val_") as temporary:
        work = args.keep_work_dir or Path(temporary)
        work.mkdir(parents=True, exist_ok=True)
        clear_outputs(work, "y_out.bin")
        write_manifest(work / "manifest.json", manifest)
        write_f32(work / "weight.bin", weight)
        (work / "ids.bin").write_bytes(ids.astype("<i8").tobytes())
        write_f32(work / "y_ody.bin", expected)
        root = resolve_phalanx_root(args.phalanx_root)
        status = "SKIPPED"
        message = "Vectors generated; no cross-runtime comparison was performed."
        comparison: dict[str, float | bool | str] = {}
        if not args.vectors_only:
            try:
                available = (
                    root.is_dir() and "validate_embeddings" in available_binaries(root)
                )
            except (
                OSError,
                subprocess.CalledProcessError,
                ValueError,
                KeyError,
            ) as exc:
                available = False
                message = f"Could not inspect Phalanx binaries: {exc}"
            if available:
                try:
                    run_phalanx_bin(
                        "validate_embeddings",
                        work,
                        phalanx_root=root,
                        release=args.release,
                    )
                    actual = read_f32(work / "y_out.bin", expected.shape)
                    comparison = compare_arrays(
                        expected, actual, tolerance=args.tolerance
                    )
                    status = str(comparison["status"])
                    message = "Embedding outputs compared."
                except (OSError, subprocess.CalledProcessError, ValueError) as exc:
                    status = "FAIL"
                    message = f"Invalid embedding output: {exc}"
            elif message.startswith("Vectors generated"):
                message = "Phalanx validate_embeddings binary is unavailable."
        report = {
            "component": "embeddings",
            "manifest": manifest,
            "status": status,
            "message": message,
            "comparison": comparison,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(
            f"{status}: {message}", file=sys.stdout if status == "PASS" else sys.stderr
        )
        return {"PASS": 0, "FAIL": 1, "SKIPPED": 2}[status]


if __name__ == "__main__":
    raise SystemExit(main())
