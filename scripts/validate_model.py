#!/usr/bin/env python3
"""Compare complete Odyssey logits with Phalanx's future validate_model binary.

Contract: manifest.json records model dimensions, seed and weight tying;
token_ids.bin contains little-endian uint32 IDs in (batch, sequence) order.
Spec-named weight files are little-endian float32, named ``<spec name>.bin``.
The runtime writes logits_out.bin with shape (batch, sequence, vocab_size).
This contract must be implemented by the runtime before comparison is possible.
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

from model import ModelConfig, OdysseyModel
from odyssey.validation import (
    clear_outputs,
    compare_arrays,
    read_f32,
    resolve_phalanx_root,
    run_phalanx_bin,
    write_f32,
    write_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seq", type=int, default=8)
    parser.add_argument("--vocab-size", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-kv-heads", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=8)
    parser.add_argument("--intermediate-size", type=int, default=64)
    parser.add_argument("--tied", action="store_true")
    parser.add_argument("--tolerance", type=float, default=1e-3)
    parser.add_argument("--phalanx-root", type=Path, default=None)
    parser.add_argument("--release", action="store_true")
    parser.add_argument("--keep-work-dir", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()
    root = resolve_phalanx_root(args.phalanx_root)
    binary = root / "src" / "bin" / "validate_model.rs"
    if not binary.is_file():
        print(
            f"Phalanx validate_model binary not found at {binary}; "
            "cross-runtime validation unavailable.",
            file=sys.stderr,
        )
        return 2
    torch.manual_seed(args.seed)
    config = ModelConfig.from_dict(
        {
            "vocab_size": args.vocab_size,
            "hidden_size": args.num_heads * args.head_dim,
            "intermediate_size": args.intermediate_size,
            "num_layers": args.num_layers,
            "num_heads": args.num_heads,
            "num_kv_heads": args.num_kv_heads,
            "context_length": args.seq,
        }
    )
    model = OdysseyModel(config, weight_tying=args.tied).eval()
    tokens = torch.randint(args.vocab_size, (args.batch, args.seq))
    with torch.no_grad():
        logits = model(tokens)
    assert isinstance(logits, torch.Tensor)
    manifest = {
        "batch": args.batch,
        "seq": args.seq,
        "vocab_size": args.vocab_size,
        "hidden_size": config.hidden_size,
        "intermediate_size": args.intermediate_size,
        "num_layers": args.num_layers,
        "num_heads": args.num_heads,
        "num_kv_heads": args.num_kv_heads,
        "head_dim": args.head_dim,
        "context_length": args.seq,
        "rms_norm_eps": config.norm.epsilon,
        "rope_theta": config.rope.theta,
        "weight_tying": args.tied,
        "seed": args.seed,
    }
    with tempfile.TemporaryDirectory(prefix="model_val_") as temporary:
        work = args.keep_work_dir.resolve() if args.keep_work_dir else Path(temporary)
        work.mkdir(parents=True, exist_ok=True)
        clear_outputs(work, "logits_out.bin")
        write_manifest(work / "manifest.json", manifest)
        (work / "token_ids.bin").write_bytes(
            np.asarray(tokens.numpy(), dtype="<u4").tobytes()
        )
        for name, tensor in model.spec_state_dict().items():
            write_f32(work / f"{name}.bin", tensor.numpy())
        write_f32(work / "logits_ody.bin", logits.numpy())
        try:
            run_phalanx_bin(
                "validate_model", work, phalanx_root=root, release=args.release
            )
            actual = read_f32(work / "logits_out.bin", tuple(logits.shape))
        except (subprocess.CalledProcessError, OSError, ValueError) as err:
            print(f"Phalanx model validation failed: {err}", file=sys.stderr)
            return 2
        comparison = compare_arrays(
            logits.numpy(), actual, tolerance=args.tolerance, relative=True
        )
        report = {"component": "OdysseyModel", "manifest": manifest, **comparison}
        if args.report is not None:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
        print(json.dumps(report, indent=2))
        return 0 if comparison["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
