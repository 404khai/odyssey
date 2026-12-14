#!/usr/bin/env python3
"""Cross-implementation decoder block validation: Odyssey (PyTorch) vs Phalanx (Rust).

Workflow
--------
Architecture Spec → Odyssey Implementation → this script → Phalanx Runtime
→ Numerical Comparison → PASS / FAIL

Phalanx contract (``cargo run --bin validate_block -- <work_dir>``)
------------------------------------------------------------------
Inputs written to ``<work_dir>`` (row-major float32 little-endian):

- ``manifest.json`` — ``shape``, ``hidden_size``, ``intermediate_size``,
  ``num_heads``, ``num_kv_heads``, ``head_dim``, ``rms_norm_eps``,
  ``apply_rope``, ``rope_theta``, ``position_offset``, ``seed``
- ``x_in.bin`` ``(B, S, D)``
- ``attn_norm.bin`` ``(D,)`` · ``ffn_norm.bin`` ``(D,)``
- ``w_q.bin`` ``(H·d, D)`` · ``w_k.bin`` / ``w_v.bin`` ``(H_kv·d, D)`` ·
  ``w_o.bin`` ``(D, H·d)``
- ``w_gate.bin`` / ``w_up.bin`` ``(I, D)`` · ``w_down.bin`` ``(D, I)``

Phalanx must write ``y_out.bin`` ``(B, S, D)``; ``h_out.bin`` (post-attention
residual) is optional and compared when present.

Example
-------
    python scripts/validate_block.py
    python scripts/validate_block.py --num-heads 8 --num-kv-heads 1 --seq 16
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from model import ModelConfig, OdysseyDecoderBlock
from odyssey.config import REPO_ROOT

PHALANX_ROOT = REPO_ROOT.parent / "runtime"
DEFAULT_REPORT = REPO_ROOT / "experiments" / "ODY-0008" / "block_validation.json"


def _write_f32(path: Path, array: np.ndarray) -> None:
    path.write_bytes(np.ascontiguousarray(array, dtype=np.float32).tobytes())


def _read_f32(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    data = np.frombuffer(path.read_bytes(), dtype=np.float32)
    return data.reshape(shape).copy()


def build_block(args: argparse.Namespace) -> OdysseyDecoderBlock:
    hidden = args.num_heads * args.head_dim
    config = ModelConfig.from_dict(
        {
            "name": "odyssey-validate-block",
            "hidden_size": hidden,
            "intermediate_size": args.intermediate_size,
            "num_layers": 1,
            "num_heads": args.num_heads,
            "num_kv_heads": args.num_kv_heads,
            "context_length": max(args.position_offset + args.seq, 64),
            "rope": {"theta": args.rope_theta},
            "norm": {"epsilon": args.rms_norm_eps},
        }
    )
    return OdysseyDecoderBlock(config, use_rope=not args.no_rope)


def randomize_weights(block: OdysseyDecoderBlock) -> dict[str, torch.Tensor]:
    """Fan-in-scaled Gaussian weights and γ ~ U(0.5, 1.5); returns contract files."""
    with torch.no_grad():
        for param in block.parameters():
            if param.ndim == 1:
                param.uniform_(0.5, 1.5)
            else:
                param.normal_(0.0, 1.0 / math.sqrt(param.shape[1]))
    attn = block.attention.projections
    ffn = block.feed_forward
    return {
        "attn_norm": block.attention_norm.weight,
        "w_q": attn.q_proj.weight,
        "w_k": attn.k_proj.weight,
        "w_v": attn.v_proj.weight,
        "w_o": attn.o_proj.weight,
        "ffn_norm": block.ffn_norm.weight,
        "w_gate": ffn.gate_proj.weight,
        "w_up": ffn.up_proj.weight,
        "w_down": ffn.down_proj.weight,
    }


def run_phalanx(work_dir: Path, *, phalanx_root: Path, release: bool) -> None:
    cmd = ["cargo", "run", "--quiet", "--bin", "validate_block"]
    if release:
        cmd.append("--release")
    cmd.extend(["--", str(work_dir)])
    subprocess.run(cmd, cwd=phalanx_root, check=True)


def compare(
    odyssey: np.ndarray,
    phalanx: np.ndarray,
    *,
    tolerance: float,
) -> dict[str, float | bool | str]:
    diff = np.abs(odyssey.astype(np.float64) - phalanx.astype(np.float64))
    max_err = float(diff.max()) if diff.size else 0.0
    mean_err = float(diff.mean()) if diff.size else 0.0
    rel = diff / (np.abs(odyssey.astype(np.float64)) + 1e-8)
    max_rel = float(rel.max()) if rel.size else 0.0
    passed = max_err <= tolerance
    return {
        "max_error": max_err,
        "mean_error": mean_err,
        "max_relative_error": max_rel,
        "tolerance": tolerance,
        "pass": passed,
        "status": "PASS" if passed else "FAIL",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seq", type=int, default=8)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--num-kv-heads", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=8)
    parser.add_argument("--intermediate-size", type=int, default=128)
    parser.add_argument("--rms-norm-eps", type=float, default=1e-6)
    parser.add_argument("--no-rope", action="store_true")
    parser.add_argument("--rope-theta", type=float, default=10000.0)
    parser.add_argument("--position-offset", type=int, default=0)
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-3,
        help="abs tolerance (default 1e-3: GEMM accum order, as Attention/SwiGLU)",
    )
    parser.add_argument("--phalanx-root", type=Path, default=PHALANX_ROOT)
    parser.add_argument("--release", action="store_true")
    parser.add_argument("--keep-work-dir", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    if not args.phalanx_root.is_dir():
        print(f"Phalanx root not found: {args.phalanx_root}", file=sys.stderr)
        return 2

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    block = build_block(args)
    weights = randomize_weights(block)
    hidden = block.hidden_size
    shape = (args.batch, args.seq, hidden)
    x = torch.randn(shape, dtype=torch.float32)
    with torch.no_grad():
        trace = block.trace(x, position_offset=args.position_offset)

    work = (
        Path(tempfile.mkdtemp(prefix="block_val_"))
        if args.keep_work_dir is None
        else args.keep_work_dir.resolve()
    )
    work.mkdir(parents=True, exist_ok=True)
    for stale in ("y_out.bin", "h_out.bin"):
        (work / stale).unlink(missing_ok=True)

    manifest = {
        "shape": list(shape),
        "hidden_size": hidden,
        "intermediate_size": args.intermediate_size,
        "num_heads": args.num_heads,
        "num_kv_heads": args.num_kv_heads,
        "head_dim": args.head_dim,
        "rms_norm_eps": args.rms_norm_eps,
        "apply_rope": not args.no_rope,
        "rope_theta": args.rope_theta,
        "position_offset": args.position_offset,
        "seed": args.seed,
    }
    (work / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    _write_f32(work / "x_in.bin", x.numpy())
    for name, tensor in weights.items():
        _write_f32(work / f"{name}.bin", tensor.detach().numpy())
    _write_f32(work / "y_ody.bin", trace.output.numpy())
    _write_f32(work / "h_ody.bin", trace.hidden.numpy())

    try:
        run_phalanx(work, phalanx_root=args.phalanx_root, release=args.release)
    except subprocess.CalledProcessError as err:
        print(
            f"Phalanx validate_block failed (exit {err.returncode}); does "
            f"{args.phalanx_root} provide the validate_block bin?",
            file=sys.stderr,
        )
        return 2

    y_ph = _read_f32(work / "y_out.bin", shape)
    cmp = compare(trace.output.numpy(), y_ph, tolerance=args.tolerance)
    passed = bool(cmp["pass"])
    hidden_cmp = None
    if (work / "h_out.bin").is_file():
        h_ph = _read_f32(work / "h_out.bin", shape)
        hidden_cmp = compare(trace.hidden.numpy(), h_ph, tolerance=args.tolerance)
        passed = passed and bool(hidden_cmp["pass"])

    report = {
        "component": "DecoderBlock",
        "odyssey_spec": "1.0.0",
        "manifest": manifest,
        "comparison": cmp,
        "hidden_comparison": hidden_cmp,
        "max_error": cmp["max_error"],
        "mean_error": cmp["mean_error"],
        "max_relative_error": cmp["max_relative_error"],
        "tolerance": args.tolerance,
        "status": "PASS" if passed else "FAIL",
        "message": (
            "Odyssey and Phalanx decoder blocks are mathematically identical."
            if passed
            else "Decoder block outputs diverge beyond tolerance."
        ),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("Decoder Block Validation")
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
