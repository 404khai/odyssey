#!/usr/bin/env python3
"""Micro-benchmark OdysseyDecoderBlock forward latency / throughput."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from model import OdysseyDecoderBlock, load_model_config
from odyssey.config import REPO_ROOT

DEFAULT_REPORT = REPO_ROOT / "experiments" / "ODY-0008" / "metrics.json"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--seq", type=int, default=128)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = p.parse_args()

    torch.manual_seed(0)
    cfg = load_model_config()
    block = OdysseyDecoderBlock(cfg)
    block.eval()
    x = torch.randn(args.batch, args.seq, cfg.hidden_size)
    with torch.no_grad():
        for _ in range(args.warmup):
            block(x)
        t0 = time.perf_counter()
        for _ in range(args.iters):
            block(x)
        dt = time.perf_counter() - t0
    toks = args.batch * args.seq * args.iters
    info = block.inspect()
    report = {
        "component": "DecoderBlock",
        "model": cfg.name,
        "batch": args.batch,
        "seq": args.seq,
        "parameter_count": info["parameter_count"],
        "parameter_count_stack": info["parameter_count"] * cfg.num_layers,
        "num_layers": cfg.num_layers,
        "memory_bytes": info["memory_bytes"],
        "parameters": info["parameters"],
        "forward_latency_ms": (dt / args.iters) * 1000,
        "tokens_per_sec": toks / dt,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if args.report.is_file():
        prev = json.loads(args.report.read_text())
        prev.update(report)
        report = prev
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
