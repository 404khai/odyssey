#!/usr/bin/env python3
"""Generate Odyssey tokenizer vectors and compare a Phalanx implementation.

Protocol: model/ is an odyssey-bpe bundle; cases.json is an array of objects
with text, normalize, allow_special_tokens, add_bos and add_eos. The runtime
must write tokenizer_out.json, an array of {ids, decoded}, in the same order.
Decoded strings include specials and use strict UTF-8.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from odyssey.config import REPO_ROOT
from odyssey.validation import clear_outputs, resolve_phalanx_root, run_phalanx_bin
from odyssey_tokenizer import OdysseyTokenizer
from scripts.validate_all import available_binaries

DEFAULT_MODEL = REPO_ROOT / "assets" / "tokenizer" / "bpe" / "odyssey.model"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--phalanx-root", type=Path)
    parser.add_argument("--release", action="store_true")
    parser.add_argument("--keep-work-dir", type=Path)
    parser.add_argument("--vectors-only", action="store_true")
    parser.add_argument(
        "--report", type=Path, default=REPO_ROOT / "validation-reports/tokenizer.json"
    )
    args = parser.parse_args(argv)
    if args.vectors_only and args.keep_work_dir is None:
        parser.error("--vectors-only requires --keep-work-dir")

    tokenizer = OdysseyTokenizer.load(args.model)
    texts = [
        "",
        "Hello, world!",
        "  café\tcafe\u0301  ",
        "日本語 🌍 👩‍💻",
        "one\n\n\n two",
        "<system>Hi<think>plan</think><eos>",
        "<user><assistant><tool>",
    ]
    cases = [
        {
            "text": text,
            "normalize": normalize,
            "allow_special_tokens": special,
            "add_bos": bos,
            "add_eos": eos,
        }
        for text, normalize, special, bos, eos in [
            *((text, True, True, False, False) for text in texts),
            ("  A\t B  ", False, True, True, True),
            ("<user>literal", True, False, False, False),
        ]
    ]
    expected = []
    for case in cases:
        ids = tokenizer.encode(**case)  # type: ignore[arg-type]
        expected.append(
            {"ids": ids, "decoded": tokenizer.decode(ids, strict_utf8=True)}
        )

    with tempfile.TemporaryDirectory(prefix="tokenizer_val_") as temporary:
        work = args.keep_work_dir or Path(temporary)
        work.mkdir(parents=True, exist_ok=True)
        clear_outputs(work, "tokenizer_out.json")
        tokenizer.save(work / "model")
        (work / "cases.json").write_text(
            json.dumps(cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (work / "tokenizer_ody.json").write_text(
            json.dumps(expected, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        root = resolve_phalanx_root(args.phalanx_root)
        status = "SKIPPED"
        message = "Vectors generated; no cross-runtime comparison was performed."
        if not args.vectors_only:
            try:
                available = (
                    root.is_dir() and "validate_tokenizer" in available_binaries(root)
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
                        "validate_tokenizer",
                        work,
                        phalanx_root=root,
                        release=args.release,
                    )
                    actual = json.loads((work / "tokenizer_out.json").read_text())
                    passed = json.dumps(actual, sort_keys=True) == json.dumps(
                        expected, sort_keys=True
                    )
                    message = (
                        "Tokenizer outputs match."
                        if passed
                        else "Tokenizer outputs differ."
                    )
                except (OSError, subprocess.CalledProcessError, ValueError) as exc:
                    passed = False
                    message = f"Invalid tokenizer output: {exc}"
                status = "PASS" if passed else "FAIL"
            elif message.startswith("Vectors generated"):
                message = "Phalanx validate_tokenizer binary is unavailable."
        report = {
            "component": "tokenizer",
            "status": status,
            "message": message,
            "cases": len(cases),
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(
            f"{status}: {message}", file=sys.stdout if status == "PASS" else sys.stderr
        )
        return {"PASS": 0, "FAIL": 1, "SKIPPED": 2}[status]


if __name__ == "__main__":
    raise SystemExit(main())
