#!/usr/bin/env python3
"""Run all available Odyssey/Phalanx parity validators."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from odyssey.config import REPO_ROOT
from odyssey.validation import resolve_phalanx_root

COMPONENTS = (
    "rope",
    "rmsnorm",
    "swiglu",
    "attention",
    "block",
    "model",
    "tokenizer",
    "embeddings",
)


def available_binaries(root: Path) -> set[str]:
    result = subprocess.run(
        ["cargo", "metadata", "--no-deps", "--format-version", "1"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    metadata = json.loads(result.stdout)
    manifest = (root / "Cargo.toml").resolve()
    return {
        target["name"]
        for package in metadata["packages"]
        if Path(package["manifest_path"]).resolve() == manifest
        for target in package["targets"]
        if "bin" in target["kind"]
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phalanx-root", type=Path)
    parser.add_argument(
        "--report-dir", type=Path, default=REPO_ROOT / "validation-reports"
    )
    parser.add_argument("--release", action="store_true")
    args = parser.parse_args(argv)
    root = resolve_phalanx_root(args.phalanx_root)
    if not root.is_dir():
        print(f"Phalanx root not found: {root}", file=sys.stderr)
        return 2
    try:
        binaries = available_binaries(root)
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError) as exc:
        print(f"Could not inspect Phalanx binaries: {exc}", file=sys.stderr)
        return 2

    args.report_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, str] = {}
    for component in COMPONENTS:
        report = (args.report_dir / f"{component}_validation.json").resolve()
        report.unlink(missing_ok=True)
        binary = "validate_decoder" if component == "model" else f"validate_{component}"
        if binary not in binaries:
            results[component] = "SKIPPED-MISSING-BIN"
            continue
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / f"validate_{component}.py"),
            "--phalanx-root",
            str(root),
            "--report",
            str(report),
        ]
        if args.release:
            cmd.append("--release")
        result = subprocess.run(cmd, check=False)
        results[component] = "PASS" if result.returncode == 0 else "FAIL"

    print("\nValidation summary")
    for component, status in results.items():
        print(f"{component:10} {status}")
    if all(status == "SKIPPED-MISSING-BIN" for status in results.values()):
        print("No Phalanx validator binaries are available.", file=sys.stderr)
        return 2
    return 1 if "FAIL" in results.values() else 0


if __name__ == "__main__":
    raise SystemExit(main())
