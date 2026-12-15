"""Check external and backwards-compatible SentencePiece imports."""

import os
import subprocess
import sys
from pathlib import Path


def test_external_sentencepiece_with_tokenizer_on_path() -> None:
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(root / "tokenizer"), str(root)))
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sentencepiece; "
                "assert hasattr(sentencepiece, 'SentencePieceProcessor'); "
                "from tokenizer.sentencepiece.config import TokenizerConfig as Old; "
                "from tokenizer.sentencepiece_reference.config import "
                "TokenizerConfig as New; "
                "assert Old is New"
            ),
        ],
        cwd=root,
        env=env,
        check=True,
    )
