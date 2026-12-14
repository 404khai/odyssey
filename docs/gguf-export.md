# GGUF v3 export

`odyssey.gguf.export_gguf(path, state_dict, config, tokenizer, *,
weight_tying=False)` writes an unquantized GGUF v3 file. Pass a `ModelConfig`,
an `OdysseyTokenizer`, and a mapping using the frozen logical names in
`spec/weight_layout.md`. Decoder blocks provide `spec_state_dict()`; embeddings,
final norm and the optional output head must also be supplied under their
logical names. For example:

```python
from odyssey.gguf import export_gguf

export_gguf("model.gguf", weights, config, tokenizer, weight_tying=False)
```

All required tensors and exact shapes are checked before writing. Only dense
PyTorch float32 and float16 tensors are supported; no implicit quantization or
BF16 conversion is performed. With tying enabled, the output tensor is omitted;
if supplied, it must equal the embedding tensor. Unexpected keys are rejected.
GGUF dimensions are in ggml order, and tensor data is little-endian, row-major
and aligned to 32 bytes. Each tensor is materialized on CPU while it is written,
so exporting GPU tensors and large tensors requires host memory.

The vocabulary and ordered merges use the reversible GPT-2 byte-to-Unicode
alphabet; special tokens retain their surface forms and carry control or
unknown token types. This avoids invalid UTF-8 and whitespace separators inside merge
pieces. The `odyssey.tokenizer.*` keys record the byte encoding and normalization
flags. A compatible consumer must invert the byte alphabet, apply Odyssey's
normalization and its whole-input byte-level merge algorithm, and handle
specials according to Odyssey semantics. The `gpt2` model label alone does not
guarantee parity with generic GPT-2 implementations, which may pretokenize.

**Current Phalanx limitation:** its GGUF reader, config and weight loaders can
load these files, but its tokenizer operates directly on Unicode characters,
does not reverse the byte alphabet, and does not apply Odyssey normalization.
For example, it cannot encode `" a"` when the exported merge is `Ġ a`, or
encode `"é"` as the two UTF-8 byte symbols (it returns the wrong token ID in
the smoke fixture); it also cannot decode the merged UTF-8 byte piece correctly.
With an empty merge list it falls back to
SentencePiece-style tokenization. Do not use this exporter as evidence of
train/serve tokenizer parity until Phalanx implements and verifies the Odyssey
tokenizer contract. Run the optional reader and mismatch smoke test with
`PHALANX_REPO=/path/to/phalanx pytest -q tests/test_gguf_export.py`.
