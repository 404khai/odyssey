# ODY-0008 — Transformer Decoder Block

| Field | Value |
| --- | --- |
| Phase | 8 |
| Date | 2026-12-13 |
| Purpose | Assemble the pre-norm decoder block + define Phalanx parity contract |
| Result | **Successful** (Phalanx parity pending runtime `validate_block`) |

## Block

```text
h = x + Attn(RMSNorm(x; γ_attn))   # RoPE on Q/K inside Attn
y = h + FFN(RMSNorm(h; γ_ffn))
```

| Metric | Value |
| --- | --- |
| Params / block (Tiny) | 6,292,992 (attn 1,572,864 · FFN 4,718,592 · norms 1,536) |
| Params / 12-layer stack | 75,515,904 |
| fp32 memory / block | 25,171,968 B |
| Forward latency (B=1, S=128, CPU) | ≈ 16 ms |

## Cross-Implementation Validation

```bash
python scripts/validate_block.py --phalanx-root ../phalanx
```

The file contract for Phalanx's `validate_block` bin is documented in the
script docstring and [`docs/architecture/decoder_block.md`](../../docs/architecture/decoder_block.md).
Status: **pending** until the runtime ships the bin; tolerance 1e-3 (as Attention).

## Artifacts

- Metrics: `metrics.json`
- Config snapshot: `config.yaml`
- Validation report (once run): `block_validation.json`
