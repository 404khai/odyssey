# Transformer Decoder Block (Phase 8)

`model.OdysseyDecoderBlock` is one Odyssey decoder layer, composing the
Phase 5–7 components in the frozen Spec v1.0.0 pre-norm order
([`spec/architecture.md`](../../spec/architecture.md),
[`spec/forward_pass.md`](../../spec/forward_pass.md)):

```text
x ─┬─ RMSNorm(γ_attn) ─ Attention (RoPE on Q/K, causal GQA) ─┐
   └──────────────────────────────────────────────────────── + ─ h
h ─┬─ RMSNorm(γ_ffn) ── SwiGLU FFN ──────────────────────────┐
   └──────────────────────────────────────────────────────── + ─ y
```

Shapes: `x, h, y ∈ (B, S, D)`. Residual adds go through `residual_add`
(strict shape/dtype checks). No final norm — that belongs to the full
decoder (Phase 9).

## API

```python
block = OdysseyDecoderBlock(config, layer_idx=i, rope=shared_rope)
y = block(x, position_offset=0)
trace = block.trace(x)  # attention_output, hidden (h), feed_forward_output, output (y)
```

- `rope`: pass one `OdysseyRoPE` shared by every layer; built from
  `config.rope` when omitted. `use_rope=False` is for isolated tests only.
- `position_offset` is forwarded to attention (RoPE positions).

## Spec tensor names

| Module parameter | Spec name (`layers.{i}.`…) | Shape |
| --- | --- | --- |
| `attention_norm.weight` | `attention_norm.weight` | `(D,)` |
| `attention.projections.q_proj.weight` | `attention.wq.weight` | `(H·d, D)` |
| `attention.projections.k_proj.weight` | `attention.wk.weight` | `(H_kv·d, D)` |
| `attention.projections.v_proj.weight` | `attention.wv.weight` | `(H_kv·d, D)` |
| `attention.projections.o_proj.weight` | `attention.wo.weight` | `(D, H·d)` |
| `ffn_norm.weight` | `ffn_norm.weight` | `(D,)` |
| `feed_forward.gate_proj.weight` | `feed_forward.w1.weight` | `(I, D)` |
| `feed_forward.up_proj.weight` | `feed_forward.w3.weight` | `(I, D)` |
| `feed_forward.down_proj.weight` | `feed_forward.w2.weight` | `(D, I)` |

`spec_state_dict()` / `load_spec_state_dict()` convert (strict on keys and shapes).

## Phalanx parity contract (`validate_block`)

`scripts/validate_block.py` writes to a work dir, then runs
`cargo run --bin validate_block -- <work_dir>` in the Phalanx root.
All `.bin` files are row-major little-endian float32.

| File | Shape | Notes |
| --- | --- | --- |
| `manifest.json` | — | `shape`, `hidden_size`, `intermediate_size`, `num_heads`, `num_kv_heads`, `head_dim`, `rms_norm_eps`, `apply_rope`, `rope_theta`, `position_offset`, `seed` |
| `x_in.bin` | `(B, S, D)` | block input |
| `attn_norm.bin`, `ffn_norm.bin` | `(D,)` | RMSNorm γ |
| `w_q.bin` / `w_k.bin` / `w_v.bin` / `w_o.bin` | as above | same layout as `validate_attention` |
| `w_gate.bin` / `w_up.bin` / `w_down.bin` | `(I, D)` / `(I, D)` / `(D, I)` | same layout as `validate_swiglu` |
| **out** `y_out.bin` | `(B, S, D)` | required |
| **out** `h_out.bin` | `(B, S, D)` | optional post-attention residual; compared when present |

Odyssey's own outputs are left as `y_ody.bin` / `h_ody.bin` for debugging.
Tolerance: max abs error ≤ 1e-3 (GEMM accumulation order, as Attention).
