# NemoChonk-Nano-95B-A7B-Preview: model architecture

Notes on `mistralai/NemoChonk-Nano-95B-A7B-Preview` as implemented by this engine. Every number
below was read from the checkpoint (`params.json`, safetensors headers) and cross-checked against
the reference implementations:

- vLLM fork `github.com/mistral/Mistral5-NemoChonk-Preview` @ `16916ca8`,
  `vllm/models/nemotron_shortcut/nvidia/` (`model.py`, `gdp.py`, `gdp_recur.py`, `mlp.py`, `moe/`, `sdsa/`, `mtp.py`)
- llama.cpp PR #35028 @ `7cc0050a`: `src/models/nemochonk.cpp`, `conversion/nemochonk.py`,
  `models/templates/mistralai-NemoChonk.jinja`

Checkpoint files: `params.json` (Mistral format, no HF `config.json`), `consolidated-0000{1..4}-of-00004.safetensors`
(63.3 GB), `consolidated.safetensors.index.json`, `tekken.json`.

## Global

| | |
|---|---|
| hidden size | 3072 |
| sublayers / blocks | 72 sublayers grouped into 40 blocks |
| vocabulary | 262,144 (Tekken BPE, `tekken.json`) |
| embeddings | untied |
| max context | 1,048,576 |
| norm | RMSNorm, eps 1e-5 |
| logits | FP32 |
| parameters | 95.2B text trunk (+ ~1.67B vision, ~3.4B MTP); ~6.7B active per token |

## Layer pattern

`hybrid_layer_pattern` (72 characters; M = GDP mixer, * = attention, E = MoE, - = dense FFN):

```
M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-
```

Split with the regex `[M*][-E]?` into 40 blocks: `M- M- M *E ME ME M *E ME ME ME M *E ... *E ME M- M-`

- 32 GDP mixers, 8 attention mixers (sublayers 5, 12, 21, 30, 39, 48, 57, 64)
- 28 blocks carry a shortcut MoE (20 after GDP mixers, all 8 attention blocks)
- 4 blocks carry a dense FFN (sublayers 1, 3, 69, 71); 8 GDP blocks have no FFN
- Checkpoint naming: a block's MoE tensors live under the **mixer's** `layers.{i}` index; dense FFN
  tensors under their own `-` index.

## Wide residual (3 streams, FP32)

This is not a plain residual.

- State `S[3][3072]`, initialized `S_k = embed(token)` for all k.
- Read port (per branch): `x = RMSNorm(Σ_k σ(read_logit_k)·S_k, norm_w)`.
- Write port: `S_k = γ_k·S_k + 2σ(write_logit_k)·update`, with `γ_k = 1 − 0.1·σ(−retention_logit_k)`
  (max_forget 0.1). llama.cpp's `hc_*_mix` 3×3 matrix is this diagonal.
- Output: `logits = output · RMSNorm(Σ_k σ(wide_residual_readout_k)·S_k, norm)` in FP32.

All sigmoids are constants and are precomputed at load time.

## Block forward

```
if block has MoE:  r = Read(shortcut_moe_reader, shortcut_moe_pre_norm)   # BEFORE the mixer
x = Read(attention_connection, attention_norm)
y = GDP(x) | SparseMQA(x)
Write(attention_connection, y)
if block has FFN:
  h = Read(ffn_connection, ffn_norm)            # AFTER the mixer write
  out = MoE(h, r) | DenseFFN(h)
  Write(ffn_connection, out)
```

**Shortcut MoE:** router logits and routed-expert inputs depend only on `r`, computed *before* the
mixer. A layer's expert selection is therefore known one mixer early; this engine uses that window
to start host-side work (CPU compute of uncached experts) while the GPU runs the mixer.

## MoE (28 trunk layers + 1 in MTP)

512 routed experts, top-10, 1 shared expert, latent MoE.

- Router: `s = sigmoid(gate · r)` (gate [512, 3072] BF16). Top-10 by `s + router_biases` (FP32
  bias, score space). Weights `= s_sel / Σ s_sel × 3.16` (bias not included in the weights).
- Routed path: `z = routed_expert_down_proj · r` (3072→768). Each expert `w2 · act(w1 · z)` with
  768→4096→768. Then `Σ w_e·expert_e(z)`, RMSNorm(768, `routed_expert_norm`), `routed_expert_up_proj` (768→3072).
- Shared expert: `w2 · act(w1 · h)`, 3072→4096→3072, BF16. It uses `h`, not `r`.
- Output = shared + latent up-projection.
- Activation everywhere (experts, shared, dense FFN): `relu(16·tanh(x/16))²`. Non-gated, no w3.

### Routed expert storage (MXFP4, pre-packed)

Per expert:
- `w1.weight` U8 [4096, 384] (768 inputs, 2 FP4 E2M1 per byte) + `w1.weight_scale` U8 [4096, 24] (E8M0 per 32)
- `w2.weight` U8 [768, 2048] + `w2.weight_scale` U8 [768, 128]

3,342,336 bytes per expert; 14,336 trunk experts = 47.9 GB. A token touches 28 × 10 experts ≈ 936 MB.

Element 2i is the low nibble and 2i+1 the high nibble of byte i. Codes use the E2M1 table
{0, .5, 1, 1.5, 2, 3, 4, 6} with bit 3 as the sign; value = code × 2^(scale−127).

## GDP mixer (32 layers): Gated DeltaProduct, 3 Householder steps

- 24 qk heads (d_k 128), 24 v heads (d_v 64).
- Projections (BF16, no qscale): `wq` 3072→3072, `wk` 3072→9216 (24×3×128), `wv` 3072→4608 (24×3×64),
  `w_beta` 3072→72, `w_decay` 3072→24, `wo_gate` 3072→1536, `wo` 1536→3072.
- Causal depthwise conv1d (kernel 4) over the q/k/v channels (16,896), then SiLU.
- q and k L2-normalized (eps 1e-6); q then scaled by 128^-0.5.
- `β = σ(w_beta·x)`; `g = −exp(A_log) · softplus(w_decay·x + dt_bias)` (log decay, softplus
  threshold 20, no lower bound).
- Per head the state `S` is [128×64] FP32. Per token: apply `exp(g)` once, then 3 delta-rule
  updates with (k_j, v_j, β_j), then read `o = Sᵀq`.
- Output: `o ⊙ silu(wo_gate·x)`, per-head RMSNorm(64) × `o_norm` (eps 1e-5, `norm_before_gate=False`), then `wo`.
- Checkpoint channel order for k/v/β/conv is (head, householder, d). llama.cpp permutes to
  (householder, head, d); this engine keeps the checkpoint order (`src/model/gdp_layout.hpp`).
- State per layer: 768 KiB + 99 KiB conv tail; 32 layers ≈ 28 MB per sequence, independent of context length.

## Sparse MQA attention (8 layers, DSA-style)

- 16 q heads, **1 KV head**, head_dim 256, **no positional encoding (NoPE)**, scale 1/√256.
  `wq` 3072→4096, `wk`/`wv` 3072→256, `wo` 4096→3072.
- Lightning indexer, 4 heads × 128:
  - `k_idx = LayerNorm(wk_idx·x)` with bias (eps 1e-6)
  - `q_idx = wq_b · LayerNorm(x)` with bias
  - `w = weights_proj·x / √512`
  - `score_t = Σ_h w_h·ReLU(q_h·k_t)`, causal
- Context ≤ 2048: dense attention. Otherwise attend to the top-2048 keys by indexer score.
- KV per token per layer: K 256 + V 256 + indexer key 128. `fp8_kv_cache` and `fp8_indexer` are
  true in params.json: ~5.1 KB/token for all 8 layers in FP8.
- The indexer scans all keys (128 B/token/layer); at 1M context that scan dominates attention cost.

## MTP head (depth 3)

One `*E` shortcut block outside the wide residual: `mtp_linear` (6144→3072) over
concat(RMSNorm(embedding), RMSNorm(hidden)), its own 512 MXFP4 experts (1.7 GB) and attention with
its own KV cache. 1.88 GB in total.

## Dense projection dtypes

Attention, shared-expert and dense-FFN weights are BF16 with F32 `qscale_weight` (1×32 blocks,
power-of-2 UE8M0). The reference uses these scales to quantize online to FP8 E4M3 with dynamic FP8
activations. The BF16 values are not exactly on that FP8 grid (~6% are), so any 8-bit repack is
lossy. GDP weights, routers, latent projections, embeddings and the LM head are plain BF16.

## Size per group

| Group | BF16 as stored | W8 (int8 + FP16 scale per 32) |
|---|---|---|
| GDP mixers (32) | 3.95 GB | ~2.1 GB |
| Attention + indexers (8) | 0.46 GB | ~0.25 GB |
| Shared experts (28) | 1.41 GB | ~0.75 GB |
| Router + latent up/down (28) | 0.35 GB | kept BF16 |
| Dense FFN (4) | 0.60 GB | ~0.32 GB |
| LM head | 1.61 GB | ~0.86 GB |
| **Read per token (dense)** | **~8.4 GB** | **~4.6 GB** |
| Token embeddings (lookup only, host) | 1.61 GB | – |
| Routed experts (MXFP4) | 47.9 GB total, ~0.94 GB per token | – |
| Vision tower (FP16) | 3.34 GB | 1.88 GB (`--vision-w8`) |
| MTP dense / experts | 0.17 / 1.71 GB | – |
