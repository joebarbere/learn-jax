# Qwen4-35B-A3B, from llama.cpp's implementation

Module 55's reference: what the model computes, read from llama.cpp's `src/models/qwen4exp.cpp` (build b12973,
commit 59b716523) and its converter (`conversion/qwen4exp.py`), with values checked against Unsloth's UD-Q4_K_XL
GGUF. No Qwen4 technical report had been published when this was written (December 2026), and press coverage
disagreed on several numbers; where they differ from the code, the code wins. `q4:N` means line N of
`qwen4exp.cpp`. Callback names (`cb(t, "name", il)`) are what a debugger (Module 54's `dump-logits`) can capture.

Notation: d = 2048 (n_embd), H = 4 residual streams, D = H·d = 8192, T tokens. ggml shapes are `{in, out}`.

## Layer schedule
41 blocks: 40 trunk layers + 1 multi-token-prediction (MTP) layer.

| layers | mixer | count |
|---|---|---|
| 3, 7, 11, …, 39 | full attention with a sparse indexer ("Qwen Sparse Attention") | 10 |
| all other trunk layers | Gated DeltaNet (linear attention) | 30 |
| 40 | MTP block (full attention + MoE), used only for speculative drafts | 1 |

Every trunk layer is followed by a mixture of experts. The engram ("PLE", per-layer embedding) is read once, at
layer 1. `compress_ratios` = 4 on the attention layers and 0 elsewhere: it sets the indexer's key-pooling block
size, not a KV compression.

## Hyper-connections (replace the residual stream)
The residual is four streams, X ∈ [d, H, T]. `hc_init`: every stream starts as a copy of the token embedding.

Before each mixer and each MoE (`build_hc_mix`, q4:361; tensors `hc_{attn,ffn}_norm` {d,H}, `_down` {D,256},
`_inject` {D,H} or merged `_down_inject` {D,260}, `_up` {256,D}):

    x̂_s    = RMSNorm(X_s) ⊙ γ[:,s]                  per-stream gains; x̂ ∈ R^D            cb hc_norm
    lo      = SiLU(W_down x̂ / H)                     ∈ R^256 (low rank)
    inject  = W_inject x̂ / H                         ∈ R^4                                cb hc_inject
    g       = W_up lo                                 ∈ R^D                                cb hc_gate
    m       = (1/H) Σ_s x̂_s ⊙ σ(g_s)                 ∈ R^d: what the block sees           cb hc_mixed

After the block (`build_hc_combine`, q4:430): X_s ← X_s + 2·σ(inject_s) · y. A zero logit gives a plain residual
add; the model learns, per token, how much of each block's output each stream receives. Gates are sigmoids (no
softmax, no Sinkhorn); there is no learned stream-to-stream mixing matrix. The mixer also replaces the pre-norm.

The head mixes the streams the same way (`output_hc_{norm,down,up}`, no inject); that is the final norm (there is
no `output_norm`). Then logits = `output` · m (untied, 2048 × 248,320). No embedding scale, no logit soft-cap.

## Engram / PLE (layer 1)
Hash (host side, q4:1311–1369). The window is the current token and the two before it; a predecessor that is EOS
or before the sequence start cuts the window (it and anything older read as `eos_id`). Image positions hash as
`ple.image_token_id`. With multipliers M = `ple.layer_multipliers` (≈45-bit integers, uint64 wraparound):

    mixed_2 = (t·M0) XOR (t₋₁·M1)                 mixed_3 = mixed_2 XOR (t₋₂·M2)
    row[h]  = mixed_n mod vocab[h] + offset[h]     heads 0–7: bigrams, 8–15: trigrams

16 heads, each its own prime-sized slice (≈10,000,019 … 10,000,339 rows) of one table `per_layer_token_embd`
{128, 160,003,584} ≈ 20.5 B values. Per token: 16 rows × 128 = 2,048 values read, loaded lazily from disk.

Module (`build_ple`, q4:1442; `ple_key` {2048,D}, `ple_value` {2048,2048}, `ple_norm_{key,query,conv}`,
`ple_conv1d` {4,1,D}), with e the 16 concatenated rows (cb `ple_embd`):

    K_s = RMSNorm((W_key e)_s) ⊙ γk     Q_s = RMSNorm(X_s) ⊙ γq     a_s = ⟨K_s, Q_s⟩ / √2048
    gate_s = σ(sign(a_s) · √max(|a_s|, 1e-6))                                               cb ple_gate
    G_s = gate_s · (W_value e)                                                               cb ple_gated_value
    C   = SiLU(depthwise causal conv, kernel 4, dilation 3, of RMSNorm(G))  taps t, t−3, t−6, t−9   cb ple_conv_out
    X_s ← X_s + G_s + C_s

## Full attention (10 layers)
`attn_q` {2048, 8192} holds queries and an output gate interleaved per head; `attn_k`, `attn_v` {2048, 512}
(2 KV heads, GQA 8:1); head size 256.

    [q_h | gate_h] = W_q x  (16 heads)       q, k RMS-normed per head
    RoPE on dims 0–63 of each 256-dim head (NeoX pairs), base 1e7; "mrope" sections [11,11,10] for images
    o = softmax(q kᵀ/√256 + M_sel) v;   y = W_o (o ⊙ σ(gate))                                  cb kqv_out, attn_output

Indexer (`build_qsa_sel`, q4:821; `indexer.{q_proj {2048,512}, k_proj {2048,128}, q_norm, k_norm}`): keys are
pooled in blocks of r = 4 consecutive tokens (RMSNorm of the mean, roped at the block's first position). Score:

    S_t(b) = (1/√128) Σ_{h=1..4} ReLU(q_{t,h} · k̄_b)                                            cb indexer_score

Keep the top min(n_blocks, 2048/4 = 512) blocks, plus the token's own incomplete block (cb `indexer_top_k`,
`indexer_sel`). So each token attends to at most 2,048 + 3 tokens, at full resolution: below ~2k tokens of context
the attention is dense.

## Gated DeltaNet (30 layers)
16 key heads, 32 value heads, head size 128. `attn_qkv_gate` {2048, 12288} = [qkv 8192 | z 4096],
`ssm_conv1d` {4, 8192}, `ssm_dt.bias`, `ssm_a` (= −exp(A_log)), `ssm_beta_alpha` {2048, 64} = [β | α],
`ssm_norm` {128}, `ssm_out` {4096, 2048}.

    c = SiLU(causal conv4(qkv));  q, k L2-normalized per head;  β = σ(b);  g = softplus(a + dt_bias) · A
    per value head:  S ← e^g S;  δ = β (v − Sᵀk);  S ← S + k δᵀ;  o = Sᵀq / √128     (S ∈ R^{128×128})
    y = W_out · (RMSNorm(o) ⊙ w ⊙ σ(z))

The sigmoid output gate is the one numerical difference from Qwen3.5's GDN (q4:719).

## Mixture of experts (every trunk layer)
256 routed experts (SwiGLU, width 512), top 8, plus one shared expert with a scalar sigmoid gate:

    p = softmax(W_r x);  E = top8(p);  w_e = p_e / Σ_{E} p
    y = Σ_{e∈E} w_e · down_e(SiLU(gate_e x) ⊙ up_e x)  +  σ(w_sg · x) · Shared(x)
                                                       cb ffn_moe_probs, ffn_moe_topk, ffn_moe_weights_norm, ffn_moe_out

No routing bias and no weight scale.

## MTP (layer 40)
Takes the trunk's flattened residual h at position p (cb `h_nextn`) and the embedding of token p+1:
X_s = W_eh [RMSNorm(e) ; RMSNorm(h_s)], then one full layer (hc mix → attention → MoE) and its own head mixer
into the shared `output`. For `--spec-type draft-mtp` it is chained: each draft step feeds its own h back in.

## Parameter count (from the tensor shapes)
| | parameters |
|---|---|
| one Gated DeltaNet layer (mixer + MoE + hyper-connections) | 851.2 M (71.0 M active) |
| one attention layer (same) | 846.0 M (65.9 M active) |
| one expert | 3.15 M |
| PLE dense part (key, value, norms, conv) | 21.0 M |
| embedding / output head | 508.6 M each (untied) |
| MTP block | 858.6 M |
| **total, without engram and MTP** | **35.04 B** (34.02 B layers + 2 × 0.51 B embedding and head) |
| **active per token** | **3.32 B** (2.81 B in the layers + 0.51 B output head) |
| engram table | 20.5 B values, of which 2,048 are read per token |

"35B-A3B" is right. Counts like "56B" include the engram table and the vision tower; "3.8B active" doesn't match
these shapes.

## Vision
An unmodified Qwen3-VL ViT (`mmproj-BF16.gguf`). Its hooks into the language model: image positions get (t, h, w)
RoPE positions, the indexer pools image keys at their first member's position, and the engram hashes image
positions as `ple.image_token_id`.
