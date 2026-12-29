---
license: other
license_name: mistral-5-ecosystem-open-weight-license
license_link: LICENSE.md
base_model: mistralai/NemoChonk-Nano-95B-A7B-Preview
base_model_relation: adapter
pipeline_tag: text-generation
library_name: gguf
tags: [speculative-decoding, dflash2, drafter, nemochonk, mistral, swim, gguf]
---

# DFlash2-NemoChonk-Nano-95B-A7B-SWIM — −38.8 % drafter VRAM at parity

[![License](https://img.shields.io/badge/license-Mistral%205%20Ecosystem%20Open%20Weight-blue)](https://huggingface.co/ARRANCORE/DFlash2-NemoChonk-Nano-95B-A7B-SWIM/blob/main/LICENSE.md)
[![llama.cpp](https://img.shields.io/badge/runtime-llama.cpp%20%2B%20forks-green)](https://github.com/ggml-org/llama.cpp/pull/36099)
[![GGUF](https://img.shields.io/badge/format-GGUF-lightgrey)](https://huggingface.co/docs/hub/gguf)
[![Target](https://img.shields.io/badge/target-NemoChonk%20Nano%2095B%20A7B-orange)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
[![Code](https://img.shields.io/badge/build%20code-GitHub-black)](https://github.com/vmfu/DFlash2-NemoChonk-Nano-95B-A7B-SWIM)
[![Downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2FARRANCORE%2FDFlash2-NemoChonk-Nano-95B-A7B-SWIM&query=%24.downloads&label=downloads&color=yellow)](https://huggingface.co/ARRANCORE/DFlash2-NemoChonk-Nano-95B-A7B-SWIM?tab=downloads)

A tensor-wise requantization of the [TensorFold DFlash2 drafter](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2) (921.7M params, BF16, block 16) and the first GGUF of it. No training, no new weights: every card is the official body with a per-group allocation (SWIM: Surgical Weight-wise Imatrix Mixed-precision). **Every MiB you do not spend on the drafter is MoE cache or context.**

**192 MiB of drafter VRAM returned at strict parity** with the plain Q4_K layout (11 pairs, greedy, n_max 15): Δτ −1.1 % (5+/6−) to the reference, −4.6 % (5+/6−) to the FFN-Q3_K base; agent trajectories r1 +5.8 %; lossless near-ties only. That is ≈ 20k f16 context tokens on this target, or the same amount of expert cache on a cpu-moe lane.

**Read the fine print:** against the FFN-Q3_K base card the same 11 pairs give Δτ −4.6 % (5+/6−): the FFN IQ2_XXS step costs a few percent on this material mix (the base itself runs +4.1 % vs the reference on these materials). If you want that margin back, take **DFlash2-NemoChonk-Nano-95B-A7B-SWIM-L** (+121 MiB).

## Quick start

The draft reads the target's per-layer residual readout. llama.cpp ≥ b13724 knows `nemochonk` but does not record it yet — the fix is two lines ([PR #36099](https://github.com/ggml-org/llama.cpp/pull/36099), branch `nemochonk-layer-inputs` of [vmfu/llama.cpp](https://github.com/vmfu/llama.cpp)). Three ways to get an engine:

1. **Ready-made binary** (Windows x64, CUDA 13.5, built from b13724 + the tap + an optional draft-imatrix collector): `engine/llama-b13724-nemochonk-tap-imatrix-win-cuda135-x64.zip` here on the Hub or as a [GitHub release asset](https://github.com/vmfu/DFlash2-NemoChonk-Nano-95B-A7B-SWIM/releases/tag/v1.0.0) (sha256 `65078293e8c84f07`) — the exact build every number on this page was measured with. Unzip and run `llama-server.exe` from that folder.
2. **Patch and build yourself**: `git apply engine/nemochonk-layer-inputs.patch` on llama.cpp master (the file is unchanged since b13724), build as usual.
3. **By hand**: in `src/models/nemochonk.cpp`, `build_trunk()`, right after `ggml_build_forward_expand(gf, cur);` at the top of the layer loop add `res->t_layer_inp[il] = cur;`, and replace the final `return read(model.hc_head_read, model.output_norm, -1);` with `auto * out = read(model.hc_head_read, model.output_norm, -1); res->t_layer_inp[n_layer] = out; return out;`. See `engine/README.md`.

Then:

```bash
llama-server -m NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS.gguf -ngl 99 --cpu-moe --moe-cache-fit --load-mode mmap -c 131072 \
  --model-draft DFlash2-NemoChonk-Nano-95B-A7B-SWIM-S.gguf --spec-type draft-dflash --spec-draft-n-max 15 --spec-draft-p-min 0 --n-gpu-layers-draft 99 \
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --alias nemochonk-95b
```

*If the card saves you VRAM, tap ♥ on the Hub — it tells us the measurement was worth reading.*

## Pick a card

| Card | Draft VRAM, MiB | saved vs reference | Δτ vs reference |
|---|---:|---:|---|
| ★ DFlash2-NemoChonk-Nano-95B-A7B-SWIM-S — FFN iq2_xxs, attention / fc / conv q3_k, selectors q4k | 303.0 | −38.8 % | −1.1 % (5+/6−), parity |
| DFlash2-NemoChonk-Nano-95B-A7B-SWIM-L — FFN Q3_K | 424 | −14.5 % | −0.3 % (4+/4−), parity |
| reference — Q4_K | 495.4 | — | base |
| DFlash2-NemoChonk-Nano-95B-A7B-SWIM-candidate-IQ2_XS.gguf — FFN IQ2_XS (imatrix), attention / fc / conv Q3_K, selectors q4_k | 319.8 | −35.4 % | +3.4 % (4+/5−) vs reference, −0.7 % vs base — measured, not recommended |

τ = accepted tokens per verification round including the bonus token; greedy targets and drafts, n_max 15; 11 pairs = 12 materials × 1 restart (one material excluded by the rounds gate); «parity» = |Δτ| < 3 % with signs on both sides. Noise is written as noise.

![Drafter VRAM by card](diagrams/vram.svg)

## Why it works

- **MiB = MoE cache or context.** On a 16 GB card the IQ2_XXS trunk keeps its experts in system memory and a VRAM cache decides the decode speed; on a 32 GB card every MiB of the drafter is context (192 MiB ≈ 19.70176k f16 tokens here).
- **Mixed precision by measurement.** Each tensor group was lowered alone and kept only at parity; the FFN carries the saving with an importance matrix collected on-policy by the drafter itself in a live speculative session. A uniform Q8_0 draft buys nothing, and «lower» is not always lower: Q5_K selectors are +16 MiB over the official Q4_K.
- **Profile before quantization.** Cards were compared at the drafter's native block (n_max 15, greedy drafts). On our 16 GB cpu-moe lane the trunk alone runs at 35.9 t/s and with any draft at 5–24 t/s: every drafted token pulls its own experts from RAM, so the speed-up belongs to GPUs that hold the whole trunk.

## What we measured (and what we did not)

- Trunk `ISTA-DASLab` GSQ-RCO **IQ2_XXS (2.06 bpw)**, RTX 4070 Ti SUPER 16 GB, experts in system memory. On this trunk the reference layout accepts **τ 1.98** (greedy, n_max 15) — **−23.1 % vs the 2.57 the drafter's own card reports on the MXFP4/BF16 trunk**: a 2-bit target hands the draft features it was not trained on. Every card here is compared with the reference on the same lane.
- Not measured here: decode on a GPU that holds the whole trunk, long-context acceptance, the official Mistral BF16 trunk.
- Negative results stay in the record: a zero feature tap collapses the draft to τ 1.09, a one-token shift to 1.50; Q8_0 selectors cost +64 MiB for nothing.

<details>
<summary>Methodology: tap, profile, sensitivity map, FFN curve, combination, agents, lossless</summary>

### The tap (which target state the draft reads)

![The tap](diagrams/tap.svg)

The target is a hyper-connection model (3 residual streams); the draft reads a readout of them. Formulations were measured against two controls — zero features (blind draft, τ 1.09) and the readout shifted by one token (τ 1.50) — so the features provably reach the draft and are position-aligned:

| tap | τ greedy | τ sampled |
|---|---:|---:|
| p1 | 1.976 (n 2) | — (n 0) |
| p0 | 1.982 (n 2) | — (n 0) |
| mpost_p0 | 1.981 (n 2) | 1.851 (n 4) |
| head_p0 | 2.031 (n 2) | 1.790 (n 4) |
| head_p1 | 1.919 (n 2) | 1.820 (n 3) |
| mean_p0 | 1.775 (n 2) | 1.772 (n 4) |
| d3_ffn_in | 1.891 (n 3) | — (n 0) |
| d3_shift | 1.502 (n 3) | — (n 0) |
| d3_zero | 1.092 (n 3) | — (n 0) |

The formulations are within noise of each other; the cards use `dflash.target_layers = [1, 11, 20, 30, 40]` (readout after block i = input of layer i+1, the final readout), the convention of llama.cpp's own DFlash converters.

### Profile (n_max × draft sampling, sampled targets, 2 restarts × 4 materials)

| configuration | τ | decode, t/s | vs trunk |
|---|---:|---:|---:|
| trunk | — | 35.9 | 1.00× |
| n4g | 1.81 | 22.5 | 0.63× |
| n4p | 1.81 | 24.3 | 0.68× |
| n8g | 1.81 | 16.7 | 0.47× |
| n8p | 1.91 | 17.2 | 0.48× |
| n15g | 1.95 | 6.5 | 0.18× |
| n15p | 1.84 | 5.4 | 0.15× |

### Sensitivity map (one group at a time on the FFN-Q3_K base, greedy, n_max 15, 8 pairs)

| group | MiB | Δτ vs reference | Δτ vs base | class |
|---|---:|---:|---:|---|
| FFN Q3_K (base) | 423.7 | −0.3 % (4+/4−) | — () | base |
| + attention Q3_K | 407.7 | +0.8 % (4+/4−) | +1.2 % (6+/2−) | PARITY |
| + fc Q3_K | 417.7 | +0.7 % (4+/4−) | +1.1 % (4+/4−) | PARITY |
| + conv_proj Q3_K | 417.7 | −1.2 % (4+/4−) | −0.7 % (6+/2−) | PARITY |
| + selectors Q6_K | 456.7 | −0.6 % (2+/6−) | −0.2 % (2+/4−) | PARITY |
| + selectors Q5_K | 439.7 | −1.1 % (2+/4−) | −0.7 % (2+/6−) | PARITY |
| + selectors Q3_K | 406.7 | −3.5 % (0+/6−) | −7.4 % (1+/5−) | TOLERANT |

### FFN curve with the on-policy importance matrix (8 pairs each)

| FFN type | MiB | Δτ vs reference | Δτ vs base | class |
|---|---:|---:|---:|---|
| f3u | 398.3 | +2.4 % (4+/4−) | +2.7 % (4+/4−) | PARITY |
| f2xu | 347.7 | +1.9 % (6+/2−) | +2.3 % (4+/2−) | PARITY |
| f2xxu | 330.8 | −0.4 % (4+/2−) | −0.0 % (4+/4−) | PARITY |

### Combination (11 pairs = 12 materials × 1 restart, greedy deterministic; agent trajectories once, the same reason), lossless

- vs reference: Δτ −1.1 % (5+/6−), PARITY; vs base: Δτ −4.6 % (5+/6−), TOLERANT; per-position acceptance 54.0, 24.4, 12.3, 6.5.
- agents r1: τ 2.125 vs 2.009 (+5.8 %), decode 6.0 vs 6.2 t/s, tool calls 76 vs 85.
- lossless (greedy, draft + target vs target alone): 6 near-ties, 0 early divergences.
- second candidate (FFN IQ2_XS instead of IQ2_XXS, 319.8 MiB = −35.4 %): Δτ +3.4 % (4+/5−) vs reference, −0.7 % (4+/7−) vs base; not taken through agents/lossless.

### Importance matrix

`lowvram/…-imatrix-ffn-onpolicy.dat`: 48 tensors, 2111050 accumulations, sha256 `61a62c2742d7c75f`; collected by the draft in a live speculative session on the reference card (24 profile requests in 6 materials + two 10k-token contexts, on-policy).

</details>

## Files and SHA-256

| file | bytes | SHA-256 |
|---|---:|---|
| DFlash2-NemoChonk-Nano-95B-A7B-SWIM-reference.gguf | None | `89cb1107ca0f593ff6dbd426664e1dd3ecfeaf430a4325db202effc6db0903c3` |
| DFlash2-NemoChonk-Nano-95B-A7B-SWIM-L.gguf | 463428480 | `1d9db581df6a85de7fc96a7cc0f4a21b9e18bd0301909f8116c261c10e967bc6` |
| DFlash2-NemoChonk-Nano-95B-A7B-SWIM-S.gguf | 336862336 | `1fba90c278ef1975c02855784f090b7a3c191139f3acc985bef81cad2fac7bd1` |
| DFlash2-NemoChonk-Nano-95B-A7B-SWIM-candidate-IQ2_XS.gguf | 354557056 | `bc6f113ff568473302bb7659e39f6e1b416655c9b53d77ea6640fa911e859acd` |

Source: TensorFold/NemoChonk-Nano-95B-A7B-DFlash2 `model.safetensors` (sha256 `7c0a4ac72bc969c3dcef2f78ad68e23997580f71423c361c5f7cb50af8c071e1`); tokenizer copied byte for byte from the target GGUF. Build everything yourself with `lowvram/build_cards.py` (converts the safetensors, then quantizes; reproduces the files byte for byte).

Code, measurements, the engine patch and the build script: [github.com/vmfu/DFlash2-NemoChonk-Nano-95B-A7B-SWIM](https://github.com/vmfu/DFlash2-NemoChonk-Nano-95B-A7B-SWIM).

## License

Mistral 5 Ecosystem Open Weight License (LICENSE.md): the cards are derivatives of the draft, which is a derivative of the target. Attribution notice: 2026 - Mistral. Draft: TensorFold. GGUF conversion, layouts, importance matrix, the nemochonk layer-input tap, measurements and text: ARRANCORE.
