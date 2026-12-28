# model : nemochonk : record layer inputs for draft models

**Why.** `llama_model_nemochonk::graph::build_trunk` never fills `res->t_layer_inp`, so a DFlash draft (which reads the
target's per-layer residual readout through `LLM_KV_TARGET_LAYERS`) cannot run on a NemoChonk-Nano target: the draft
context initializes, and the first decode aborts with `layer input tensor is null` (`llama-graph.cpp`). Other hybrid and
hyper-connection graphs already expose it (`deepseek4.cpp`, `qwen4exp.cpp`, `muse-glimmer.cpp`, ...).

**What.** Two assignments, no new flags or metadata:
- `res->t_layer_inp[il] = cur;` — the normalized readout each block's attention (and, through `hc_moe_read`, its experts)
  consumes: the hyper-connection equivalent of the residual-stream "layer input" other models expose.
- `res->t_layer_inp[n_layer] = out;` — the final readout in front of the LM head, for drafts whose last tap is the last
  block (TensorFold's `NemoChonk-Nano-95B-A7B-DFlash2`: `target_layer_ids [0, 10, 19, 29, 39]` on a 40-block target; the
  draft's GGUF stores the engine indices `[1, 11, 20, 30, 40]`, the `+1` convention of `conversion/muse_glimmer.py` and
  `conversion/qwen.py`). Without a draft nothing changes: the tensors are only read when `embeddings_layer_inp[il]` is set.

**Measured** (b13724 + this patch, Windows, RTX 4070 Ti SUPER, target `ISTA-DASLab` GSQ-RCO IQ2_XXS with `--cpu-moe`,
draft TensorFold DFlash2 block 16 converted to GGUF, `--spec-type draft-dflash`, n_max 15, greedy cells, 4 materials):
- with the tap: τ 1.98 accepted tokens per round (τ = 2.09 / 2.43 / 1.55 on the three greedy materials, identical through
  the device-buffer and the host-copy feature paths);
- zeroed tap (ablation build): τ 1.09 — the draft is blind without the features; the same readout shifted by one token: τ 1.50.
So the features reach the draft and are position-aligned. The absolute τ is a property of the 2-bit target (the drafter's
own card reports 2.57 on the MXFP4 trunk), not of this patch.
