# Changelog

## 1.0.0 (2026-12-28)

- First GGUF of the TensorFold DFlash2 drafter for NemoChonk-Nano-95B-A7B (converter: safetensors -> GGUF dflash, tokenizer from the target).
- Reference layout (Q4_K), SWIM-L (FFN Q3_K), SWIM-S candidate at strict parity.
- llama.cpp tap for nemochonk layer inputs (engine/), with the measurement that proves the features reach the draft.
- Measurements: tap ablations, profile, sensitivity map, FFN curve with an on-policy importance matrix, combination (11 pairs = 12 materials x 1 restart, greedy deterministic), agent trajectories (once), lossless.
