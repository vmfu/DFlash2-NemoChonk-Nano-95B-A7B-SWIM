# Engine: llama.cpp with the nemochonk layer-input tap

DFlash drafts read the target's per-layer residual readout through `LLM_KV_TARGET_LAYERS`. `llama_model_nemochonk::graph::build_trunk`
never filled `res->t_layer_inp`, so any DFlash draft aborted with `layer input tensor is null` on a NemoChonk target. The fix is five lines
(PR: https://github.com/ggml-org/llama.cpp/pull/36099; branch `nemochonk-layer-inputs` of https://github.com/vmfu/llama.cpp).

## 1. Ready-made binary (Windows x64, CUDA 13.5)

`llama-b13724-nemochonk-tap-imatrix-win-cuda135-x64.zip` — sha256 `65078293e8c84f07804fe7a298a1f7ea6e0f63ac1227f4b188896b57d6e78b76` (see the `.sha256` file next to it). Built from b13724 (upstream 69018f9) + this tap + the draft-imatrix
collector (`--spec-imatrix-out`, inactive unless given). Unzip, run `llama-server.exe` from that folder. The NVIDIA runtime DLLs inside are
the redistributables shipped in the official b13724 release.

## 2. Patch and build

    git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
    git apply /path/to/nemochonk-layer-inputs.patch        # applies cleanly on master (file unchanged since b13724)
    cmake -B build -DGGML_CUDA=ON && cmake --build build --config Release -j

or use the fork branch: `git clone -b nemochonk-layer-inputs https://github.com/vmfu/llama.cpp`.

## 3. By hand (two edits in `src/models/nemochonk.cpp`, `build_trunk()`)

1. In the layer loop, right after `ggml_build_forward_expand(gf, cur);` (the first line after `cb(cur, "attn_norm", il);`) add:

        res->t_layer_inp[il] = cur;

2. Replace the last line of the function

        return read(model.hc_head_read, model.output_norm, -1);

   with

        auto * out = read(model.hc_head_read, model.output_norm, -1);
        res->t_layer_inp[n_layer] = out;
        return out;

Without a draft nothing changes: the tensors are only read when a draft asks for them.

## Run

    llama-server -m NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS.gguf -ngl 99 --cpu-moe --moe-cache-fit --load-mode mmap -c 131072 --model-draft DFlash2-NemoChonk-Nano-95B-A7B-SWIM-S.gguf --spec-type draft-dflash --spec-draft-n-max 15 --spec-draft-p-min 0 --n-gpu-layers-draft 99 --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --alias nemochonk-95b

The draft's GGUF stores the engine-side layer indices `dflash.target_layers = [1, 11, 20, 30, 40]` (HF `target_layer_ids` + 1: readout after block i = input of layer i+1, the final readout).
