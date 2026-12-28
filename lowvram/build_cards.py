# -*- coding: utf-8 -*-
"""Build the SWIM drafter cards for NemoChonk-Nano-95B-A7B from the TensorFold DFlash2 draft (HF safetensors).

Stage 1 (convert): the HF draft (`model.safetensors`, `DFlash2DraftModel`, 81 tensors, BF16) is written as a GGUF `dflash`
model: BF16 bytes verbatim, 1-D norms and conv base kernels as F32, the tokenizer copied byte for byte from the target's
GGUF (tekken-num3, 262 144 tokens) and the DFlash-2 metadata taken from `config.json` (block 16, conv k=4 g=16, selector
256/32, sliding window 4096 on 4 layers, RoPE off on layer 4, taps = HF `target_layer_ids` + 1: the engine's layer-input
index i is the readout after block i-1, n_layer = the final readout — the convention of llama.cpp's own converters).
Stage 2 (quantize): `llama-quantize --pure --tensor-type <regex>=<type>`; tensors no rule matches get Q4_K, 1-D tensors stay
F32. No training, no new weights: every card is the official body with a tensor-group allocation. Cards with an IQ-type FFN
additionally need an importance matrix — the one published with this repository (collected on-policy in a live speculative
session on the same lane) or one collected the same way on yours.

    python build_cards.py --safetensors model.safetensors --config config.json --trunk-gguf <target>.gguf \
        --llama-quantize /path/to/llama-quantize --out ./cards [--imatrix DFlash2-NemoChonk-Nano-95B-A7B-SWIM-imatrix-ffn-onpolicy.dat]
    python build_cards.py --dry-run ...      # print the commands and the expected tensor types, build nothing

Requirements: Python 3.8+ (standard library only), `llama-quantize` from a llama.cpp build that knows the `dflash`
architecture (b13724 or newer; the draft itself needs the target to expose its layer inputs for drafts).
"""
import argparse
import array
import hashlib
import json
import mmap
import os
import re
import struct
import subprocess
import sys

BASE_TYPE = "Q4_K"
BF16, F32 = 30, 0
FFN = r"blk\..*\.ffn_(gate|up|down)\.weight"
ATTN = r"blk\..*\.attn_(q|k|v|output)\.weight"
CONV = r"blk\..*\.(attn|ffn)_conv_proj\.weight"
FC = r"fc\.weight"
SEL = r"selector_(predecessor|successor)\.weight"
LAYOUTS = {                                  # card -> (rules in order: the FIRST matching regex wins, description)
    "reference": (None, "the plain Q4_K layout of the converted draft: the reference every card is compared with (495.4 MiB of tensors)"),
    "SWIM-L": ([FFN + "=Q3_K"], "FFN Q3_K, everything else Q4_K: 423.7 MiB, -14.5 % (parity, 8 + 12 pairs)"),
    "SWIM-S": ([ATTN + "=Q3_K", FC + "=Q3_K", CONV + "=Q3_K", FFN + "=IQ2_XXS"],
               "attention / fc / conv Q3_K, FFN IQ2_XXS with the importance matrix, selectors Q4_K: 303.0 MiB, -38.8 % "
               "(parity with the reference on 12 pairs, agents +5.8 %, lossless near-ties; -4.6 % vs the FFN-Q3_K base)"),
    "candidate-IQ2_XS": ([ATTN + "=Q3_K", FC + "=Q3_K", CONV + "=Q3_K", FFN + "=IQ2_XS"],
                         "same with FFN IQ2_XS: 319.8 MiB, -35.4 % (measured on 12 pairs: +3.4 % vs reference, -0.7 % vs base; not recommended)"),
}
IQ_CARDS = {"SWIM-S", "candidate-IQ2_XS"}   # cards with an importance-matrix FFN: require --imatrix
MAP = {'fc.weight': 'fc.weight', 'enc.output_norm.weight': 'hidden_norm.weight', 'output_norm.weight': 'norm.weight',
       'selector_hidden.weight': 'candidate_selector.hidden_projection.weight',
       'selector_predecessor.weight': 'candidate_selector.predecessor_codebook',
       'selector_successor.weight': 'candidate_selector.successor_codebook'}
BLK = {'attn_norm.weight': 'input_layernorm.weight', 'attn_conv_proj.weight': 'attention_conv.kernel_projection.weight',
       'attn_conv_base': 'attention_conv.base_kernel', 'attn_q.weight': 'self_attn.q_proj.weight', 'attn_k.weight': 'self_attn.k_proj.weight',
       'attn_v.weight': 'self_attn.v_proj.weight', 'attn_q_norm.weight': 'self_attn.q_norm.weight', 'attn_k_norm.weight': 'self_attn.k_norm.weight',
       'attn_output.weight': 'self_attn.o_proj.weight', 'ffn_norm.weight': 'post_attention_layernorm.weight',
       'ffn_conv_proj.weight': 'mlp_conv.kernel_projection.weight', 'ffn_conv_base': 'mlp_conv.base_kernel',
       'ffn_gate.weight': 'mlp.gate_proj.weight', 'ffn_up.weight': 'mlp.up_proj.weight', 'ffn_down.weight': 'mlp.down_proj.weight'}


# ---------------------------------------------------------------- GGUF v3 (stdlib)
ITEM = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def _rs(f):
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n)


def _ws(s):
    b = s.encode("utf-8") if isinstance(s, str) else bytes(s)
    return struct.pack("<Q", len(b)) + b


def read_kv(path):
    """KV pairs of a GGUF v3 file as [(key, ty, raw_value_bytes)] and the tensor directory."""
    out, tensors = [], []
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF", "not a GGUF file"
        ver, n_t, n_kv = struct.unpack("<IQQ", f.read(20))
        assert ver == 3, "GGUF v3 expected"
        for _ in range(n_kv):
            key = _rs(f).decode("utf-8")
            (ty,) = struct.unpack("<I", f.read(4))
            if ty == 8:
                b = _rs(f)
                raw = struct.pack("<Q", len(b)) + b
            elif ty == 9:
                et, n = struct.unpack("<IQ", f.read(12))
                if et == 8:
                    raw = b"".join(_ws(_rs(f)) for _ in range(n))
                else:
                    raw = f.read(n * ITEM[et])
                raw = struct.pack("<IQ", et, n) + raw
            else:
                raw = f.read(ITEM[ty])
            out.append((key, ty, raw))
        for _ in range(n_t):
            name = _rs(f).decode("utf-8")
            n_d = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack("<%dQ" % n_d, f.read(8 * n_d))
            ty, off = struct.unpack("<IQ", f.read(12))
            tensors.append((name, dims, ty, off))
    return out, tensors


def scalar(ty, val):
    return struct.pack(FMT[ty], val)


def str_val(s):
    return _ws(s)


def arr(et, items):
    if et == 8:
        return struct.pack("<IQ", et, len(items)) + b"".join(_ws(x) for x in items)
    return struct.pack("<IQ", et, len(items)) + struct.pack("<%d%s" % (len(items), FMT[et][1:]), *items)


def write_gguf(path, kv, tensors):
    """kv: [(key, ty, raw)]; tensors: [(name, dims, ty, bytes)]."""
    blob = b"".join(_ws(k) + struct.pack("<I", t) + raw for k, t, raw in kv)
    align = 32
    off, cursor = [], 0
    for _, _, _, data in tensors:
        o = (cursor + align - 1) // align * align
        off.append(o)
        cursor = o + len(data)
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)))
        f.write(blob)
        for (name, dims, ty, data), o in zip(tensors, off):
            nb = name.encode("utf-8")
            f.write(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims)) + struct.pack("<%dQ" % len(dims), *dims) + struct.pack("<IQ", ty, o))
        pos = f.tell()
        f.write(b"\x00" * ((pos + align - 1) // align * align - pos))
        for (_, _, _, data), o in zip(tensors, off):
            pos = f.tell()
            if pos < o:
                f.write(b"\x00" * (o - pos))
            f.write(data)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- stage 1: convert
def gguf_names():
    return list(MAP) + ["blk.%d.%s" % (i, k) for i in range(5) for k in BLK]


def hf_of(name):
    if name in MAP:
        return MAP[name]
    _, i, key = name.split(".", 2)
    return "layers.%s.%s" % (i, BLK[key])


def gguf_type(name):
    return F32 if (name.endswith("_norm.weight") or name in ("hidden_norm.weight", "norm.weight") or name.endswith("_conv_base")) else BF16


def convert(safetensors, config_path, trunk_gguf, out_path, taps=None):
    cfg = json.load(open(config_path, encoding="utf-8"))
    dc = cfg["dflash_config"]
    assert cfg["architectures"] == ["DFlash2DraftModel"] and cfg["num_hidden_layers"] == 5, "expected the 5-layer DFlash2DraftModel"
    taps = taps or [int(x) + 1 for x in dc["target_layer_ids"]]       # engine index = readout after the block (HF id + 1)
    tensors = []
    with open(safetensors, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        n = struct.unpack("<Q", mm[:8])[0]
        head = json.loads(mm[8:8 + n])
        head.pop("__metadata__", None)
        base = 8 + n
        for name in gguf_names():
            h = head.pop(hf_of(name))
            assert h["dtype"] == "BF16", (name, h["dtype"])
            raw = mm[base + h["data_offsets"][0]: base + h["data_offsets"][1]]
            if gguf_type(name) == BF16:
                data = bytes(raw)
            else:
                a16 = array.array("H")
                a16.frombytes(raw)
                data = array.array("I", [u << 16 for u in a16]).tobytes()
            tensors.append((name, tuple(int(x) for x in h["shape"][::-1]), gguf_type(name), data))
        mm.close()
        assert not head, "unmapped safetensors tensors: %s" % sorted(head)[:5]
    tkv, _ = read_kv(trunk_gguf)
    tok = [(k, t, raw) for k, t, raw in tkv if k.startswith("tokenizer.") and k != "tokenizer.ggml.mask_token_id"]
    assert len([1 for k, t, raw in tok if k == "tokenizer.ggml.tokens"]) == 1
    swa = [lt == "sliding_attention" for lt in cfg["layer_types"]]
    rope = [i not in cfg["no_rope_layers"] for i in range(5)]
    kv = [
        ("general.architecture", 8, str_val("dflash")), ("general.type", 8, str_val("model")), ("general.size_label", 8, str_val("921.7M")),
        ("general.name", 8, str_val("NemoChonk Nano 95B A7B DFlash2 (TensorFold)")),
        ("general.license", 8, str_val("other")), ("general.license.name", 8, str_val("mistral-5-ecosystem-open-weight-license")),
        ("general.license.link", 8, str_val("LICENSE.md")),
        ("general.base_model.count", 4, scalar(4, 1)), ("general.base_model.0.name", 8, str_val("NemoChonk-Nano-95B-A7B-Preview")),
        ("general.base_model.0.organization", 8, str_val("Mistral AI")),
        ("general.base_model.0.repo_url", 8, str_val("https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview")),
        ("general.tags", 9, arr(8, ["speculative-decoding", "dflash"])),
        ("dflash.block_count", 4, scalar(4, 5)), ("dflash.context_length", 4, scalar(4, cfg["max_position_embeddings"])),
        ("dflash.embedding_length", 4, scalar(4, cfg["hidden_size"])), ("dflash.feed_forward_length", 4, scalar(4, cfg["intermediate_size"])),
        ("dflash.attention.head_count", 4, scalar(4, cfg["num_attention_heads"])), ("dflash.attention.head_count_kv", 4, scalar(4, cfg["num_key_value_heads"])),
        ("dflash.attention.causal", 7, scalar(7, bool(cfg["is_causal"]))), ("dflash.rope.freq_base", 6, scalar(6, float(cfg["rope_theta"]))),
        ("dflash.attention.layer_norm_rms_epsilon", 6, scalar(6, float(cfg["rms_norm_eps"]))),
        ("dflash.attention.key_length", 4, scalar(4, cfg["head_dim"])), ("dflash.attention.value_length", 4, scalar(4, cfg["head_dim"])),
        ("dflash.block_size", 4, scalar(4, dc["block_size"])), ("dflash.conv_kernel_size", 4, scalar(4, dc["conv_kernel_size"])),
        ("dflash.conv_group_size", 4, scalar(4, dc["conv_group_size"])), ("dflash.selector_rank", 4, scalar(4, dc["selector_rank"])),
        ("dflash.selector_top_k", 4, scalar(4, dc["selector_top_k"])),
        ("dflash.target_layers", 9, arr(5, taps)),
        ("dflash.attention.sliding_window", 4, scalar(4, cfg["sliding_window"])),
        ("dflash.attention.sliding_window_pattern", 9, arr(7, swa)),
        ("dflash.attention.rope_pattern", 9, arr(7, rope)),
    ] + tok + [("tokenizer.ggml.mask_token_id", 4, scalar(4, dc["mask_token_id"]))]
    write_gguf(out_path, kv, tensors)
    return {"tensors": len(tensors), "taps": taps, "bytes": os.path.getsize(out_path), "sha256": sha256(out_path)}


# ---------------------------------------------------------------- stage 2: quantize
def types_of(path):
    _, tensors = read_kv(path)
    return {n: t for n, _, t, _ in tensors}, tensors


QUANT_SIZES = {  # GGML type -> (name, block, bytes per block); the K/IQ entries are the ones llama-quantize --pure can emit here
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 8: ("Q8_0", 32, 34), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98), 30: ("BF16", 1, 2),
}


def tname(t):
    return QUANT_SIZES[int(t)][0]


def nbytes(t, dims):
    _, block, size = QUANT_SIZES[int(t)]
    n = 1
    for d in dims:
        n *= d
    return n // block * size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--safetensors"), ap.add_argument("--config"), ap.add_argument("--trunk-gguf")
    ap.add_argument("--llama-quantize", required=True), ap.add_argument("--out", required=True)
    ap.add_argument("--imatrix"), ap.add_argument("--cards", default="reference,SWIM-L,SWIM-S"), ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--taps", help="override dflash.target_layers (comma-separated engine indices)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    STEM = "DFlash2-NemoChonk-Nano-95B-A7B-"
    src = os.path.join(a.out, "DFlash2-NemoChonk-Nano-95B-A7B-BF16.gguf")
    conv = None
    if a.safetensors:
        if not a.dry_run:
            conv = convert(a.safetensors, a.config, a.trunk_gguf, src, [int(x) for x in a.taps.split(",")] if a.taps else None)
            print("converted:", conv)
    elif not os.path.exists(src):
        sys.exit("need --safetensors (with --config and --trunk-gguf) or an existing %s" % src)
    report = {}
    for card in a.cards.split(","):
        rules, desc = LAYOUTS[card]
        if card in IQ_CARDS and not a.imatrix:
            sys.exit("%s needs --imatrix" % card)
        dst = os.path.join(a.out, STEM + (card if card.startswith("SWIM") else "SWIM-" + card) + ".gguf")
        cmd = [a.llama_quantize, "--pure"] + (["--imatrix", a.imatrix] if (rules and any("IQ" in r for r in rules) and a.imatrix) else [])
        for r in rules or []:
            cmd += ["--tensor-type", r]
        cmd += [src, dst, BASE_TYPE]
        print("%s: %s\n  %s" % (card, desc, " ".join(cmd)))
        if a.dry_run:
            continue
        if os.path.exists(dst):
            os.remove(dst)
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode != 0 or not os.path.exists(dst):
            sys.exit("llama-quantize failed (%d): %s" % (r.returncode, r.stderr.decode("utf-8", "replace")[-800:]))
        ty, tensors = types_of(dst)
        pats = [(re.compile(p.split("=")[0]), p.split("=")[1]) for p in rules or []]
        exp = {n: next((t for rx, t in pats if rx.search(n)), BASE_TYPE) for n in ty}
        bad = {n: (tname(t), exp[n]) for n, t in ty.items() if not (tname(t) == exp[n] or (exp[n] == BASE_TYPE and tname(t) == "F32"))}
        if bad:
            sys.exit("%s: unexpected types %s" % (card, bad))
        mib = sum(nbytes(t, d) for _, d, t, _ in tensors) / 2 ** 20
        report[card] = {"file": os.path.basename(dst), "bytes": os.path.getsize(dst), "sha256": sha256(dst), "vram_mib": round(mib, 1),
                        "rules": rules or [], "description": desc,
                        "types": {t: sum(1 for v in ty.values() if tname(v) == t) for t in sorted({tname(v) for v in ty.values()})}}
        print("  %s: %.1f MiB of tensors, %s, sha256 %s" % (card, mib, report[card]["types"], report[card]["sha256"][:16]))
    if not a.dry_run:
        rep = {"source": {"safetensors": a.safetensors and sha256(a.safetensors), "config": a.config and sha256(a.config),
                          "converted": conv or {"file": os.path.basename(src), "sha256": sha256(src)}},
               "imatrix": a.imatrix and sha256(a.imatrix), "base_type": BASE_TYPE, "cards": report}
        json.dump(rep, open(os.path.join(a.out, "build.json"), "w", encoding="utf-8"), indent=1)
        print("build.json written")


if __name__ == "__main__":
    main()
