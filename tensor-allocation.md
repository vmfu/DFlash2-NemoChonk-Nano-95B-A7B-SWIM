# Tensor allocation

Groups: FFN = blk.*.ffn_{gate,up,down} (15 tensors, 590M params); attention = attn_{q,k,v,output} (20, 126M); fc (1, 47M); conv = {attn,ffn}_conv_proj (10, 24M); selectors = selector_{predecessor,successor} (2, 134M); 1-D norms and conv bases stay F32 (32 tensors).

| card | FFN | attention | fc | conv | selectors | head/selector_hidden | MiB | saved |
|---|---|---|---|---|---|---|---:|---:|
| reference (Q4_K) | Q4_K | Q4_K | Q4_K | Q4_K | Q4_K | Q4_K | 495.4 | — |
| SWIM-L | Q3_K | Q4_K | Q4_K | Q4_K | Q4_K | Q4_K | 423.7 | −14.5 % |
| SWIM-S | IQ2_XXS | Q3_K | Q3_K | Q3_K | Q4_K | Q4_K | 303.0 | −38.8 % |
