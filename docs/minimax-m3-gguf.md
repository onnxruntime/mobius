# MiniMax-M3.1-Flash GGUF

The [pinned Unsloth GGUF repository](https://huggingface.co/unsloth/MiniMax-M3.1-Flash-GGUF/tree/b17b7f5459c0b8f127ea12ee774409b282521d6a)
has eight text variants: `UD-IQ1_M`, `UD-IQ2_XXS`, `UD-IQ3_S`, `UD-IQ3_XXS`,
`UD-Q2_K_XL`, `UD-Q3_K_XL`, `UD-Q4_K_XL`, and `UD-Q8_K_XL` (4-7 shards each).
Keep a complete split set, **including its metadata-only first shard**.
Every shard is registered and hashed in the saved package; loading verifies
metadata-only shards as well as tensor payloads.

```python
import os
os.environ["MOBIUS_EXPERIMENTAL_OPSET29"] = "1"
from mobius import build_from_gguf

package = build_from_gguf(
    "weights/MiniMax-M3.1-Flash-UD-IQ1_M-00001-of-00004.gguf",
    execution_provider="onnx-standard",
)
package.save("weights")
```

This dedicated text decoder preserves original F32/BF16 and quantized payloads,
including projection-specific NVFP4 expert scales. Observed packed formats are
IQ1_M, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_XXS, IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0, and NVFP4.
Routed experts use selected-expert `GroupedMatMul`; main attention gathers selected
blocks instead of evaluating dense main-attention scores. Indexer scoring still
compares against the complete index-key history, and packed-bank decoding can
require full-bank workspace.

All 60 M3.1 layers retain their physical sparse indexers, independently of the
three leading **dense FFNs**. Older M3 files without those leading indexers keep
their physical dense-attention schedule. An explicit indexer schedule must agree
with the tensors; this is not an alias of MiniMax-01 Lightning Attention.

The dynamic ABI exposes `past_key_values.i.key/value/index_key` and corresponding
`present.i.*` outputs (index keys only on sparse layers). Cache batch/sequence
axes are 0/2. Positions must be contiguous cache slots; right padding is supported,
not left-padding equivalence, arbitrary position holes, static or paged caches.
Rollback must truncate **all** cache families; reorder/duplication must gather
every family and the history mask consistently. Optional `output_layer_indices`
exposes residual hidden states; it does not implement a draft engine.

The repository also contains `mmproj-BF16.gguf`, `mmproj-F32.gguf`,
`dspark-MiniMax-M3.1-Flash-Q8_0.gguf` (`dflash`), and calibration
`imatrix_unsloth.gguf`. This route is **text-only**: it does not package image/video
insertion, DSpark pairing, speculative acceptance, or calibration data.
The pinned header/native-block inventory is
`tests/data/gguf_minimax_m3_headers.json.xz`. Reduced float/native-codec prefill,
cached decode, and state fixtures are not full-checkpoint parity, generation,
or production ORT/kernel/performance qualification. Construction is not gated on
those unperformed qualifications. BF16 is the model-specific default for compute,
activations and all cache families; explicit `dtype="bf16"` and `dtype="f32"` are
honored without changing source bytes. Effective GGUF norm weights, expert scale
sidecars, routing correction/probabilities, normalization, sigmoid and softmax reductions,
RoPE phase generation and sparse-index scores retain FP32 precision. Main attention
scores and individual expert contributions retain upstream activation-rounding
boundaries. Reduced upstream prefill/cached-state comparisons cover both dtypes;
this is not full-checkpoint qualification. Installed-runtime BF16/opset-29 kernel
availability is separate from faithful graph construction.
