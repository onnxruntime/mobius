# `build()`

Build an ONNX `ModelPackage` from a HuggingFace model ID.

```python
from mobius import build
```

## Signature

```python
def build(
    model_id: str,
    task: str | ModelTask | None = None,
    *,
    module_class: type[nn.Module] | None = None,
    dtype: str | ir.DataType | None = None,
    load_weights: bool = True,
    trust_remote_code: bool = False,
) -> ModelPackage:
```

## Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model_id` | `str` | (required) | HuggingFace model repository ID (e.g. `"meta-llama/Llama-3.2-1B"`). |
| `task` | `str \| ModelTask \| None` | `None` | Model task (e.g. `"text-generation"`). Auto-detected when `None`. |
| `module_class` | `type[nn.Module] \| None` | `None` | Custom module class. Auto-detected from registry when `None`. |
| `dtype` | `str \| ir.DataType \| None` | `None` | Target dtype (`"f32"`, `"f16"`, `"bf16"`). Auto-detected from HF config when `None`. |
| `load_weights` | `bool` | `True` | Whether to download and apply weights from HuggingFace. |
| `trust_remote_code` | `bool` | `False` | Whether to trust remote code when loading the HF config. |

## Returns

`ModelPackage` — A dict-like collection of named `ir.Model` objects.

## Examples

### Kimi K3.1 Pro

Use the experimental opset-29 `onnx-standard` route. **BF16 is the default** for
native and GGUF K3.1 imports; explicit `dtype="f32"` is respected and f16 is
rejected. Required FP32 recurrence, convolution kernels, routing/correction,
normalization and accumulation are retained.

The verified native layouts are
`moonshotai/Kimi-K3.1-Pro@80aff651e9b2d2f5b9f70f92a0a7a77054418e16` and
`unsloth/Kimi-K3.1-Pro@ceb6b52cd3286b9cf2dce27042e6f8b34ae1bce9`.
Keep their original safetensors shards together in a local directory:

```python
import os
from pathlib import Path

os.environ["MOBIUS_EXPERIMENTAL_OPSET29"] = "1"
from mobius import build

weights = Path("kimi-k31-original")
package = build(str(weights), execution_provider="onnx-standard")
package.save(weights)  # beside originals, not a converted weight directory
```

Expert payloads remain original low-nibble-first E2M1 bytes; separate group-32
scale bytes are directly viewed as E8M0 and U8. The pinned
SGLang `3517ced116fac713df959bb0fc9e90fa7fc8b003` decoder uses exponent zero as
zero, exponent 255 as NaN, finite BF16 saturation, and BF16 output rounding.
These are explicit source-specific graph operations, not a redefinition of
generic ONNX E8M0 semantics. K/V interleaving and convolution views are also
resolved in the graph, without export-time dense expansion or repacking.
Selected experts use `GroupedMatMul`; packed decoding can still need full-bank
workspace. The importer validates headers/layouts and seals original file
hashes, byte ranges and graph bindings in `original-safetensors.json`.
Save beside the originals; move the whole directory to relocate it. Original
source files are never copied or rewritten by this save path.

Native multimodal imports produce `vision_encoder`, `embedding`, and `decoder`.
Use `text_only=True` for the standalone token-ID decoder. The encoder implements
K3's MoonViT3d (not K2.5), 2D interleaved rotary, bilinear divided-fixed position
embeddings, temporal mean/2x2 spatial merge, and PatchMergerMLPV2. Its input is
**one** media grid: `pixel_values: float32[T*H*W,3,14,14]` and
`grid_thw: int64[3]`. Grid H/W must be positive/even and T must be 1..4.
Image preprocessing must use the pinned official processor, including resize,
padding and alpha compositing:

```python
from transformers import AutoImageProcessor

processor = AutoImageProcessor.from_pretrained(
    "moonshotai/Kimi-K3.1-Pro",
    revision="80aff651e9b2d2f5b9f70f92a0a7a77054418e16",
    trust_remote_code=True,
)
packed = processor.preprocess(
    [{"type": "image", "image": image}], return_tensors="np"
)
# Split packed["pixel_values"] at cumulative products of packed["grid_thws"].
# Run each media grid separately, then concatenate the output image_features.
```

The verified public processor path handles images. Temporal encoder grids do
not imply a supplied video preprocessing API. `embedding` consumes token IDs
and concatenated `image_features: [image_tokens,7168]`, ordered by placeholders
over the **flattened batch**, and replaces media token 163605. Supply an empty
feature array for text-only decode. `decoder` consumes those embeddings,
full-prefix padding masks and all heterogeneous states. No ORT GenAI adapter
for this processor/state contract is claimed.

The separately released drafter is
`Inferact/Kimi-K3.1-Pro-DSpark@50f5a10c9385fb9a225c534dda8f7a1f5ae87110`.
`build()` imports its original BF16 slices and returns `draft` and
`draft_proposal`; save it beside its own source safetensors. It shares the
target embedding and LM head, rather than inventing or copying those weights:

```python
target = build(
    str(weights), text_only=True, output_layer_indices=[76, 80, 84, 88, 92],
    execution_provider="onnx-standard",
)
draft = build("dspark-original", execution_provider="onnx-standard")
```

Captures are the **pre-normalization next-consumer residual mixtures** of the
named target layers, not bare layer outputs. Target exports also provide
`embedding` and `lm_head` bridges. Feed `[anchor, mask, ..., mask]` embeddings
and committed target captures/positions to `draft`; the release uses seven
slots, five Qwen3 layers and causal window 2048. Its returned KV/position state
contains committed context only, never proposed noise slots. Feed draft hidden
states through the target `lm_head`; `draft_proposal` takes these FP32 base
logits, draft hidden states and `anchor_tokens: [batch,1]`, then emits seven
greedy sequential Markov proposals, step logits and confidence probabilities.

Verification uses the real target graph. Preserve the full pre-verification
state; after partial acceptance, **replay the accepted prefix** from that state.
Do not truncate a KDA recurrent matrix or keep the rejected suffix's state.
Scheduling, sampling alternatives and generic engine integration are not
supplied. Reduced numerical/state and source-byte roundtrips do not establish
full-checkpoint generation quality, quantized SGLang index-cache parity or
production EP/kernel availability. The alternative DFlash2 preview is not
silently treated as DSpark.

#### Original GGUF text sources

The bounded source inventory is
[`KarLexAI/Kimi-K3.1-Pro-GGUF@0f362b9a0f7072f21571972189142a9ad219811b`](https://huggingface.co/KarLexAI/Kimi-K3.1-Pro-GGUF/tree/0f362b9a0f7072f21571972189142a9ad219811b):

| Variant | Original text shards | Observed tensor codecs |
|---|---:|---|
| KLX-IQ1_S | 14 | IQ1_S, IQ2_XXS, Q6_K, Q8_0, F32, BF16 |
| KLX-IQ1_M | 15 | IQ1_S, IQ2_XXS, IQ2_S, IQ2_XS, Q5_K, Q6_K, Q8_0, F32, BF16 |
| KLX-IQ2_XXS | 17 | IQ1_S, IQ2_XXS, IQ2_S, IQ2_XS, Q2_K, Q5_K, Q6_K, Q8_0, F32, BF16 |

Each split set has 2,693 tensors. The variant label is not a tensor codec:
the IQ1_M-labeled set contains no IQ1_M-coded tensors. The pinned official and
Unsloth sources above contain native compressed-MXFP4 safetensors, not GGUF;
no Unsloth GGUF artifact was verified. Retain every shard of exactly one
variant and save beside the sources. No replacement, requantization or
export-time dense weight expansion is performed.

The text graph follows
[`llama.cpp@98c7da3730c48714ded9bb79cc74da276cebf0a0`](https://github.com/ggml-org/llama.cpp/blob/98c7da3730c48714ded9bb79cc74da276cebf0a0/src/models/kimi-k31.cpp).
KDA layers retain three convolution histories and an FP32 recurrent matrix.
Each DSA layer has growing, cell-aligned `latent` and `index_key` states shaped
`[batch, past, kv_rank + extra_dim]` and `[batch, past, index_dim]`. Initialize
with the actual batch size and supply the full-prefix padding mask.
Rollback or reorder every layer's complete state together. Static caches,
indexer-sharing schedules and alternate indexer types are rejected.

SiTU routing scores the original hidden state; only selected latent experts
execute the three `GroupedMatMul` projections. `DequantizePacked` can still
require full-bank workspace. DSA uses a sparse additive selection mask with
standard attention, not a sparse-attention throughput guarantee. GGUF's
negative KDA decay is consumed directly, without a log/exp round trip.
The two published GGUF mmproj auxiliaries are not mapped; vision uses native
safetensors. BF16 caches retain source precision while recurrence, routing
correction and specified accumulations remain FP32.

Reusable source helpers are in `integrations._original_safetensors` and
`integrations._original_safetensors_weights`; the explicitly pinned decode
adapter is `integrations.compressed_tensors._mxfp4.decode_sglang_mxfp4`.
GGUF interleaved MXFP4 blocks use their own layout adapter, not this native
separate-payload adapter. See [GGUF K3.1](build_from_gguf.md#kimi-k31-pro-text)
for the independently inventoried text variants.

```python
from mobius import build

# Auto-detect architecture and task
pkg = build("meta-llama/Llama-3.2-1B")
pkg.save("output/llama/")

# Build without weights (graph only)
pkg = build("meta-llama/Llama-3.2-1B", load_weights=False)

# Override dtype
pkg = build("meta-llama/Llama-3.2-1B", dtype="f16")

# Custom module class
pkg = build("meta-llama/Llama-3.2-1B", module_class=MyCustomModule)
```

### Qwen4-35B-A3B

The official `qwen4_moe`/`qwen4_moe_text` identities share the verified Qwen4-Exp
decoder implementation, including QSA, DeltaNet, hyper-connections and sharded PLE:

```python
pkg = build(
    "Qwen/Qwen4-35B-A3B",
    revision="849378c8db0d4537b7c6731738147378729d8920",
    execution_provider="onnx-standard",
    text_only=True,
)
pkg.save("output/qwen4")
```

Omit `text_only=True` to export the image pipeline (`decoder`, `vision_encoder`,
`embedding`). Native stacked safetensors experts and split engram tables use the
normal streaming loader. This exports the ordinary HF forward path, not its
unused training MTP parameters. Full-checkpoint runtime/precision qualification
is separate from config compatibility and reduced numerical comparisons.
Standard-ONNX image export rejects BF16 because official-weight vision parity
failed; use `dtype="f32"` or `dtype="f16"` for images, or `text_only=True` for BF16.
For original-byte GGUF and its attached MTP block, see
[`build_from_gguf()`](build_from_gguf.md#qwen4-35b-a3b).

The GGUF route preserves fused DeltaNet/HC projections, stacked routed/shared
experts, the combined PLE table and its trailing MTP block as original external
bytes. Observed BF16, Q8_0 and UD variants use existing F32/F16/BF16, Q5_1, Q8_0,
Q4_K/Q5_K/Q6_K and IQ1/IQ2/IQ3/IQ4 codecs; preset names mix codecs. Use the
complete original split set, not standalone MTP or replacement engram assets.
The same revision's `mmproj-F16.gguf` (or BF16/F32) adds images, not video.
The BF16 vision compute restriction also applies to paired GGUF exports,
independently of the mmproj's on-disk weight dtype.

Dynamic state includes position history, DeltaNet recurrence/convolution, PLE
convolution/context and QSA KV/indexer caches. The GGUF's single MTP block is
attached as `package.mtp_head`; its seed is the unmixed HC-wide residual and its
cache is independent of the decoder. Acceptance/rollback remain runtime-owned.
This route requires ONNX opset-29 schemas and runtime kernels; export does not
supply them. Pinned metadata, reduced numerical comparisons and saved package
roundtrips do not qualify full-checkpoint inference or performance.

## Behavior

1. Downloads the HuggingFace config via `transformers.AutoConfig`
2. Detects `model_type` and looks up the module class in the registry
3. Falls back to diffusers pipeline detection if not a transformer model
4. Builds the ONNX graph via `build_from_module()`
5. Downloads and applies weights (if `load_weights=True`)
