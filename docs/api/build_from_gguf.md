# `build_from_gguf()`

Build an ONNX `ModelPackage` directly from GGUF metadata and tensors without
tracing PyTorch.

Metadata parsing, graph export, tokenizer packaging, and runtime validation have
independent verdicts. See the [GGUF capability and evidence catalog](../gguf-capability-catalog.md).

## Python usage

```python
from mobius import build_from_gguf

package = build_from_gguf("model.gguf")
package.save("output")
```

Quantized target storage is requested by default. Use
`keep_quantized=False` when the output must use float storage.

## Original GGUF external data (opset 29)

Enable `MOBIUS_EXPERIMENTAL_OPSET29=1`, retain `keep_quantized=True`, and select
`execution_provider="onnx-standard"`. Save **beside the original GGUF file(s)**:
The standard export requires the applicable opset-29 schemas, including
`DequantizePacked`, `GroupedMatMul`, and Qwen4's independent-value-head `LinearAttention`.

```bash
MOBIUS_EXPERIMENTAL_OPSET29=1 mobius build-gguf weights/model.gguf \
    --ep onnx-standard --output weights
```

The exporter binds original typed tensors and packed bytes as ONNX external
data, without copying, repacking, or requantizing them. Compatible routed banks
(including qualifying MTP sidecars) feed `DequantizePacked-29` into
`GroupedMatMul-29`. Unfused decoding can materialize the full bank, but only
selected experts are multiplied. Incompatible routes fail rather than eagerly
decoding or repacking. Row-aligned packed embeddings decode only requested rows.

Multi-component and MTP packages share immutable, little-endian GGUF shards.
Keep uniquely named sources in the output directory. `gguf-packed.json` records
source digests, graph files and MTP depth; saves publish atomically and load/save
verify bindings. Transcoding, new sharding, and policy/adapter artifacts are unsupported.

Standalone lossless mmproj supports `janus_pro`:

```python
from mobius.integrations.gguf import build_mmproj_from_gguf

vision = build_mmproj_from_gguf(
    "weights/mmproj.gguf",
    projector_type="janus_pro",
    target_architecture="llama",
    execution_provider="onnx-standard",
)
vision.save("weights")
```

Paired Qwen4 `mmproj=` insertion is supported as described below; other lossless
projectors and paired architectures remain unsupported.
MTP retains its architecture-specific sharing contract, one physical prediction
block and independent dynamic cache; speculative acceptance policy is not included.

See [MoE lowering](../moe-lowering.md) for supported grouped and native routes.
Grouped dispatch uses selected expert IDs and standard `GroupedMatMul`.
Decoding packed weights can still require full-bank workspace.
Flash-Next uses `SwiGLU` in FP32 and rounds FP32 `Swish` back to the model
dtype before reduced-precision multiplication.
Flash-Next uses the merged `LinearAttention-29` value-head ABI (onnx/onnx#8693);
optional recurrence trajectories do not provide whole-model state rollback.
The flag does **not** add runtime kernels. Schema checking and reference execution
do not certify runtime kernels or fusion. See the
[opset-29 survey](../gguf-capability-catalog.md#lossless-opset-29-survey).

Former lossy affine/requantization routes now raise actionable errors when the
flag is off. Exact legacy routes remain available. Explicit `--dequantize` is a
separate float-storage choice, not source-byte preservation.

## Qwen4-35B-A3B

The [pinned Unsloth repository](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3ef64303abd0e81681d257437fc35d1ab0d49519)
uses `qwen4exp` storage. Keep one **complete original split set**, including its engram shard:

```python
import os
os.environ["MOBIUS_EXPERIMENTAL_OPSET29"] = "1"
from mobius import build_from_gguf
package = build_from_gguf(
    "weights/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
    execution_provider="onnx-standard",
)
package.save("weights")
```

Original bytes and the attached `package.mtp_head` are preserved. Images are
supported; video, standalone MTP and replacement engram imports are not.
PLE uses the model's `qwen4exp.ple.eos_token_id` to reset its token history;
the tokenizer can use a different generation stop token.
See [Qwen4 contracts and official safetensors usage](build.md#qwen4-35b-a3b)
for state/precision limitations. Full-checkpoint runtime inference is not qualified.

## Kimi K3.1 Pro text

`kimi-k31` is a distinct DSA architecture, not an alias for K3. Use the original-byte
opset-29 path above and `execution_provider="onnx-standard"`. Omitted `dtype`
selects **BF16**; explicit `dtype="f32"` is retained.
Retain every shard of exactly one variant together and save beside those sources.
No replacement, requantization, or export-time dense weight expansion is performed.

The bounded source inventory is
[`KarLexAI/Kimi-K3.1-Pro-GGUF@0f362b9a0f7072f21571972189142a9ad219811b`](https://huggingface.co/KarLexAI/Kimi-K3.1-Pro-GGUF/tree/0f362b9a0f7072f21571972189142a9ad219811b):

| Variant | Original text shards | Observed tensor codecs |
|---|---:|---|
| KLX-IQ1_S | 14 | IQ1_S, IQ2_XXS, Q6_K, Q8_0, F32, BF16 |
| KLX-IQ1_M | 15 | IQ1_S, IQ2_XXS, IQ2_S, IQ2_XS, Q5_K, Q6_K, Q8_0, F32, BF16 |
| KLX-IQ2_XXS | 17 | IQ1_S, IQ2_XXS, IQ2_S, IQ2_XS, Q2_K, Q5_K, Q6_K, Q8_0, F32, BF16 |

Each split set has 2,693 tensors. The variant label is not a tensor codec:
the IQ1_M-labeled set contains no IQ1_M-coded tensors. Official
`moonshotai/Kimi-K3.1-Pro@80aff651e9b2d2f5b9f70f92a0a7a77054418e16` and
`unsloth/Kimi-K3.1-Pro@ceb6b52cd3286b9cf2dce27042e6f8b34ae1bce9`
contain native compressed-MXFP4 safetensors, not GGUF. No Unsloth GGUF artifact
was verified. The [native MXFP4, vision, and released DSpark paths](build.md#kimi-k31-pro)
use the original safetensors instead.

The graph follows
[`llama.cpp@98c7da3730c48714ded9bb79cc74da276cebf0a0`](https://github.com/ggml-org/llama.cpp/blob/98c7da3730c48714ded9bb79cc74da276cebf0a0/src/models/kimi-k31.cpp).
KDA layers retain three convolution histories and an f32 recurrent matrix.
Each DSA layer instead has growing, cell-aligned `latent` and `index_key` states
with shapes `[batch, past, kv_rank + extra_dim]` and `[batch, past, index_dim]`.
Initialize these with the actual batch size; provide the full-prefix padding mask.
Rollback or reorder every layer's entire state together. Static caches,
indexer-sharing schedules and alternate indexer types are rejected.

SiTU routing scores the original hidden state; only selected latent experts
execute the three `GroupedMatMul` projections. `DequantizePacked` can still
require full-bank workspace at runtime. DSA uses a sparse additive selection
mask with standard attention; this is not a sparse-attention throughput claim.
GGUF's negative KDA decay is consumed directly, without a log/exp round trip.

This GGUF route remains a **text graph** contract; the two published GGUF
mmproj auxiliaries are not mapped. Native safetensors supply the dedicated
MoonViT3d pipeline. `output_layer_indices=[76, 80, 84, 88, 92]` also exports
the target's pre-normalization next-consumer mixtures and shared `embedding` /
`lm_head` bridges for the released native DSpark drafter. Rejected verification
suffixes require replay from the saved complete target state, not truncation
of a recurrent matrix. A generic ORT GenAI adapter is not supplied. Reduced source-layout and
prefill/decode/state regressions do not establish full-checkpoint parity,
generation quality, native SGLang quantized-index-cache equivalence, or runtime
kernel availability. f16 computation is rejected. BF16 cache tensors retain
source precision; recurrence, router correction, and specified accumulations
remain FP32.

## Signature

```python
def build_from_gguf(
    gguf_path: str | Path,
    *,
    task: str | ModelTask | None = None,
    dtype: str | None = None,
    keep_quantized: bool = True,
    execution_provider: str = "default",
    mmproj: str | Path | None = None,
    image_token_id: int | None = None,
    static_cache: bool = False,
    max_seq_len: int | None = None,
    reuse_gguf_weights: bool = False,
    target_config: str | Path | Mapping[str, object] | None = None,
    output_layer_indices: Sequence[int] | None = None,
) -> ModelPackage:
```

| Parameter | Description |
|---|---|
| `gguf_path` | GGUF model path. |
| `task` | Optional task override; otherwise selected from GGUF architecture metadata. |
| `dtype` | Target float dtype, such as `"f32"`, `"f16"`, or `"bf16"`. |
| `keep_quantized` | Request supported exact legacy packed storage; with the opset-29 flag, retain original GGUF external payloads. Unsupported routes fail rather than requantize. |
| `execution_provider` | Target EP for EP-aware graph optimization; `"default"` emits portable ONNX. |
| `mmproj` | Companion projector GGUF for a registry-evidenced multimodal route. |
| `image_token_id` | Processor-owned image placeholder ID for an `mmproj` package. |
| `static_cache`, `max_seq_len` | Request a fixed-width KV cache and optionally set its length. |
| `reuse_gguf_weights` | Reuse compatible source tensor byte ranges in the saved package. |
| `target_config` | Exact target configuration for a supported speculative draft model. |
| `output_layer_indices` | Optional hidden-layer outputs to expose. |

## CLI usage

```text
mobius build-gguf GGUF_PATH --output OUTPUT_DIR [options]
```

```bash
# Quantized target storage where supported
mobius build-gguf model.gguf --output output/

# Explicit float storage
mobius build-gguf model.gguf --output output-float/ --dequantize
```

Key options:

| Option | Purpose |
|---|---|
| `--dequantize` | Store all mapped weights as float instead of requesting quantized target storage. |
| `--dtype {bf16,f16,f32}` | Set the target float dtype. |
| `--ep EP`, `--execution-provider EP` | Select EP-aware optimization; use `mobius list eps` for available values. |
| `--mmproj PATH`, `--image-token-id ID` | Build an evidenced multimodal package with a companion projector. |
| `--runtime {ort-genai,onnx-genai}` | Request runtime-specific metadata and tokenizer packaging. |
| `--runtime-version VERSION` | Record the selected runtime version for exact evidence matching. |
| `--static-cache`, `--max-seq-len N` | Build a fixed-width cache; `--max-seq-len` requires `--static-cache`. |
| `--target-gguf PATH`, `--target-config PATH` | Build a supported DFlash/EAGLE3 target-draft pair. |
| `--reuse-gguf-weights` | Reuse compatible source tensor byte ranges directly from the GGUF; converted weights are written to `model.onnx.data`. |
| `--external-data {onnx,safetensors}`, `--max-shard-size SIZE` | Select and size external weight storage. |
| `--release` | Strip build-only debug and provenance metadata. |

See the [CLI reference](../cli_reference.md) for all options.

## Output and status behavior

The Python API returns a `ModelPackage`; the CLI saves it to `--output`. Saved GGUF
packages record conversion fidelity in `quantization_report.json`. Runtime packaging
also records component dispositions in `export_report.json` and compatibility status
in `runtime_compatibility.json`.

`export_status` describes whether requested package components were emitted.
`runtime_validation_status` independently reports whether the exact artifact,
tokenizer, runtime version, and final package bytes match structured evidence.
`unvalidated` is not a claim that the graph is invalid.

## Fail-closed outcomes

- Unsupported architecture semantics, tensor mappings, malformed or corrupt input,
  and source-identity mismatches fail before durable output.
- A quantized tensor without a supported import route fails instead of silently
  becoming float; use `--dequantize` or `keep_quantized=False` when appropriate.
- An authoritative tokenizer blocker preserves a valid model export, emits a
  structured warning, omits unverified tokenizer assets, and records a partial
  component disposition in `export_report.json`.
- Missing exact runtime evidence preserves an accurate model package with
  `runtime_validation_status: unvalidated`; it does not upgrade the package to a
  validated runtime claim.

In the generated catalog, `SUPPORTED` means the named capability is implemented and
mechanically tested, `DEFERRED` means it is intentionally unavailable pending the
stated work, and `REJECTED` means the input or route is invalid by policy.
