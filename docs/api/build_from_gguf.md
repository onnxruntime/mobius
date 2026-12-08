# `build_from_gguf()`

Build an ONNX `ModelPackage` directly from GGUF metadata and tensors without
tracing PyTorch.

GGUF support is capability-specific: metadata parsing, tensor mapping, graph
construction, quantized storage, tokenizer materialization, and runtime validation
have independent verdicts. A successful graph import does not by itself mean that
runtime packaging is validated. See the
[GGUF capability and evidence catalog](../gguf-capability-catalog.md) for exhaustive,
generated verdicts and immutable evidence.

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
Most architectures do not require installed opset-29 schemas for construction;
Qwen4's native grouped experts do. Checking and reference execution also require
ONNX with `DequantizePacked-29`, `GroupedMatMul-29` and, for recurrent models,
the independent-value-head `LinearAttention-29` schema.

```bash
MOBIUS_EXPERIMENTAL_OPSET29=1 mobius build-gguf weights/model.gguf \
    --ep onnx-standard --output weights
```

The experimental path keeps original typed tensors and packed payloads as ONNX
external-data ranges in those files. It emits `DequantizePacked` and standard
layout operations, with `GroupedMatMul` for ordinary routed experts. It does not
repack, requantize, copy payloads into a new blob, or materialize a dense vocabulary
at export time. Row-aligned packed embeddings decode only requested rows.

Multi-component and MTP packages share immutable, little-endian GGUF shards.
Keep uniquely named sources in the output directory; load/save verifies their
digests and bindings. Multi-component saves publish atomically through
`gguf-packed.json`. Transcoding, new weight sharding, and included policy/adapter
artifacts are unsupported.
The manifest records source filenames, sizes and hashes for integrity, plus each
component's graph file and MTP depth for loading.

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

Grouped dispatch covers ordinary/shared MLP experts, LFM2MoE and Flash-Next,
not every specialized MoE. It uses standard `TopK` and `GroupedMatMul`;
Flash-Next retains FP32 SiLU math in standard `Swish` before casting back to
the model dtype. Decoding packed weights can still require full-bank workspace.
Flash-Next uses the merged `LinearAttention-29` value-head ABI (onnx/onnx#8693);
optional recurrence trajectories do not provide whole-model state rollback.
The flag does **not** add runtime kernels: successful schema checking or ONNX
reference execution does not certify deployment in ONNX Runtime or any specific
EP. See the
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
    allow_dense_moe: bool | None = None,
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
| `allow_dense_moe` | Obsolete. `True` raises `SparseMoEExportError`. |

| `reuse_gguf_weights` | Reuse compatible source tensor byte ranges in the saved package. |
| `target_config` | Exact target configuration for a supported speculative draft model. |

Packed routed MoE banks require `keep_quantized=True`, experimental opset 29,
and `execution_provider="onnx-standard"`. For compatible codecs and layouts,
including qualifying MTP sidecars, the exporter binds original GGUF byte
ranges to `DequantizePacked-29` feeding `GroupedMatMul-29` with selected
expert IDs. Without backend fusion, the decoder may materialize the full
bank, but the matmul does not compute unselected experts. Incompatible
routes are rejected rather than eagerly decoded or repacked. Floating
source banks can also use qualified native MoE. These restrictions do not
apply to non-routed or shared-expert weights.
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

See the [complete CLI reference](../cli_reference.md) for all options and
compatibility constraints.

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
