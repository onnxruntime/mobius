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
