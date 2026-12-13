# CLI Reference

Complete reference for the `mobius` command-line interface.

## Usage

```bash
mobius <command> [options]
```

## `mobius build`

Build an ONNX model from a HuggingFace model ID or local config directory.

### Synopsis

```bash
mobius build --model MODEL_ID --output OUTPUT_DIR [options]
mobius build --config CONFIG_PATH --output OUTPUT_DIR [options]
```

The model task is auto-detected from the model type. For example, Whisper
models automatically use `speech-to-text`, standard LLMs use
`text-generation`, and diffusers pipelines are detected and built as
multi-component packages.

### Output Option

| Option | Description |
|--------|-------------|
| `--output OUTPUT_DIR`, `-o OUTPUT_DIR` | Required output directory for the ONNX model files. Created if it doesn't exist. |

### Source Options (mutually exclusive)

| Option | Description |
|--------|-------------|
| `--model MODEL_ID` | HuggingFace model identifier (e.g. `meta-llama/Llama-3-8B`). Downloads config and weights from the Hub. |
| `--config CONFIG_PATH` | Path to a local model directory containing `config.json`. Safetensors weights are also required unless `--no-weights` is provided; use `--no-weights` to build from a config-only directory. Alternative to `--model`. |

### Execution Provider (`--ep`)

```
--ep EP, --execution-provider EP
```

Target execution provider for EP-aware optimizations. Default: `default`
(portable ONNX with no vendor-specific fusions).

EP-aware building drives the **entire** build pipeline — graph construction,
operator fusion, dead input removal, and KV cache sizing are all tailored
for the target EP. This is the recommended way to optimize for a specific
runtime or hardware target.

#### Available Execution Providers

| EP | Typical dtype | Description |
|----|---------------|-------------|
| `default` | any | Portable ONNX — no EP-specific vendor fusions (e.g. no GQA/PackQKV). Standard fusions are emitted as model local functions. |
| `cpu` | `f32` | ORT CPU inference — GQA fusion for FP32. |
| `cuda` | `f16` or `bf16` | NVIDIA GPU — GQA fusion, SkipNorm, PackQKV. |
| `dml` | `f16` | DirectML (Windows GPU) — GQA without fused RoPE. |
| `trt-rtx` | `f16` or `bf16` | NVIDIA TensorRT-RTX — GQA, no SkipLayerNorm. |
| `webgpu` | `f16` or `f32` | Browser / WebAssembly — Shape ops replaced with portable alternatives. |
| `onnx-standard` | any | Strict ONNX standard — zero custom-domain ops; safe for any conformant ONNX runtime. |

Run `mobius list eps` to see all registered execution providers and their
capabilities.

#### Examples

```bash
# Default (portable ONNX with standard fusions as model local functions)
mobius build --model meta-llama/Llama-3.2-1B --output output/

# CPU (GQA fusion for f32)
mobius build --model meta-llama/Llama-3.2-1B --output output/ --ep cpu

# CUDA GPU (GQA, SkipNorm, PackQKV fusions for f16/bf16)
mobius build --model meta-llama/Llama-3.2-1B --output output/ --ep cuda --dtype f16

# DirectML (GQA without fused RoPE)
mobius build --model meta-llama/Llama-3.2-1B --output output/ --ep dml --dtype f16

# TensorRT-RTX (GQA, no SkipLayerNorm)
mobius build --model meta-llama/Llama-3.2-1B --output output/ --ep trt-rtx --dtype f16

# WebGPU
mobius build --model meta-llama/Llama-3.2-1B --output output/ --ep webgpu --dtype f16

# Strict ONNX standard (zero custom ops)
mobius build --model meta-llama/Llama-3.2-1B --output output/ --ep onnx-standard
```

#### Standard Qwen3.8-27B VLM packaging versus runtime selection

The full VLM supports the ordinary build route and the existing ORT-GenAI
metadata route. Both retain `decoder/model.onnx`, `vision_encoder/model.onnx`,
and `embedding/model.onnx` when built with `--ep onnx-standard`:

```bash
mobius build --config /absolute/local-qwen-checkpoint --output /absolute/standard-vlm \
  --ep onnx-standard --dtype f16
mobius build --config /absolute/local-qwen-checkpoint --output /absolute/standard-genai \
  --ep onnx-standard --dtype f16 --runtime ort-genai
```

`--ep` controls **graph construction**, not independent runtime selection.
There is no new runtime-EP CLI flag. Prepare CUDA **runtime metadata** for all
three already-standard graphs using the qualification overlay example (or
`write_ort_genai_config(pkg, directory, ep="cuda")`, without saving/rebuilding
graphs). Then select CUDA at execution:

```python
import onnxruntime_genai as og

config = og.Config("/absolute/cuda-runtime-overlay")
config.clear_providers()
config.append_provider("CUDAExecutionProvider")
model = og.Model(config)
```

In the qualified GenAI `0.16.0-dev` build, explicit CPU vision/embedding session
options do not follow the execution provider override. Mixing those CPU sessions
with CUDA decoder/device buffers segfaulted during native prefill; in-memory
`Config.overlay()` provider patches did not resolve it. Matching per-component
CUDA metadata passed. This is why the example prepares CUDA session metadata
while retaining the exact standard graphs. Do not change build-time `--ep` to
`cuda` to obtain this runtime-only configuration.

Standard dynamic KV caches require `past_present_share_buffer=false`; CUDA
graph capture remains off. Hybrid cache slots retain global indices and
independent FP16 convolution/FP32 recurrent types. Successful packaging does
not prove a particular native GenAI build can execute those states.

Qwen processor metadata now preserves RGB from `DecodeImage` through ordinary
`Normalize`; `PatchImage` owns patch packing. Regenerate processor metadata to
remove the former channel-swap flag from existing configurations, without
changing graphs or weights. The residual real-image resize difference is not
qualified as bitwise pixel parity.

For an existing large artifact, do **not** rebuild or save the weights to add
metadata. Use `examples/qwen38_standard_genai.py` to reconstruct a lazy package
and create a symlink overlay. See
[Qwen3.8 qualification](design/qwen38-27b-standard-onnx.md#native-ort-genai-bounded-qualification)
for the executed bounded evidence and opt-in probe. No CPU/DML, performance,
numerical-parity, video, serving, or graph-capture guarantee is implied.

### Optimization Rules (`--optimize`)

```
--optimize [RULES]
```

Apply rewrite rules after building. Use without a value to apply all
available rules, or specify a comma-separated list of rule names.

**Use `--optimize` only** for manual, targeted rewrite rule application.
Rules are applied post-hoc and do not affect graph construction. This is
useful for experimentation or when `--ep` doesn't cover a specific
optimization.

#### Available Rules

| Rule | Description |
|------|-------------|
| `group_query_attention` | Fuse multi-head attention into GroupQueryAttention. |
| `packed_attention` | Pack Q/K/V projections into a single MatMul. |
| `skip_norm` | Fuse skip connections with normalization. |
| `skip_layer_norm` | Fuse skip connections with LayerNorm. |
| `bias_gelu` | Fuse bias addition with GELU activation. |

#### Examples

```bash
# Apply specific rules
mobius build --model meta-llama/Llama-3.2-1B --output output/ \
    --optimize=group_query_attention,skip_norm

# Apply all available rules
mobius build --model meta-llama/Llama-3.2-1B --output output/ --optimize

# Combine EP-aware building with additional post-hoc rules
mobius build --model meta-llama/Llama-3.2-1B --output output/ \
    --ep cuda --dtype f16 --optimize=bias_gelu
```

### `--ep` vs `--optimize`: When to Use Which

**Prefer `--ep`** for production builds. It affects both graph construction
and optimization (EP-aware KV cache sizing, dead input removal, operator
fusion), while `--optimize` only applies rewrite rules after the graph is
built.

They can be combined when you need both EP-aware construction and additional
post-hoc rules:

```bash
mobius build --model meta-llama/Llama-3.2-1B --output output/ \
    --ep cuda --dtype f16 --optimize=bias_gelu
```

### ORT GenAI Runtime (`--runtime`)

```
--runtime RUNTIME
```

Generate runtime-specific configuration files after building. Currently
supports `ort-genai`.

When set to `ort-genai`, mobius writes `genai_config.json` and copies
tokenizer files to the output directory:

- With `--model`: tokenizer files are downloaded from HuggingFace.
- With `--config` (local directory): tokenizer files are copied from that
  directory.

For a graph-representable, single-model decoder-only text graph, Mobius emits the
architecture-neutral `model.type: "decoder"` contract.
The graph determines the exact semantic input names, output names, cache templates,
and global cache indices, so dense, MoE, tied-weight, quantized, and unknown
architecture names do not need a runtime registry entry.

Architecture-specific types remain only where the runtime selects different
behavior. `lfm2` uses its legacy convolution-cache implementation. `gpt2` uses the
generic decoder because Mobius exports separate rank-4 key/value caches rather than
the specialized `Gpt_Model` rank-5 combined-cache contract. `phi3`, `phimoe`, and
`phi3small` retain their names only when their config selects
LongRoPE, because the released generator uses those names to recompute caches when
generation crosses the short-context threshold. Ordinary Phi-3-family graphs use
`decoder`. Multimodal, audio, encoder-decoder, special-position-ID,
and split pipeline packages remain outside the generic path and require their
dedicated types and schemas. These exceptions follow the
[v0.15.2 runtime model factory](https://github.com/microsoft/onnxruntime-genai/blob/v0.15.2/src/models/model.cpp#L874-L907),
which selects `Gpt_Model`, `LFM2_Model`, `WhisperModel`, `MarianModel`,
`MultiModalLanguageModel`, and `DecoderOnlyPipelineModel` separately from
`DecoderOnly_Model`; Qwen-VL's special position handling is likewise implemented in
its [dedicated runtime model](https://github.com/microsoft/onnxruntime-genai/blob/v0.15.2/src/models/qwen_vl_model.cpp).
The Phi-3 LongRoPE threshold dispatch is in the released
[`Generator`](https://github.com/microsoft/onnxruntime-genai/blob/v0.15.2/src/generators.cpp).

#### Example

```bash
mobius build --model Qwen/Qwen2.5-0.5B --output output/ \
    --ep cuda --dtype f16 --runtime ort-genai
```

### Build Features (`--features`)

Build-mode toggles are collected under a single cargo-style `--features`
option. Pass a comma-separated list (and/or repeat the flag):

```
--features fp8-kv-cache,static-cache
--features prune-prefill-prefix
--features text-only
```

Available features:

| Feature | Effect |
|---------|--------|
| `static-cache` | Pre-allocate fixed-size KV cache buffers using `TensorScatter` (pair with `--max-seq-len N`). Requires `DecoderLayer` / `MoEDecoderLayer` models. Cannot combine with `--task`. |
| `paged-attention` | Export caller-owned PagedAttention caches for text-only Qwen2/Qwen2.5/Qwen3 dense GQA or supported dense MLA. Cannot combine with `--task` or `static-cache`. |
| `fp8-kv-cache` | Store the `GroupQueryAttention` KV cache as `FLOAT8E4M3FN` (per-tensor E4M3), halving KV-cache memory. Requires a GQA build (e.g. `--ep cuda --dtype f16`) and an ORT runtime with the FP8 KV-cache kernel (SM89+). Pair with `--kv-cache-scale-file` for calibrated scales. |
| `prune-prefill-prefix` | Emit logits shaped `[B, 1, vocab]` by selecting the final token before the LM head. Gemma 4 also prunes its KV-sharing layer suffix and per-layer inputs to reduce prefill compute. |
| `split-prefill-decode` | Experimental: export separate full-prompt and single-token graphs sharing one ONNX external-data file. See the supported models and state contract below. |
| `text-only` | Export the text backbone of a multimodal checkpoint as a standalone decoder-only LLM (see below). |

The legacy boolean flags `--static-cache`, `--fp8-kv-cache`, and
`--text-only` have been removed in favor of `--features`.

```bash
mobius build --model meta-llama/Llama-3.2-1B --output output/ \
    --features static-cache --max-seq-len 2048

mobius build --model Qwen/Qwen2.5-0.5B --output output/ \
    --ep cuda --dtype f16 --features fp8-kv-cache

mobius build --model meta-llama/Llama-3.2-1B --output output/ \
    --features prune-prefill-prefix
```

### Experimental split prefill and decode

```bash
mobius build --model HuggingFaceTB/SmolLM2-135M-Instruct --dtype f32 \
    --features split-prefill-decode --output split-model/
```

The Python equivalents are `mobius.build(..., split_prefill_decode=True)` and
`mobius.build_from_module(..., split_prefill_decode=True)`. The flag defaults to
off. With it on, `ModelPackage.load` discovers `model_prefill` and
`model_decode` through `.mobius-package.json`. The graphs are also directly
loadable by path, without the manifest or caller-supplied initializers:

```text
split-model/
  .mobius-package.json
  model/
    model_prefill.onnx
    model_decode.onnx
    model.onnx.data
```

Use a new destination and treat it as immutable. The initial profile is
`--ep default --dtype f32` for direct ONNX Runtime CPU sessions. It supports
Llama, Qwen2, and Qwen3 with full attention and an ordinary growing KV cache.
Qwen2-MoE and Qwen3-MoE require native packed `QMoE` in every routed layer and
an ORT build with the CPU `QMoE` kernel. Dense expert fallback and the
compressed-tensors streaming route are not supported. This feature does not
support ORT GenAI or onnx-genai packaging, static/paged/FP8 KV, sliding or hybrid
attention, speculative decoding, chunked prefill, beam reorder, or alternate
and sharded external data. The existing combined export remains available.

Call prefill once with `input_ids`, `attention_mask`, and `position_ids`, all
INT64 `[batch, prompt_width]`. A `1` marks a valid token and a `0` marks
padding; each row must have at least one valid token. Prefill returns
`logits[batch, 1, vocab]` at each row's last valid token and
`present.<layer>.key` / `present.<layer>.value` covering the **physical** prompt
width, including padded slots. Position IDs count only valid tokens within a
row; padding positions may be filled with zero.

For decode, pass the token sampled from prefill as `input_ids[batch, 1]` and
bind each named `present.<layer>.<kind>` to `past_key_values.<layer>.<kind>`.
Keep the prompt's padding mask and append a valid column for the new token;
use the count of valid tokens **before** appending as `position_ids[batch, 1]`.
Decode appends one physical cache slot and returns the next logits and updated
state. Repeat with the returned slots, not with the original prompt state.

Identical external ranges share disk bytes. Small constants can stay inline,
and phase-private or differently encoded weights use separate ranges.
Independent ORT sessions can still load or prepack weights separately: sharing
the file does not imply sharing RAM or improving latency.

### Dense Qwen PagedAttention (`--features paged-attention`)

```bash
mobius build --model Qwen/Qwen2.5-0.5B --output output/ \
    --ep cuda --dtype f16 --runtime ort-genai --features paged-attention
```

Qwen2/2.5 and Qwen3 **text-only, standard full-RoPE dense GQA** exports use
`com.microsoft::PagedAttention` v1 with separate K/V pages. The GenAI Engine
config enables `dynamic_batching` (block size 256) with paged KV caches.
CUDA FP16 or WebGPU FP16 is required for the graph; BF16 is disabled pending
full-logit numerical parity validation. The ORT GenAI Engine
export currently requires CUDA because its WebGPU paged-cache allocation is
unsupported. MoE, multimodal, hybrid, sliding-window and MTP variants
are not supported by this dense path. Dense Qwen paged export also cannot be
combined with `fp8-kv-cache` or `prune-prefill-prefix`. Dense MLA models retain
their separate LATENT PagedAttention path.

The packed decoder accepts `input_ids` `[T]` (not padded `[B,S]`) and returns
FP32 logits `[T,vocab]`. The Engine owns `block_table` `[B,max_blocks]`,
`cumulative_sequence_lengths` `[B+1]`, `past_sequence_lengths` `[B]`,
`attention_metadata` `[2]` or `[3]` (INT32), and separate per-layer K/V pools
`[P,256,Hkv,D]` (FP16). The output pages alias those pools. Do not feed
`position_ids`, `attention_mask`, or `slot_mapping`; fused RoPE and cache
slot derivation happen inside the operator. Native `onnx-genai` workflows
cannot schedule this packed ABI; select `--runtime ort-genai`.

The Engine supplies `attention_metadata` as host-side replay bounds
`[max_query_length, max_kv_length, optional max_kv_len_lower_bound]`.
The first two values must be at least the corresponding maximum query and KV
lengths across all sequences in every graph-capture replay; the optional third
must not exceed the maximum per-sequence KV length on any replay. Context
length cannot exceed the exported RoPE table capacity (`max_position_embeddings`).

### Static Cache (`--features static-cache`)

```
--features static-cache
--max-seq-len N
```

Pre-allocate fixed-size KV cache buffers using TensorScatter. Useful when
the maximum sequence length is known up front.

- `--features static-cache` enables static cache mode. Requires models using
  `DecoderLayer` or `MoEDecoderLayer`.
- `--max-seq-len N` sets the maximum sequence length for static cache
  buffers. Only valid with static cache. Defaults to
  `max_position_embeddings` from the model config.

Cannot be combined with `--task`.

#### Example

```bash
mobius build --model meta-llama/Llama-3.2-1B --output output/ \
    --features static-cache

# With explicit max sequence length
mobius build --model meta-llama/Llama-3.2-1B --output output/ \
    --features static-cache --max-seq-len 2048
```

### Release Builds (`--release`)

```
--release
```

Reduce saved model size by removing build-time debug and provenance
metadata immediately before serialization. This includes source module paths,
class hierarchies, name scopes, originating rewrite rules, and
symbolic-shape-inference internals. Functional metadata whose keys begin with
`mobius.` is preserved.

`--release` applies to both `mobius build` and `mobius build-gguf`. It changes
metadata only, not the graph structure, weights, or inference behavior. Leave
it off when the build-time provenance would help inspect or debug the graph.

```bash
# Release export from a HuggingFace model
mobius build --model meta-llama/Llama-3.2-1B --output output/ --release

# Release export from GGUF
mobius build-gguf model.gguf --output output/ --release
```

### Other Flags

| Option | Description |
|--------|-------------|
| `--task TASK` | Model task (auto-detected if not specified). Use `mobius list tasks` to see available tasks. |
| `--dtype DTYPE` | Target dtype for model weights: `f16`, `bf16`, `f32` (also accepts `float16`, `bfloat16`, `float32`). If omitted, the dtype is auto-detected from the HuggingFace config (`torch_dtype`); provide `--dtype` to override it. Weights are cast at save time. |
| `--revision REVISION` | Immutable HuggingFace revision used consistently for config, weights, tokenizer, processor, and runtime metadata artifacts. |
| `--no-weights` | Export graph structure only, without weight data. Useful for inspection or testing. |
| `--external-data FORMAT` | External data format: `onnx` (default) or `safetensors`. |
| `--max-shard-size SIZE` | Maximum shard size for safetensors external data (e.g. `5GB`). Only used with `--external-data safetensors`. |
| `--release` | Strip build-time debug and provenance metadata before saving while preserving functional `mobius.` metadata. |
| `--trust-remote-code` | Trust remote code when loading the HuggingFace model config. |
| `--component NAME` | Build only one component from a diffusers pipeline (e.g. `--component vae_decoder`). |
| `--kv-cache-scale-file PATH` | Optional JSON file of calibrated per-layer FP8 KV-cache scales (onnxruntime-genai format). Only used with the `fp8-kv-cache` feature; without it all layers use a unit scale of 1.0. |

#### Text-only example

```bash
# Export gemma-4-12B's text backbone as a GQA decoder-only LLM
mobius build --model google/gemma-4-12B --output output/ \
    --features text-only --ep cuda --dtype f16
```

For a full ORT-GenAI text-only package (with `genai_config.json`), use
`auto_export(..., text_only=True)` — see
`examples/gemma4_12b_text_ort_genai.py`.

Dense Qwen3.5-family composites, including `Qwen/Qwen3.8-27B`, also support
`--features text-only`. Use `--ep onnx-standard` for standard-operator export.
Omit `--features text-only` to retain the complete vision/embedding/hybrid
decoder package. Both forms retain all hybrid decoder layers. The vision
graph accepts processor FLOAT32 pixels and casts internally to model dtype.
The split embedding graph's `image_features` input carries both image and
video features in flattened batch/token placeholder order; its feature
indices do not restart per batch row.
When the checkpoint declares `mamba_ssm_dtype="float32"`, FP32 recurrent state
is retained with FP16 weights/activations; without an explicit policy, state
remains model dtype. Qwen3.8-27B evidence covers graph construction, reduced
random-weight text/image/video parity, and a saved/reloaded real-weight
standard-only package. Official FP16 numerical qualification is not yet
passing. See
[Qwen3.8-27B qualification](design/qwen38-27b-standard-onnx.md).

### More Examples

```bash
# Build from a HuggingFace model ID
mobius build --model Qwen/Qwen2.5-0.5B --output output_dir/

# Build without weights (graph skeleton only)
mobius build --model meta-llama/Llama-3.2-1B --output output_dir/ --no-weights

# Build from a local config directory
mobius build --config /path/to/model/ --output output_dir/

# Export with safetensors external data
mobius build --model Qwen/Qwen2.5-0.5B --output output_dir/ \
    --external-data safetensors

# Build encoder-decoder model (produces encoder.onnx + decoder.onnx)
mobius build --model openai/whisper-tiny --output output_dir/

# Build a diffusers pipeline (auto-detected)
mobius build --model Qwen/Qwen-Image-2512 --output output_dir/

# Build only the VAE decoder from a diffusers pipeline
mobius build --model Qwen/Qwen-Image-2512 --output output_dir/ \
    --component vae_decoder

# Override task explicitly
mobius build --model google/gemma-3-4b-pt --output output_dir/ \
    --task vision-language

# Build for ORT GenAI runtime
mobius build --model Qwen/Qwen2.5-0.5B --output output_dir/ \
    --ep cuda --dtype f16 --runtime ort-genai
```

---

## `mobius build-gguf`

Build an ONNX model from a GGUF file (e.g. from llama.cpp). This is an explicit
opt-in import path; `mobius build` does not auto-discover or select GGUF files.
Quantized target storage is used by default where supported. Native blocks may
remain byte-identical and affine repacks may be numerically exact, but mixed
source qtypes can be lossily dequantized/requantized to a common packed target.
Mobius emits one aggregate warning and writes `quantization_report.json`; this
mode does not guarantee source-preset fidelity.

> **Note**: Requires the optional `gguf` package: `pip install mobius-onnx[gguf]`

### Synopsis

```bash
mobius build-gguf GGUF_PATH --output OUTPUT_DIR [options]
```

### Arguments

| Argument | Description |
|----------|-------------|
| `GGUF_PATH` | Local `.gguf` path or exact `owner/repo:filename.gguf` Hub reference. Hub preflight range-reads only that filename, resolves the requested ref to an immutable commit, and downloads that exact revision; repository-level metadata is never used. |

### Options

| Option | Description |
|--------|-------------|
| `--output OUTPUT_DIR`, `-o OUTPUT_DIR` | Required output directory for the ONNX model. |
| `--max-shard-size SIZE` | Maximum external-data shard size (e.g. `5GB`). |
| `--dequantize` | Explicitly dequantize all mapped GGUF weights to float storage and report no quantized-storage claim. |
| `--dtype DTYPE` | Target dtype for model weights: `f16`, `bf16`, `f32`. |
| `--external-data FORMAT` | External data format: `onnx` (default) or `safetensors`. |
| `--ep EP` | Target execution provider for EP-aware optimization. |
| `--runtime RUNTIME` | Request `onnx-genai` or `ort-genai` metadata. Exact architecture, tokenizer, runtime, and final-package evidence marks the output validated. Downstream runtime, version, registry, or executor gaps preserve the model with an explicit unvalidated report; intrinsic graph, tensor, source-identity, and storage failures still fail closed. |
| `--runtime-version VERSION` | Selected runtime version. An exact evidence match marks the package validated; other versions are exported with runtime status unvalidated rather than inferred compatible. |
| `--mmproj PATH` | Exact companion `clip` GGUF. Pairing validates source identity, target architecture, modality, tensor closure, and dimensions before graph construction. |
| `--target-config PATH` | Exact target config directory for `dflash`/`eagle3`; requires the adjacent complete `tokenizer.json` and emits a target-binding draft manifest. |
| `--target-gguf PATH` | Exact target GGUF for a `dflash`/`eagle3` pair; emits target/draft graphs, cache namespaces, required shared-weight bridges, and `runtime_unvalidated` manifest/status metadata. |
| `--release` | Strip build-time debug and provenance metadata before saving while preserving functional `mobius.*` metadata. |
| `--static-cache` | Build a fixed-width cache where supported. |
| `--max-seq-len N` | Set the fixed cache length; requires `--static-cache`. |

### Examples

```bash
# Basic GGUF conversion (quantized target storage where supported)
mobius build-gguf model.gguf --output output/

# Explicitly dequantize all weights
mobius build-gguf model.gguf --output output-float/ --dequantize

# Convert with specific dtype
mobius build-gguf model.gguf --output output/ --dtype f16
```

F32-, F16-, and BF16-only files build normally as float models because they
contain no quantization to convert. Supported decoder-backed qtypes such as
Q5_K are explicitly dequantized and requantized to a packed target such as INT4
affine block-32, with their lossy disposition recorded in the report. Unknown
qtypes, missing dequantizers, and mapped tensors whose disposition cannot be
determined still fail closed before payload conversion.

Storage and compute are separate report fields. Packed MatMulNBits initializers
may use a native custom op or the portable inline fallback
(`BitShift`/`BitwiseAnd`, `DequantizeLinear`, float `MatMul`). The fallback does
not convert packed initializers to dense float storage or promise an ORT kernel.

Encoder-only BERT and ModernBERT GGUF backbones auto-select
`feature-extraction` and output `last_hidden_state`; they do not produce logits
or cache tensors. Static cache, generative task overrides, pooled/reranker
metadata, classifier tensors, and unsupported ModernBERT sliding-window variants
are rejected explicitly.
Quantized encoder linear weights use `MatMulNBits`, but quantized token
embeddings dequantize because these graphs do not yet implement
`GatherBlockQuantized`. BERT and ModernBERT GQA metadata are rejected; BERT
quantized fused QKV is also rejected, while float fused QKV is split losslessly.

Complete local and Hub GGUF split sets are assembled as one logical model after
validating shard counts, filenames, declared identity metadata, tensor ownership,
and bounds. Missing, duplicate, or structurally inconsistent shards are rejected
before graph construction. Manifest-backed Hub sets also verify revision-pinned
sizes and SHA-256 hashes. MTP-free `nemotron_h_moe` backbones are supported with
exact hybrid scheduling and routed/shared/latent expert semantics; quantized
sources require `--dequantize`. Files with the released combined attention+MoE
MTP sidecar fail before graph construction, and ORT GenAI packaging remains
deferred. See the
[GGUF capability and evidence catalog](gguf-capability-catalog.md).

Runtime packaging materializes a tokenizer only when its source can be represented
faithfully; opaque processors remain explicit validation warnings and do not block
graph/config/package export. Intrinsic graph, tensor, source-identity, and storage
errors still fail before durable output. Multimodal packages use `decoder`,
`vision_encoder`, optional `audio_encoder`, and `embedding`. MTP exports persist the
target and sidecar in separate manifest-selected namespaces and emit exact external
cache bindings plus `runtime_unvalidated` metadata.

---

## `mobius list`

List supported models, tasks, dtypes, or execution providers.

### Synopsis

```bash
mobius list {models,tasks,dtypes,eps}
```

### Resources

| Resource | Description |
|----------|-------------|
| `models` | All supported model architectures with their default task and category. |
| `tasks` | Available task types (e.g. `text-generation`, `vision-language`). |
| `dtypes` | Supported dtype options with aliases. |
| `eps` | Registered execution providers with capabilities. |

### Examples

```bash
# List all 130+ supported model architectures
mobius list models

# List all available tasks
mobius list tasks

# List available dtype options
mobius list dtypes

# List execution providers and their capabilities
mobius list eps
```

---

## `mobius info`

Show information about a model without building it. Displays model type,
task, module class, and key config fields.

### Synopsis

```bash
mobius info MODEL_ID [--trust-remote-code]
```

### Arguments

| Argument | Description |
|----------|-------------|
| `MODEL_ID` | HuggingFace model ID to inspect. |

### Options

| Option | Description |
|--------|-------------|
| `--trust-remote-code` | Trust remote code when loading the HuggingFace model config. |

### Examples

```bash
# Inspect a transformers model
mobius info meta-llama/Llama-3.2-1B

# Inspect a diffusers pipeline
mobius info Qwen/Qwen-Image-2512
```
