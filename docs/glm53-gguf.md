# GLM-5.3 GGUF import

GLM-5.3 supports original-byte GGUF export through experimental ONNX opset 29.
Weights remain external ranges into the original shards: no repacking,
requantization, or dense replacement checkpoint is produced. Routed experts use
selected-expert `GroupedMatMul`; DSA gathers selected keys before attention and
retains causal and padding masks.

Compute and target/NextN caches default to **BF16** for GLM-DSA, independently of
GGUF storage codecs. Router projections, correction biases, routing probabilities,
normalization reductions, and attention reductions/softmax retain FP32 precision.
The graph preserves BF16 attention boundaries and per-contribution expert
rounding in upstream expert-ID order. Casts execute in the graph; original weight
bytes are unchanged. Explicit `dtype="f32"` remains available for reference/debug
exports, and explicit dtype requests override the architecture default. The
HuggingFace config path likewise defaults to BF16 only when no dtype is specified.

```python
from mobius import build_from_gguf
from mobius._flags import override_flags

# Keep the complete split set together and save beside the original shards.
with override_flags(experimental_opset29=True):
    package = build_from_gguf(
        r"C:\models\GLM-5.3\GLM-5.3-UD-IQ1_S-00001-of-00006.gguf",
        execution_provider="onnx-standard",
    )
    package.save(r"C:\models\GLM-5.3")
```

Saving hashes the original sources and validates their identity; allow disk I/O
proportional to the checkpoint. Do not modify or rename shards after export.
Every shard, including a metadata-only primary, remains a hashed package source.
The GGUF route is distinct from exporting the official FP8 safetensors.

## Pinned artifacts

The official `zai-org/GLM-5.3` config at
`ba32f8c19c8738e2c57c71798c601d477a7bf844` has the same architecture fields as
`zai-org/GLM-5.2@cf457fa734ab149ffef225f80893eb38c6ff5cdc`: only
`transformers_version` and the FP8 `quantization_config` differ. This is a
config comparison, not an assumption that all weight formats are interchangeable.

The complete `unsloth/GLM-5.3-GGUF` revision
`346b3591c7f28d1a23716f97a065ecf12ec14771` contains 140 shards:

| Variant | Shards |
|---|---:|
| BF16 | 33 |
| Q8_0 | 17 |
| UD-IQ1_M | 6 |
| UD-IQ1_S | 6 |
| UD-IQ2_M | 6 |
| UD-IQ3_XXS | 7 |
| UD-IQ4_XS | 9 |
| UD-Q2_K_XL | 7 |
| UD-Q3_K_XL | 9 |
| UD-Q4_K_XL | 11 |
| UD-Q5_K_XL | 13 |
| UD-Q6_K_XL | 16 |

Each split set has the same 1,809-tensor topology, including the appended NextN
block. Dynamic variants have a metadata-only first shard. The observed mixed
storage types are F32, BF16, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M,
IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, and IQ4_XS. Auxiliary files are
`.gitattributes`, `LICENSE`, `README.md`, and `imatrix_unsloth.gguf_file`; the
importance matrix is not an inference input.

The [compressed header inventory](../tests/data/glm53_gguf_headers.json.xz)
records every shard's metadata, tensor shapes/types, bounded prefix hash, and
source revision. [Real codec blocks](../tests/data/glm53_real_blocks.json) record
exact source offsets and hashes. These are bounded range downloads, not full
checkpoint hashes.

## NextN and cache contracts

The trunk has 78 layers with full/shared DSA indexing. Published shared layers
also contain unused indexer weights; their shapes and complete tensor families
are still checked. The appended block is **dense MLA**, not DSA, following
[`glm-dsa.cpp::graph_mtp`](https://github.com/ggml-org/llama.cpp/blob/8d9af256337d1a501250f9bbf4c0859a654bddd6/src/models/glm-dsa.cpp).
Its unused indexer weights are validated but not executed.

The importer produces `package.mtp_head` separately:

- The trunk exposes post-final-norm `mtp_seed` and requested pre-final-norm
  layer captures.
- The head consumes shared-table `inputs_embeds`, `hidden_states`, masks,
  positions, and its own expanded K/V cache. It normalizes embedding and seed,
  concatenates embedding first, projects, and runs dense MLA plus routed/shared
  experts.
- `mtp_hidden` is post-head-norm: apply the shared target LM head for logits,
  and reuse this hidden state for the next draft step. The head's K/V cache is
  independent of the trunk's packed DSA/indexer cache.

No weights are absorbed offline. Expanded K/V is a declared, mathematically
equivalent cache ABI, not llama.cpp's absorbed latent-cache ABI. This component
interface does not implement a speculative-decoding engine.

## Qualification boundary

Evidence covers all actual shard headers, exact-byte codec decoding, public
mixed-codec reduced exports for all 12 variants, and saved-package reload and
ONNX checking. A reduced F32 model compares padded batched prefill and cached
decode against Transformers `GlmMoeDsaForCausalLM` in explicit F32 and default
BF16 (with rounded weights/activations and FP32 routing); an independent transcription
of the pinned NextN graph checks the head, cache reuse, and feedback. These
checks do not establish full-checkpoint quantized numerical parity.

Full-checkpoint L4/L5 generation, production dtype/EP qualification, performance,
tokenizer/end-to-end runtime qualification, and downstream Olive/runtime probes
are not claimed: downloading or executing the full model exceeds the bounded
artifact budget. Requantizing it with Olive is not part of this original-byte
route.
