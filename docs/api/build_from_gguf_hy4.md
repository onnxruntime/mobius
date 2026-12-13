# Final Tencent Hy4: original-byte GGUF and DFly2

The final [`tencent/Hy4`](https://huggingface.co/tencent/Hy4/tree/d5189e504c89ca3bcf58a2d1b58e5a9f2ecdbe3d)
is not preview/flash. No public Unsloth final-Hy4 artifact was found in the
publisher inventory. The verified fallback is the official model card's
[`AngelSlim/Hy4-GGUF`](https://huggingface.co/AngelSlim/Hy4-GGUF/tree/3ab6319e385d482075b5e9eb6e4bc1c3ffede8ec).
Its `Hy4-Q4_K_M.gguF` (case-sensitive) and `Hy4-IQ2.gguf` are monolithic,
2,134-tensor text checkpoints using F32/BF16, Q8_0, Q4_K, Q6_K and IQ2_XS.
The native-layout importer is publisher-independent.

```python
import os
os.environ["MOBIUS_EXPERIMENTAL_OPSET29"] = "1"
from mobius import build_from_gguf

package = build_from_gguf(
    "weights/Hy4-Q4_K_M.gguF", execution_provider="onnx-standard"
)
package.save("weights")  # Save beside the unchanged original GGUF.
```

**BF16 is the default compute dtype**; `dtype="f32"` requests float32.
Original typed/quantized storage remains unchanged. Routing, indexer reductions,
iHC, sinks and the LM head retain upstream FP32 precision. Selected experts use
`GroupedMatMul-29`, never dense all-expert evaluation. Packed expert decoding can
still need full-bank workspace. Gated DSA uses standard score/mask operations,
not a specialized sparse attention kernel.

## Text and reusable target state

Inputs are int64 `input_ids`/`position_ids [batch,sequence]`, binary
`attention_mask [batch,past+sequence]` and per-layer dynamic caches.
`past_key_values.N.key` is `[batch,1,past,kv_rank+index_dim]` on full-indexer
layers, otherwise `[batch,1,past,kv_rank]`; `.value` is the rotated positional
key `[batch,1,past,rope_dim]`, **not** an ordinary value-head cache.
Initialize with zero past length and feed each `present.N.*` back unchanged.
Sparse selections are shared across layers within a call and recomputed on
every call. Logits remain FP32; caches use the compute dtype.
Sources with `rope.dimension_sections` have split-half rotary projection rows;
sources without it retain adjacent-pair rows. Both run without weight conversion
and expose the same split-half rotated-key cache, including for DFly2 reuse.

The `Hy4 reference parity` workflow installs immutable Transformers/opset-29
references and fetches hash-checked AngelSpec CPU methods using
`python scripts/setup_hy4_reference.py <directory>`. Set
`MOBIUS_HY4_ANGELSPEC_SOURCE` to that directory for the local drafter tests.
The dedicated job requires every BF16/F32, typed/quantized, padded/unpadded,
rotary-layout and media/draft matrix case to execute, not skip.

## Vision and DFly2 composition

Keep the original text GGUF, companion mmproj, official drafter shard and
root-level `config.json` together:

```python
package = build_from_gguf(
    "weights/Hy4-Q4_K_M.gguF",
    mmproj="weights/mmproj-HY4-VL-BF16.gguf",
    dfly2="weights/model-00245-of-00245.safetensors",
    target_config="weights/config.json",
    execution_provider="onnx-standard",
)
package.save("weights")
```

Omit both `dfly2` and `target_config` for vision without drafting; omit `mmproj`
for text-only drafting. GGUF-only persistence retains its normal clean-directory
contract; mixed-source persistence permits the accompanying original config.

The mmproj's 649 BF16/F32 tensors remain external ranges. `vision_encoder`
consumes FP32 flat CHW patches `[patches,3*16*16]` and int64
`grid_thw [media,3]` (positive, spatially merge-divisible dimensions).
It emits `[1,patches,1536]` states and `[1,visual_tokens,6144]` features,
including a newline after every merged row. Learned FP32 bilinear positions,
frame-local attention and the original convolution layout are preserved.

`embedding` replaces image `120120` and video `120124` placeholders using
**separate** `[1,tokens,6144]` feature streams in flattened batch-major order.
Placeholder counts must match exactly. For text-only decode supply both streams
as `[1,0,6144]` and skip the encoder. The caller runs the final Hy4 processor,
splits packed image/video features including newlines, and supplies decoder
positions `[3,batch,sequence]` with correct temporal/height/width coordinates and
cached position deltas. The decoder also takes `inputs_embeds`; `input_ids`
still supplies sequence/mask geometry.

DFly2 weights are absent from the text GGUFs. The final official checkpoint's
last safetensors shard contains all 82 BF16 serving tensors. The optional flat
`draft` and `draft_correction` components bind exact original offsets and share
the target's original embedding/FP32 head; no safetensors data is copied into
GGUF or another weight file.

`draft` takes final normalized `target_hidden [batch,6144]`, read-only target
caches and `target_selection.N [batch,context]` for layers `[61,65,69,73,77]`.
Take each selection from the target's `index_selection.N` output at the last
accepted query. Slot-zero embedding/hidden fusion, causal within-block attention
and confidence **logits** are exported. `draft_correction` maps draft hidden
states and caller-supplied `previous_token_ids` to corrected FP32 logits.
Slot zero is the next sampled target token, not a duplicate of the last cached
token; remaining slots start as mask tokens (`120009`).
The caller owns seven-slot block
scheduling, sampling, confidence interpretation, target verification and cache
trimming/commit. There is no private drafter KV cache.

Mixed-source packages save/load beside all originals using the shared
original-safetensors manifest, retaining graph components, hashes and exact
ranges. Neither copied/repacked exports nor turnkey ORT GenAI media/speculative
scheduling are provided.

## Codec and qualification limits

`Hy4-STQ1_0.gguf` requires the publisher's custom type 44 (STQ1_0):
256 weights per 42-byte block (32 slot bytes, eight sign bytes and an FP16
scale). Each four-lane group has one zero and three signed scale values.
See the pinned [publisher format patch](https://huggingface.co/AngelSlim/Hy4-GGUF/blob/3ab6319e385d482075b5e9eb6e4bc1c3ffede8ec/0001-stq1_0-quant-and-cuda.patch).
As checked on 2026-12-09, canonical llama.cpp
`d2640767401fd480bd939b18209b460b57a648a4` has no STQ enum/decoder;
[ggml-org/llama.cpp#22836](https://github.com/ggml-org/llama.cpp/pull/22836)
remains unmerged. Numeric type 44 is not a standardized codec identity and is
not aliased/transcoded. Static caches, FP16 compute and dense weight export
are unsupported.

Reduced saved-package prefill/cached-decode checks and bounded real codec
blocks do not establish full-checkpoint generation or deployment-runtime
support. The 230-470 GB checkpoints were not downloaded/executed in full.
Tests use the actual final `HYV4VLTextModel`, not the different standalone
`HYV4ForCausalLM` latent-normalization defaults, and pin Transformers to
`61a74f023997861252da227d113bb57c18e03067`. Older releases have different RoPE
pairing and are not valid final-Hy4 references.
