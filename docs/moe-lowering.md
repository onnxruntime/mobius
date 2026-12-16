# Routed MoE export and lowering

Routed expert projections must use a fusion-friendly representation: standard
`GroupedMatMul` with runtime-selected expert IDs, or a provider-qualified
native `com.microsoft::MoE` or packed `com.microsoft::QMoE`. Do not emit
plain per-expert `MatMul` projections or compute all experts and mask the
results. This does not restrict router, shared-expert, or other non-routed matmuls.

Keep packed weights and their exact quantization semantics visible to the
backend through QDQ or `DequantizePacked` feeding grouped dispatch, or through
the native packed kernel ABI. A qualifying representation need not fuse to
be exported. Unfused GGUF graphs can decode the whole bank, but their
`GroupedMatMul` still evaluates only the selected experts. Schema and reference
parity establish representation and semantics, not backend kernel fusion or
memory use. Reject incompatible encodings, layouts, or routes rather than
falling back to eager decode/repack or plain routed projections.

## Standard grouped dispatch (experimental opset 29)

```python
from mobius import build_from_module
from mobius._flags import override_flags

# module/config use the normal mobius model and configuration APIs.
with override_flags(experimental_opset29=True):
    package = build_from_module(module, config, execution_provider="onnx-standard")
model = package["model"]
```

**Experimental, default off.** Set `experimental_opset29` (or
`MOBIUS_EXPERIMENTAL_OPSET29=1` before import) around the normal build API.
Select `onnx-standard` to build at opset 29. Ordinary floating gated experts
use `GroupedMatMul` with the router's selected IDs; Gemma 4 and Qwen4 Exp
maintain their model-specific routing and activation. Qualified native
`com.microsoft::MoE` calls can also be specialized by `register_function_bodies`
and inlined by the normal EP optimization pipeline. The ABI below applies to
that function specialization, not to direct model-specific grouped dispatch.

Native-capable EPs keep opset 24 and native calls. A routed layer without an
exact selected-expert lowering fails with `SparseMoEExportError`; there is no
all-expert fallback. Compatible [affine INT4 and INT3 MoE](qmoe-lowering.md) also
supports opset-29 selected-expert QDQ on `onnx-standard`.
Compatible [packed GGUF](api/build_from_gguf.md#original-gguf-external-data-opset-29)
uses `DequantizePacked-29` over original source bytes.
Standard grouped dispatch supports floating DeepSeek V4, GroveMoE (both
banks), JetMoE (including routed Q/O projections), Kimi K3, Kimi Linear,
LongCat Flash (identity routes bypass projection), NemotronH, NomicBERT-MoE,
and SmallThinker. This does not qualify new native kernels or packed formats
such as NemotronH IQ2_XXS. Qwen4 Exp rejects its former opset-24 Scan path on
providers without qualified native MoE. GPT-OSS requires native packed MXFP4.

This replaces `com.microsoft::MoE` with two standard `GroupedMatMul-29` calls,
targeting the pinned **CPU reference**, not all execution providers.
Low-level graph construction and function registration do not require installed
opset-29 schemas. The public `onnx-standard` export validates against those
schemas, and execution requires a runtime implementing these operators.
ORT 1.31.1 cannot execute these graphs directly. There is no production
opset-24 expansion or performance/memory-use promise. Default dependency
minimums are unchanged.

L1 graph-construction checks still run with released ONNX packages. Only
`GroupedMatMul` checker calls and public standard-export fixtures that require
its schema are skipped when that schema is absent. The pinned-schema CI job
runs the L1 suite as well, keeping these validations covered.

## Supported ABI

* Input 0: FLOAT or FLOAT16 hidden states `[T,H]` or `[B,S,H]`, positive static
  H. Dynamic token axes and empty token dimensions are supported; `T=B*S`.
* Input 1: matching-dtype router **logits**, named `router_probs`, `[T,E]`.
* Input 2: matching-dtype modern row-major W1 `[E,N,H]`.
* Input 3: optional matching-dtype bias1 `[E,N]`.
* Input 4: matching-dtype modern row-major W2 `[E,H,I]`.
* Input 5: optional matching-dtype bias2 `[E,H]`.
* Positive static E, I, H; `N=2I` for SwiGLU, otherwise `N=I`; `1<=k<=E`.
  Square non-SwiGLU projections are qualified as modern row-major, consistent
  with the pinned helper's legacy-layout predicate.
* Explicit `activation_type`: `relu`, `gelu` (TANH approximation, **not erf**),
  `silu`, `identity`, or `swiglu`. SwiGLU requires `swiglu_fusion=1` and
  alternating gate/up W1 rows. Other activations require fusion absent or 0.
* SwiGLU is
  `min(gate,L)*sigmoid(alpha*min(gate,L))*(clip(up,-L,L)+beta)`.
  Defaults: alpha=1, beta=0, L=infinity. Alpha/beta must be finite; L must be
  nonnegative and not NaN (infinity allowed). As in CPU, these attributes have
  no effect on non-SwiGLU activations.
  Config validation also applies to direct `moe(MoEFunctionConfig(...))` calls.
  Alpha, beta, and limit use ONNX FLOAT (binary32) precision in both body
  constants and specialization identities, so saved registered calls can be
  loaded and registered again without changing their overloads.
* `normalize_routing_weights` defaults to **0** and must be 0 or 1.
  `use_sparse_mixer` and `swiglu_limit_after_activation` must be absent or 0.

FC3 inputs 6/7, extended slots, unknown attributes, GEGLU,
fusion=2, sparse mixer, post-activation clipping, legacy-transposed layouts,
mixed dtypes, BFLOAT16, malformed tensor metadata, and missing input shape/type
metadata are rejected before mutation. Output metadata is optional (native
custom-op intermediates may be untyped/unshaped); missing metadata is inferred
from X. Existing output metadata must agree with hidden input rank, known
dimensions, and dtype, and is preserved.

## Routing and arithmetic

Unlike QMoE, native CPU MoE converts half router inputs to FLOAT, softmaxes
**all E logits before TopK**, and selects k probabilities. Ties in those FLOAT
probabilities (including probability-rounding ties) prefer the **higher expert
ID**. The lowering reverses the expert axis before ONNX TopK and maps back.
With normalization enabled, selected full-softmax values are renormalized;
otherwise their sum may be less than one.

CPU enqueues routes with weight **>0**, not QMoE's `>1e-8`. The lowering retains
tiny positive weights and uses `Where` to mask inactive contributions, rather
than allowing `0*NaN` to contaminate the output. Router feeds must be finite or
masked `-inf` with at least one finite logit per row. All-infinite/NaN logits
and other out-of-contract feeds need not be runtime-validated. Hidden states,
weights, and biases must contain finite values.

FLOAT16 CPU arithmetic rounds GEMM1 output to half, then bias1 addition to
half, evaluates activation in FLOAT and rounds it to half, rounds GEMM2 output
to half, and then bias2 addition to half. The lowering computes in FLOAT with
explicit half round-trips at each of these boundaries. Route weighting and
accumulation remain FLOAT; only the final output is cast to half. This differs
from QMoE's FLOAT-through-both-GEMMs behavior. CPU thread/expert accumulation
order and math-library implementations may differ; bitwise equality is not
claimed.

This defines a FLOAT-accumulation reference, not parity with every
platform-specific MLAS half-GEMM kernel. Near a top-k boundary, different Softmax
implementations may round probabilities differently and select different experts.
The higher-ID tie rule applies to equal probabilities produced by the graph.

The first GMM maps `[T,H]` to `[T,k,N]`; activation produces `[T,k,I]`.
The second GMM consumes `[T*k,I]` and expert indices `[T*k,1]`, then reshapes
to `[T,k,H]`. After optional bias2, route weighting, and reduction, the result
is restored using `Shape(X)` with `allowzero=1`, including empty rank-3 axes.
Original initializer names and input/output names, shape/type, documentation,
and output metadata are preserved.

## Native runtime qualification

The tested ORT **1.31.1** wheel reports build commit
`6af1a932e2286d5c58166085d24c68783033edee`. Its CPU MoE kernel registration
accepts **FLOAT only**, not FLOAT16. ORT automatically inserts FLOAT casts for
half X, router, and weights, executes FLOAT MoE, then casts the output to half.
Even successful normalized-half execution therefore does **not** validate the
native half-stage rounding described above.

That wheel also has an older FLOAT kernel aliasing bug: it copies hidden input
only when `normalize_routing_weights` is enabled, then clears the output.
Because its kernel permits `MayInplace(0,0)`, clearing an output aliased to an
internally inserted FLOAT input buffer destroys the hidden states when
normalization is disabled. External feed arrays can remain unchanged while
that internal buffer is corrupted. A bias-free identity/k=1 example with
X=`[1,2,3,4]`, tied logits, and expert output `[1,2,3,6]` incorrectly returns
zeros instead of `[1/3,2/3,1,2]` through the half-to-FLOAT fallback.
The [exact wheel source](https://github.com/microsoft/onnxruntime/blob/6af1a932e2286d5c58166085d24c68783033edee/onnxruntime/contrib_ops/cpu/moe/moe_cpu.cc)
contains the normalization-dependent copy. The
[pinned reference source](https://github.com/microsoft/onnxruntime/blob/bbedf7b115be0077a2f4b76fd927fa94a82d0d1a/onnxruntime/contrib_ops/cpu/moe/moe_cpu.cc)
instead correctly copies whenever input and output buffers alias.

Native parity tests inspect the CPU kernel's **actual T dtype constraint**
and explicitly skip unsupported dtypes, rather than accepting automatic
FLOAT fallback or marking discrepancies as expected failures. FLOAT native
comparisons remain active. FLOAT16 verification here is reference-based, using
the pinned CPU source and independent rounded-stage NumPy reference, with
test-copy GroupedMatMul expansion; every independent FLOAT16 test remains
active, including the proof that intermediate half rounding is observable.
This is not a claim of native-half parity against the 1.31.1 wheel.

## Registration, ownership, and imports

Advanced graph builders may use
`register_function_bodies(model, moe_fallback=True)` on an already-built
opset-29 model under the flag. Existing opset-24 models requesting this fallback
raise **“rebuild under experimental opset29”** before specialization. Nothing
converts or relabels imported graphs or caller functions. All containing
function roots must also import 29: lexical child graph hints cannot override
their serialized root scope. IR's standard inliner rejects both 29-function /
24-model and 24-function / 29-model mismatches.
Standard-domain imports may use `""`, `"ai.onnx"`, or both at the same version.
Conflicting simultaneous aliases are rejected before registration changes;
imports are not normalized or relabeled.

All target ABIs, output annotations, specializations, and ownership collisions
are checked before changing target overloads or adding functions. Bodies have
eight positional formals; absent optional slots remain `None`, never compacted
or replaced with dummy tensors. Frozen `MoEFunctionConfig` describes dimensions,
activation/routing attributes, dtype, and optional-bias masks, not token counts,
names, or tensor contents. `moe(config)` returns a fresh `ir.Function`.

Deterministic full-config hashes (including stable infinity encoding) identify
overloads. Existing function-body ownership metadata and config identity make
registration idempotent and prevent mutable sharing between models. Caller-owned
source/destination functions are never replaced; unrelated user overloads are
preserved. No-target registration still attaches the ordinary known bodies; it
is not a byte-preserving no-op. The existing inline boundary preserves output
names, compatible annotations/refinements, documentation, and metadata.

## Pinned authorities

ORT revision `bbedf7b115be0077a2f4b76fd927fa94a82d0d1a`:

* [Native CPU execution and routing](https://github.com/microsoft/onnxruntime/blob/bbedf7b115be0077a2f4b76fd927fa94a82d0d1a/onnxruntime/contrib_ops/cpu/moe/moe_cpu.cc)
* [Shape/layout checks](https://github.com/microsoft/onnxruntime/blob/bbedf7b115be0077a2f4b76fd927fa94a82d0d1a/onnxruntime/contrib_ops/cpu/moe/moe_helper.h)
* [Activation formula](https://github.com/microsoft/onnxruntime/blob/bbedf7b115be0077a2f4b76fd927fa94a82d0d1a/onnxruntime/contrib_ops/cpu/moe/moe_utils.cc)
* [Attribute defaults](https://github.com/microsoft/onnxruntime/blob/bbedf7b115be0077a2f4b76fd927fa94a82d0d1a/onnxruntime/contrib_ops/cpu/moe/moe_base_cpu.h)

ONNX revision `82721c0908fa965dd84e674c006147791313f3e1`:
[GroupedMatMul schema/function](https://github.com/onnx/onnx/blob/82721c0908fa965dd84e674c006147791313f3e1/onnx/defs/math/defs.cc).
