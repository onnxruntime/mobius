---
name: quality-checklist
description: >
  Use this skill when verifying that a new model is truly done and ready to
  merge. Provides a Definition-of-Done checklist covering all five test
  confidence levels (L1 graph build through L5 generation), faithful runtime
  metadata, optional downstream runtime and quantization probes,
  multi-dtype (f32/f16/bf16) and multi-EP (CPU/CUDA/DML)
  correctness, documentation requirements, and code review criteria.
---

# Skill: Quality Checklist

## When to use

Use this checklist before marking a new model addition as **done**.
Every required item must be checked — or explicitly waived with a written
reason — before the PR is merged.

---

## The Checklist

### 1. Code quality

- [ ] Model file is in `src/mobius/models/` with the Microsoft MIT copyright
      header (`# Copyright (c) Microsoft Corporation. / # Licensed under the
      MIT License.`)
- [ ] Class has a descriptive one-paragraph docstring (first paragraph is
      used in generated docs)
- [ ] Class has `default_task` and `category` class-level attributes if
      the model is not a standard text-generation model
- [ ] `preprocess_weights()` correctly maps every HuggingFace state-dict key
      to the ONNX initializer name (verified by the weight-alignment test)
- [ ] Models/tasks import components from the public API; component submodules
      import sibling primitives directly to avoid package-init cycles
- [ ] No explicit protobuf operations anywhere in new code
      (`onnx.helper`, `onnx.TensorProto`, etc. are forbidden)
- [ ] Tensor shapes are annotated in comments after non-trivial operations
- [ ] Automated code review (Copilot/PR review) has been run and all
      findings are resolved or explicitly dismissed with a reason
- [ ] Run the CI formatter first (`lintrunner f --output oneline --all-files`),
      then `lintrunner -a`; confirm the pinned tools actually ran (an
      uninitialized/no-op lintrunner is not evidence)
      On Windows `WinError 206`, format explicit changed-file batches, then run
      `lintrunner -a`; disclose the all-files limitation.
- [ ] Remote validation covers the exact committed snapshot, not selected model
      files. Transfer every formatter change back (including scripts), commit it,
      and verify the resulting head; record interpreter and commands.

### 2. L1 — Graph builds

- [ ] Entry exists in `tests/_test_configs.py` (or a dedicated test method
      for VLM / audio models)
- [ ] `is_representative=True` if the model has unique behaviour (custom
      class, special attention, MoE, hybrid layers, etc.)
- [ ] `python -m pytest tests/build_graph -k "<model_type>"` passes
- [ ] Weight-alignment test passes:
      `python -m pytest tests/weight_alignment_test.py -k "<model_type>"`

### 3. L2 — Config compatible

- [ ] YAML test case created at `testdata/cases/<category>/<model>.yaml`
- [ ] Registry `test_model_id` and immutable `test_revision` set; do not place
      these registry-only fields in golden YAML
- [ ] `python -m pytest tests/arch_validation_test.py -k "<model_type>"` passes
- [ ] Revision/trust flags are pinned and forwarded through config, processor,
      weights, golden generation, and CLI build
- [ ] Schema validates: `python -m pytest tests/yaml_schema_test.py`

### 4. L3 — Synthetic parity

- [ ] Model type is covered in `tests/synthetic_parity_test.py` (driven by
      `_test_configs.py`; added automatically for text-generation models)
- [ ] `python -m pytest tests/synthetic_parity_test.py -k "<model>"` passes
      with `atol=1e-3` / `rtol=1e-3` (or `1e-2` for multimodal)
- [ ] Real-weight parity also checked via a focused integration suite (add
      generic causal LMs to `TEXT_MODELS` in `tests/integration/_support.py`
      if a small checkpoint is available)

### 5. L4 — Golden match

- [ ] YAML test case has `level: "L4"` or `"L4+L5"`
- [ ] `inputs.prompts: ["Here is my poem:"]` (standard default prompt unless
      audio/image model)
- [ ] Golden file generated:
      `python scripts/generate_golden.py --level L4 --filter '<model>*'`
- [ ] Golden file committed to `testdata/golden/<cat>/<model>.json`
- [ ] `python -m pytest tests/e2e_golden_test.py -m golden -k "<model>"` passes

### 6. L5 — Generation verified

For non-generative tasks, use the semantic L5 contract in
[writing-tests](../writing-tests/SKILL.md#l4--l5-golden-tests), not fake token
generation settings. Token-specific items below apply only to autoregressive
token tasks; continuous generators need their own full-output contract.

- [ ] YAML test case has `level: "L5"` or `"L4+L5"`
- [ ] `generation.max_new_tokens` set (≥ 20 recommended)
- [ ] `generation.do_sample: false` (deterministic greedy decode)
- [ ] Checkpoint logits processors (for example repetition penalty) are explicit
      and identical in reference generation and ONNX replay
- [ ] Generation golden file generated:
      `python scripts/generate_golden.py --level L5 --filter '<model>*'`
- [ ] Generation golden file committed to
      `testdata/golden/<cat>/<model>_generation.json`
- [ ] `python -m pytest tests/e2e_golden_test.py -m generation -k "<model>"` passes
- [ ] Sequence length is asserted before exact token/frame comparison (no
      prefix-only `zip` comparison)

> **Speech-language models:** The golden generation script supports the
> `speech-language` task type for models that process audio inputs (e.g.,
> Gemma4). The `_generate_speech_language()` function in
> `scripts/generate_golden.py` handles audio feature extraction and input
> construction for these models. Ensure the correct feature extractor
> (e.g. `Gemma4AudioFeatureExtractor`, not `WhisperFeatureExtractor`) is
> auto-detected via `AutoFeatureExtractor.from_pretrained()`.

> **Why L4/L5 matter:** Graph-build tests (L1) only verify ONNX graph
> construction; they never execute the graph with real data.  A MatMul shape
> mismatch that crashes at runtime, a wrong normalisation type, or a missing
> scaling multiplier can all pass L1 while producing completely wrong output.
> L4/L5 are the only tests that catch these classes of bugs.

### 7. Multi-dtype correctness

- [ ] Every claimed dtype runs real, nonzero input and checks semantic output,
      not merely export/session creation
- [ ] Inspect pinned distributed weight tensors, not just config dtype hints.
      If upstream distributes BF16 weights, support BF16 export and qualify the
      full checkpoint with actual ONNX Runtime GPU L4/L5 in BF16 against an
      independent pinned BF16 reference. FP32 emulation/output casts are not
      BF16 support. FP32-only releases do not require BF16.
- [ ] fp32 passes full-logit parity and deterministic semantic output
- [ ] fp16/bf16 pass full-logit parity (`atol=1e-2`) plus
      architecture-appropriate tokens, frame IDs, transcript, or image output
- [ ] A dtype that executes inaccurately is rejected explicitly and is not the
      default; never silently downgrade
- [ ] Dtype limits are checked at construction and actual graph creation;
      tiny-model success is not a substitute for full-checkpoint evidence

For distributed BF16, an unsupported GPU/operator/runtime is an explicit blocker
with version/device/error evidence, not an f32-only rejection or waiver that
makes the addition complete. Preserve intentional upstream FP32 accumulation;
verify the BF16 graph and executed compute rather than silently promoting it all.

Use the example `--compare-hf --dtype f16/bf16` flag if a comparison script
exists:

```bash
python examples/<model>_text_generation.py --compare-hf --dtype f16
python examples/<model>_text_generation.py --compare-hf --dtype bf16
```

### 8. CLI build

- [ ] `mobius build --model <hf-model-id> --output /tmp/out` completes without error
- [ ] Saved package reloads with `ModelPackage.load` and runs using persisted
      metadata, not only the original in-memory config
- [ ] Output directory contains expected ONNX files and task-appropriate metadata;
      require `genai_config.json` only for routes that emit ORT GenAI metadata
- [ ] Multi-model tasks use standardised ModelPackage keys: `"decoder"`,
      `"vision_encoder"`, `"audio_encoder"`, `"embedding"` (not legacy names
      like `"model"`, `"vision"`, `"audio"`, or `"speech"`)
- [ ] Processor config uses correct filename: `image_processor.json` for
      all VLMs, `audio_processor.json` for audio

### 8a. Multi-EP correctness (CUDA)

- [ ] CLI export uses `--execution-provider cuda` (`--ep cuda`); inference and
      golden commands preserve the selected CUDA index end-to-end
- [ ] Verify the installed ORT runtime and available providers after setup:
      CPU/GPU wheels share a module and can overwrite one another
- [ ] Actual profiling places critical compute kernels on CUDA; GPU hardware
      presence or registered providers alone is not execution evidence
- [ ] CUDA results match CPU results (compare generation output)
- [ ] No crashes from large tensor operations (see ORT Gather int32
      overflow: microsoft/onnxruntime#28107)
- [ ] No NaN from large head_dim > 256 (tracked in
      microsoft/onnxruntime#28195, #28196)
- [ ] `ort_lower_opset_for_ep` flag available for opset 24→23 lowering
      on older ORT builds (disabled by default in `src/mobius/_flags.py`,
      opt-in via `MOBIUS_ORT_LOWER_OPSET_FOR_EP=1`)
- [ ] Dead graph inputs removed after EP-aware optimization
      (`RemoveDeadGraphInputsPass` in Stage 4 of `optimize_model()`)
- [ ] Vision/audio graph inputs match the real processor (normally float32);
      reduced-precision encoders cast once at graph entry
- [ ] Representative graph evidence covers raw/post-Mobius/post-weight and
      ORT EP-optimized op histograms; verify critical fusions, unexpected
      Transpose nodes, and activation-vs-scalar metadata Memcpy nodes
- [ ] Final fusion claims use loaded weights/constants; no-weight graphs cannot
      prove initializer folding

### 9. ORT GenAI metadata and downstream runtime

- [ ] Generated metadata faithfully reflects graph filenames, semantic I/O,
      representable cache templates, and global cache-slot indices
- [ ] Intrinsic schema/config errors are tested without inferring downstream
      runtime capability

ORT GenAI execution/qualification is optional, never a model-addition gate;
omitting it requires no waiver or TODO. Metadata correctness above applies only
to routes that emit it and does not require executing the downstream runtime.
For an optional probe, record runtime version, tokenizer provenance, full output
length, and isolated cache use. For dual head dimensions, check whether the probe
needs `search.past_present_share_buffer=false`.

Optional ORT GenAI probes:

```bash
python -m pytest tests/ort_genai_e2e_test.py -m ort_genai_fast -v
python -m pytest tests/gguf_small_model_runtime_integration_test.py \
  -m ort_genai_real -v
```

### 10. Optional Foundry Local probe

Foundry Local installation, loading, and generation are not required for adding
models, even when available; omission needs no waiver. If explicitly testing a
Foundry package, check its files/metadata and record runtime version and results.
See [foundry-local](../foundry-local/SKILL.md) for deployment guidance.

### 11. Optional quantization qualification

Olive use and INT4/INT8 qualification are not model-addition requirements;
omission needs no waiver. Quantization remains supported and may use Olive or
another appropriate tool. When claiming a quantized variant, validate its final
ONNX package directly with nondegenerate semantic output and record size, load,
and inference evidence; ORT GenAI/Foundry execution remains optional.
See [onnx-export-quantization](../onnx-export-quantization/SKILL.md).

When changing quantization behavior, use the relevant integration tests:

```bash
python -m pytest tests/quantization_integration_test.py -v
```

For a claimed quantized variant with novel weight layouts, cover those layouts.

### 12. Documentation

- [ ] Class docstring (first paragraph) clearly describes the model family
      and the HuggingFace class it replicates
- [ ] `default_task` and `category` are set correctly (auto-generates the
      model page and index entry)
- [ ] If the model has a notable architectural difference from the base class,
      a comment in the source file or the skill notes explains it
- [ ] README model table updated if this is a significant new addition

### 13. Publication and CI triage

- [ ] Give reviewers the exact interpreter, device contract, public task-object
      API, and revision/checksum guarantees. Request correction/missing-context
      feedback from interactive agents and retain actual replies; do not claim
      noninteractive hosted bots were interviewed.
- [ ] Run specialist review after L1-L3, before expensive L4/L5, and again
      after optimization or rebase changes
- [ ] Rebase linearly onto `origin/main`; resolve shared registries/helpers
      semantically, run shared-surface tests, and push with `--force-with-lease`
- [ ] After rebase, rerun metadata generation and intrinsic config validation.
      If downstream runtime evidence is included, rerun that exact probe too.
- [ ] Confirm the remote PR head SHA, mergeability, replacement lint, and
      architecture checks after the final push
- [ ] Triage red CI at check/job/test granularity against the exact base SHA;
      record test names and metrics, and never change unrelated models
- [ ] For expensive GPU goldens, link targeted L4 and L5 jobs; aggregate
      timeout or runner failure is not model evidence

---

## Waiver policy

Any required item that cannot be completed must be waived explicitly in the PR
description, except distributed-BF16 support/qualification: missing evidence
there remains a blocker, not a completion waiver. Optional Olive, ORT GenAI,
and Foundry probes need no waiver.

```
**Waivers:**
- L5 golden: Model is 70B — generating golden data exceeds CI resources.
  skip_reason added to YAML.
```

Unchecked items without a waiver are grounds to request changes before merge.

---

## Quick reference commands

```bash
# Lint (auto-fix then verify clean)
lintrunner f --output oneline --all-files
lintrunner -a

# L1 – graph build
python -m pytest tests/build_graph -k "<model_type>"

# L1 – weight alignment
python -m pytest tests/weight_alignment_test.py -k "<model_type>"

# L2 – registry-driven full config and golden schema
python -m pytest tests/arch_validation_test.py -k "<model_type>"
python -m pytest tests/yaml_schema_test.py

# L3 – synthetic parity
python -m pytest tests/synthetic_parity_test.py -k "<model>" -sv

# L3 – real-weight integration (if small checkpoint available)
python -m pytest tests/integration -m integration -k "<model>" -sv

# L4 – generate golden
python scripts/generate_golden.py --level L4 --filter '<model>*'

# L4 – run golden test
python -m pytest tests/e2e_golden_test.py -m golden -k "<model>" -v

# L5 – generate generation golden
python scripts/generate_golden.py --level L5 --filter '<model>*'

# L5 – run generation golden test
python -m pytest tests/e2e_golden_test.py -m generation -k "<model>" -v

# Optional ORT GenAI runtime probe
python -m pytest tests/ort_genai_test.py -m integration_slow -k "<model>" -sv

# When changing or claiming quantization support (not a model-addition gate)
python -m pytest tests/quantization_integration_test.py -v

# CLI build
mobius build --model <hf-model-id> --output /tmp/out
```
