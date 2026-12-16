# `build_from_module()`

Build an ONNX `ModelPackage` from a module instance and config.

```python
from mobius import build_from_module
```

## Signature

```python
def build_from_module(
    module: nn.Module,
    config: BaseModelConfig,
    task: str | ModelTask = "text-generation",
    *,
    prune_prefill_prefix: bool | Literal["runtime"] = False,
) -> ModelPackage:
```

## Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `module` | `nn.Module` | (required) | An `onnxscript.nn.Module` instance. Its `forward()` signature must be compatible with the task. |
| `config` | `BaseModelConfig` | (required) | Architecture configuration. The `dtype` field controls precision. |
| `task` | `str \| ModelTask` | `"text-generation"` | Task name string or `ModelTask` instance. |
| `prune_prefill_prefix` | `bool \| "runtime"` | `False` | Prefill logit pruning for supported causal generation tasks. `False` keeps all logits, `True` keeps the last physical position, and `"runtime"` keeps a caller-provided position per sequence (including right-padded batches) through an INT32 `last_token_indices` `[batch, 1, 1]` input. |

## Returns

`ModelPackage` — A dict-like collection of named `ir.Model` objects.

## Examples

```python
from mobius import build_from_module, ArchitectureConfig
from mobius.models import CausalLMModel

config = ArchitectureConfig(
    vocab_size=32000,
    max_position_embeddings=4096,
    hidden_size=4096,
    intermediate_size=11008,
    num_hidden_layers=32,
    num_attention_heads=32,
    num_key_value_heads=32,
    hidden_act="silu",
    head_dim=128,
    pad_token_id=0,
)

module = CausalLMModel(config)
pkg = build_from_module(module, config)
pkg["model"]  # ir.Model
```

## Behavior

1. Validates config (if `validate()` is available)
2. Casts module parameters to target dtype
3. Resolves the task and builds the ONNX graph
4. Applies optimization passes (identity elimination, CSE, etc.)

The builder resolves the task normally, then checks its declared pruning modes
in `prefill_prefix_pruning_modes`. A supplied task retains its other options;
if it already enables a different pruning mode, the build raises `ValueError`
rather than merging the two. The default `False` uses the supplied task's own
setting. Tasks create `last_token_indices` and expose it to models through the
build context, so model `forward` signatures do not change. The build verifies
that logits are `[batch, 1, vocab]` and, for `"runtime"`, that the model
consumes `last_token_indices`.
