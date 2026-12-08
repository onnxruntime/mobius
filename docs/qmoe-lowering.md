# Packed QMoE export

Packed routed expert checkpoints require a provider-qualified
`com.microsoft::QMoE` path. Mobius preserves the packed codes, scales and
optional zero points for admitted affine INT4 layouts. GPT-OSS MXFP4 uses a
separate native CUDA FP4 QMoE path on FP16/BF16; it requires an ORT build with
FP4 QMoE support. These formats are not interchangeable.

There is no portable QMoE lowering. [GroupedMatMul-29] accepts only floating
activations and weights. Unpacking and dequantizing the full bank before that
operator would compute only selected routes, but still materialize every
expert weight. Mobius rejects that path with `SparseMoEExportError` rather
than substituting it for native QMoE. `keep_quantized=False` does not override
this policy for packed expert checkpoints.

For ordinary floating expert weights, see the [opset-29 MoE route](moe-lowering.md).

[GroupedMatMul-29]: https://onnx.ai/onnx/operators/onnx__GroupedMatMul.html
