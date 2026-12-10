# Packed QMoE export

Mobius preserves the packed codes, scales and optional zero points for
provider-qualified native `com.microsoft::QMoE` and for the standard
selected-expert affine QDQ route below. GPT-OSS MXFP4 uses a
separate native CUDA FP4 QMoE path on FP16/BF16; it requires an ORT build with
FP4 QMoE support. These formats are not interchangeable.

## Standard selected-expert QDQ

Enable `experimental_opset29` and select `execution_provider="onnx-standard"`.
The standard lowering supports raw affine UINT4 codes packed into UINT8
bytes, with FLOAT or FLOAT16 activations and scales, blockwise scales and
optional packed zero points, and the native interleaved two-projection
SwiGLU layout. It preserves CPU QMoE routing (including descending expert-ID
ties and the explicit weight threshold), FLOAT computation and the final
cast.

Olive checkpoints with a symmetric INT3 projection use [Unpack-29] with
`bits=3` and a scalar logical K count before blocked `DequantizeLinear`.
Each packed UINT8 row is LSB-first along K; blocks of 32, 64, or 128
share the same K axis with no internal alignment padding. INT3 has an
implicit zero point of 4. The loader validates any redundant explicit INT3
zero points before omitting them. Both projections must use the same
block size and FP16 or BF16 scales matching the activation dtype. The other
projection may be raw affine INT2, INT3, INT4, or INT8, preserving its
own supported zero-point layout. FLOAT compute is used before the final cast.
No native INT3 kernel is qualified. FP4, standalone INT2/INT8, provider-prepacked
formats, and incompatible layouts do not fall back to this standard route.

The exported graph takes the distinct top-k expert IDs, gathers their
original packed codes, scales and optional zero points, and only then
unpacks codes and feeds blocked `DequantizeLinear` into
[GroupedMatMul-29] with remapped IDs. Repeated routes share a compact bank.
Unfused execution decodes only this bank; it can match the size of the
original bank only if the input routes actually select every expert.
Backend fusion is possible but is not required or claimed.

[DequantizePacked-29] instead takes one flat UINT8 payload and a literal
output `shape` for a fixed GGUF codec. It cannot consume QMoE's separate
affine codes, scales, and zero points. Compatible packed GGUF routed banks
use a separate lossless path: original byte ranges feed `DequantizePacked-29`
and then `GroupedMatMul-29`, with only required layout transforms. Standard
unfused execution may decode or predecode the entire bank; the grouped
matmul still uses only routed expert IDs. Fusion is neither required nor
claimed. `keep_quantized=False` is not a fallback for packed routed weights.

For ordinary floating expert weights, see the [opset-29 MoE route](moe-lowering.md).

[GroupedMatMul-29]: https://onnx.ai/onnx/operators/onnx__GroupedMatMul.html
[Unpack-29]: https://onnx.ai/onnx/operators/onnx__Unpack.html
[DequantizePacked-29]: https://github.com/onnx/onnx/blob/19b091202765d5d444acd9d9c25a0b81eef474b5/docs/DequantizePacked.md
