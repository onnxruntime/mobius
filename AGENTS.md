## Routed MoE exports

Use fusion-friendly `GroupedMatMul` with selected expert IDs (including QDQ or
`DequantizePacked` for compatible packed weights), or qualified native
`MoE`/`QMoE`. Preserve original packed payloads. Do not require backend fusion
to export a qualifying graph, or fall back to plain per-expert projections or
all-expert matmuls. Router, shared-expert, and other non-routed matmuls are
unaffected. See [MoE lowering](docs/moe-lowering.md).
