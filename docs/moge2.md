# MoGe-2 metric geometry

Mobius supports `microsoft/moge-2-vits-normal` at revision
`3e105a1bb4e1b8e432f7533703854b9397fd8905`: a 35M-parameter DINOv2-small
encoder with learned multiscale geometry, normal, mask and metric-scale heads.
This is not a DINOv2 feature-extraction alias. The original checkpoint contains
337 float32 tensors. Only float32 export is currently supported; other export
dtypes fail explicitly.

## License and provenance

**The checkpoint is CC-BY-NC-SA-4.0, not MIT.** Its
[pinned model card](https://huggingface.co/microsoft/moge-2-vits-normal/blob/3e105a1bb4e1b8e432f7533703854b9397fd8905/README.md)
requires attribution, non-commercial use and share-alike compliance, and
identifies additional upstream dataset restrictions, including Waymo's
non-commercial terms. An export does not remove these restrictions or confer
rights to the training datasets. No commercial-use clearance is asserted here.
Review the applicable terms for your intended use and redistribution.

The independent reference is
[microsoft/MoGe at 7ff472d](https://github.com/microsoft/MoGe/tree/7ff472ddecc2f05fa2efc5396337b3e0de5f7247),
specifically `moge.model.v2.MoGeModel`. Upstream source is MIT, with Apache-2.0
notices for DINOv2 components. MoGe-3's sparse refinement and FlexGEMM are not
part of this model or its Mobius implementation. Mobius constructs the graph
declaratively and does not import upstream code during export or inference.

## Build and run

Install `mobius-onnx[moge]` for the optional SciPy camera-recovery dependency.

```shell
mobius build --model microsoft/moge-2-vits-normal --revision 3e105a1bb4e1b8e432f7533703854b9397fd8905 --dtype f32 --output moge2-output
```

The native repository has no `config.json`: architecture and weights are in the
140,550,416-byte `model.pt`. Consequently even `load_weights=False` downloads
that file to read its embedded configuration. Loading uses
`torch.load(map_location="cpu", weights_only=True)`.

The default graph accepts RGB `pixel_values` in `[0,1]`, shaped
`[batch,3,224,224]`, and uses 1,200 base tokens. Image normalization, native
antialiased resampling, offset bicubic positional embeddings and DINO layer
scales are preserved. Export other static image dimensions/token budgets using
`MoGe2Config.from_native` and `build_from_module(..., task=MoGe2Task())`.

```python
import numpy as np
import onnxruntime as ort
from PIL import Image

from mobius import ModelPackage
from mobius.integrations._moge2 import MOGE2_OUTPUTS, postprocess_moge2

package = ModelPackage.load("moge2-output")
assert package["model"].metadata_props["mobius.weights_license"] == "CC-BY-NC-SA-4.0"
image = Image.open("image.jpg").convert("RGB").resize((224, 224))
pixels = np.asarray(image, dtype=np.float32).transpose(2, 0, 1)[None] / 255
session = ort.InferenceSession(
    "moge2-output/model.onnx", providers=["CPUExecutionProvider"]
)
raw = dict(zip(MOGE2_OUTPUTS, session.run(list(MOGE2_OUTPUTS), {"pixel_values": pixels})))
geometry = postprocess_moge2(raw)
```

The ONNX outputs are affine `points`, unit `normal`, mask probabilities and
`metric_scale`. `postprocess_moge2` recovers focal length and Z shift, produces
normalized camera intrinsics, reprojects points, applies metric scale, and
masks invalid depth/points with infinity and normals with zero. It also
supports a known horizontal `fov_x` in degrees, `force_projection=False`,
and `apply_mask=False`. This host-side least-squares stage is intentionally
separate from the neural graph, as in upstream inference.

## Reference tests

The committed reference arrays cover two distinct real images, all four raw
outputs, and complete camera-space results both with recovered FOV and with a
supplied 60-degree FOV. Inputs, fixture hashes, reference revisions, dependency
versions and reference device are recorded alongside the arrays.
Regeneration verifies the exact pinned source archive URLs for both MoGe and
its `utils3d_moge` geometry dependency.

Reference generation requires the independent upstream packages in an isolated
environment, in addition to Mobius test dependencies:

```shell
python -m pip install --no-deps https://github.com/microsoft/MoGe/archive/7ff472ddecc2f05fa2efc5396337b3e0de5f7247.zip
python -m pip install https://github.com/EasternJournalist/utils3d-moge/archive/62f09d58509485564e24d5d9f6aac9ee9ebc0c37.zip torchvision scipy opencv-python-headless
python scripts/generate_golden.py --level L4 --filter "moge2*" --device cpu --force
python -m pytest tests/e2e_golden_test.py -k moge2 -m "golden or generation"
```

The L4 and semantic L5 references share one continuous-output array archive;
they are not token-generation fixtures. CPU reference inference explicitly
uses `use_fp16=False`, rather than emulating the upstream CUDA-oriented FP16
autocast path on the CPU. Set `MOBIUS_TEST_DEVICE=cuda` on a GPU host for CUDA
replay; the test fails if the requested CUDA provider is unavailable.
The committed reference device is CPU, not evidence of GPU qualification.
