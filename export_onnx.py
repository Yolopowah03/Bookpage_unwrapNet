"""Exports the network part of a BookpageUnwrapNet to ONNX, for onnxruntime or for
the ONNX -> TFLite chain of App_llibres_claude_modificada_desktop/requirements-export.txt.

  python export_onnx.py runs/first/best.pt            # -> runs/first/bookpage_unwrapNet.onnx (+ .json)

Only up to the control points: the B-spline decoder and the warp are a few
lines anywhere (numpy, Kotlin, or the app's OpenGL mesh, whose vertices can be
the decoded map directly), and grid_sample-like ops are what breaks exports.

  input   "image"     float32 (1, 3, H, W), RGB in [0, 1]: the page crop
                      warped corner to corner onto H x W (data.make_input);
                      the ImageNet normalization is inside the graph
  output  "ctrl"      float32 (1, 2, Kh, Kw): control points, channel 0 = x,
                      1 = y, in [-1, 1] of the crop (-1 / +1 = centres of the
                      first / last pixel)
          "log_size"  float32 (1, 2): output width, height = exp(.) * (crop
                      width - 1, crop height - 1)

The .json next to the model repeats this and adds the clamped cubic B-spline
knot vectors, so the decoder can be rebuilt without this code. The export is
checked against PyTorch on the validation photos with onnxruntime.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import bspline
from data import IMAGENET_MEAN, IMAGENET_STD, DewarpDataset, load_split
from model import load_model


class Exported(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, image):
        return self.net.controls((image - self.mean) / self.std)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("--out", default=None, help="default: bookpage_unwrapNet.onnx next to the checkpoint")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    try:
        import onnx  # noqa: F401  torch.onnx.export needs it to write the file
    except ImportError:
        raise SystemExit("torch.onnx.export needs the onnx package: pip install onnx==1.17.0 "
                         "(the version pinned in requirements-export.txt)")

    net, cfg = load_model(args.ckpt, "cpu")
    model = Exported(net).eval()
    h, w = cfg["input_size"]
    out = Path(args.out) if args.out else Path(args.ckpt).parent / "bookpage_unwrapNet.onnx"

    dummy = torch.rand(1, 3, h, w)
    torch.onnx.export(model, (dummy,), str(out), input_names=["image"], output_names=["ctrl", "log_size"],
                      opset_version=args.opset, do_constant_folding=True, dynamo=False)

    kh, kw = cfg["ctrl_grid"]
    info = {
        "input": {"name": "image", "shape": [1, 3, h, w], "dtype": "float32", "range": "RGB in [0, 1]",
                  "crop_to_input": "page crop warped corner pixel centre to corner pixel centre onto W x H"},
        "outputs": {
            "ctrl": {"shape": [1, 2, kh, kw], "meaning": "B-spline control points, x then y, in [-1, 1] of the crop"},
            "log_size": {"shape": [1, 2], "meaning": "output (w, h) = exp(log_size) * (crop_w - 1, crop_h - 1)"},
        },
        "bspline": {"degree": bspline.DEGREE, "clamped": True,
                    "knots_rows": bspline._knots(kh).tolist(), "knots_cols": bspline._knots(kw).tolist(),
                    "evaluate": "map(v, u) = sum_ij Brow_i(v) * ctrl[:, i, j] * Bcol_j(u), u, v in [0, 1] "
                                "from the first to the last output pixel"},
        "to_px": "x_px = (x + 1) / 2 * (crop_w - 1), y_px = (y + 1) / 2 * (crop_h - 1)",
        "source_checkpoint": str(Path(args.ckpt).resolve()),
    }

    # check: onnxruntime against PyTorch on the validation photos
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    ds = DewarpDataset(cfg["dataset"], load_split(cfg["dataset"], "val"), train=False, size=(h, w))
    worst_px, worst_size = 0.0, 0.0
    for k in range(len(ds)):
        s = ds[k]
        img = (s["image"].numpy() * IMAGENET_STD[:, None, None] + IMAGENET_MEAN[:, None, None])[None]
        img = img.astype(np.float32)
        with torch.no_grad():
            c_ref, ls_ref = model(torch.from_numpy(img))
        c_onnx, ls_onnx = sess.run(None, {"image": img})
        d = np.abs(c_onnx - c_ref.numpy()) * s["half_box"].numpy()[None, :, None, None]
        worst_px = max(worst_px, float(d.max()))
        worst_size = max(worst_size, float(np.abs(ls_onnx - ls_ref.numpy()).max()))
    info["check"] = {"photos": len(ds), "max_ctrl_diff_px": worst_px, "max_log_size_diff": worst_size}
    out.with_suffix(".json").write_text(json.dumps(info, indent=1))

    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB)")
    print(f"onnxruntime vs PyTorch on {len(ds)} validation photos: controls differ by at most "
          f"{worst_px:.4f} px of the photo, log size by {worst_size:.2e}")


if __name__ == "__main__":
    main()
