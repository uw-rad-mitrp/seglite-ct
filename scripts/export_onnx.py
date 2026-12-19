"""Export the network to ONNX for the browser app in web/ (onnxruntime-web).

    python scripts/export_onnx.py CHECKPOINT web/model [--verify ct.nii.gz ...]

CHECKPOINT is either a training checkpoint or the inference file written by
scripts/export_weights.py.  Three small graphs are written instead of one, so
that JavaScript can do what `seglite_ct.infer` does and never hold more
than a slab of the expensive tensors (wasm32 has a 4 GB address space):

    trunk.onnx     x (1,1,X,Y,Z)  ->  s0 (1,16,X,Y,Z)  stem features, full resolution
                                      l1 (1,16,X/2,Y/2,Z/2)  decoder features (after lat1)
    head.onnx      u (1,32,d,Y,Z) ->  h (1,24,d,Y,Z)   the head's 3x3x3 convolution only.
                                      Its instance norm + LeakyReLU are applied by the caller
                                      with statistics accumulated over all slabs
                                      (see `features_lowmem`); parameters are in meta.json.
    classify.onnx  f (1,24,a,b,c) ->  label (1,a,b,c) uint8   1x1x1 classifier + argmax

X, Y, Z must be multiples of 4.  meta.json carries the preprocessing constants,
the head norm parameters, the label names and SHA-256 digests of the graphs.

`--verify` runs the three graphs with onnxruntime on real scans, following the
same slab logic as the browser, and compares the working-resolution label map
with PyTorch (`predict_labels`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seglite_ct import preprocess as P  # noqa: E402
from seglite_ct.infer import MIN_SIZE, load_model, predict_labels  # noqa: E402
from seglite_ct.labels import CLASSES  # noqa: E402
from seglite_ct.postprocess import default_classes  # noqa: E402

OPSET = 17


class Trunk(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        m = self.m
        s0 = m.stem(x)
        s1 = m.enc1(m.down1(s0))
        t = m.trunk(m.down2(s1))
        u1 = F.interpolate(m.lat2(t), size=s1.shape[2:], mode="trilinear", align_corners=False)
        return s0, m.lat1(m.dec1(u1 + s1))


class HeadConv(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.conv = m.head[0]

    def forward(self, u):
        return self.conv(u)


class Classify(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.classifier = m.classifier

    def forward(self, f):
        return self.classifier(f).argmax(1).to(torch.uint8)


def export(model, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    sp = {2: "x", 3: "y", 4: "z"}
    c0, hw = model.config["widths"][0], model.config["head_width"]
    jobs = [
        ("trunk", Trunk(model), torch.zeros(1, 1, 32, 32, 32), ["x"], ["s0", "l1"],
         {"x": sp, "s0": sp, "l1": {2: "x2", 3: "y2", 4: "z2"}}),
        ("head", HeadConv(model), torch.zeros(1, 2 * c0, 8, 16, 16), ["u"], ["h"], {"u": sp, "h": sp}),
        ("classify", Classify(model), torch.zeros(1, hw, 8, 16, 16), ["f"], ["label"],
         {"f": sp, "label": {1: "x", 2: "y", 3: "z"}}),
    ]
    digests = {}
    for name, mod, dummy, inputs, outputs, axes in jobs:
        path = out / f"{name}.onnx"
        torch.onnx.export(mod.eval(), (dummy,), str(path), input_names=inputs, output_names=outputs,
                          dynamic_axes=axes, opset_version=OPSET, do_constant_folding=True, dynamo=False)
        digests[f"{name}.onnx"] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                   "bytes": path.stat().st_size}
        print(f"{path}: {path.stat().st_size / 2**20:.2f} MiB")
    return digests


def write_meta(model, out: Path, digests: dict, source: str, extra: dict, classes=()) -> dict:
    norm = model.head[1]
    meta = {
        "source": source,
        **extra,
        "config": {k: list(v) if isinstance(v, tuple) else v for k, v in model.config.items()},
        "stride": model.stride,
        "spacing": P.SPACING,
        "hu_min": P.HU_MIN, "hu_max": P.HU_MAX, "hu_mean": P.HU_MEAN, "hu_std": P.HU_STD,
        "min_size": list(MIN_SIZE),
        "head_norm": {"weight": norm.weight.detach().double().tolist(),
                      "bias": norm.bias.detach().double().tolist(), "eps": norm.eps},
        "leaky_slope": 0.01,
        # instance-norm parameters of the two trunk outputs, used by the browser to sanity-check a GPU backend
        "checks": {name: {"weight": n.weight.detach().double().tolist(), "bias": n.bias.detach().double().tolist()}
                   for name, n in (("stem", model.stem[1]), ("lat1", model.lat1[1]))},
        "labels": {str(k): v for k, v in CLASSES.items()},
        # for the optional clean-up (seglite_ct.postprocess.remove_islands): the browser needs the
        # logits of a few voxels, not just their argmax, so the linear classifier is given in full
        "classifier": {"weight": model.classifier.weight.detach().flatten(1).double().tolist(),
                       "bias": model.classifier.bias.detach().double().tolist()},
        "postprocess": {"largest_component": [int(c) for c in classes]},
        "files": digests,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


# ----------------------------------------------------------------------------------------------
# Reference implementation of what the browser does with the three graphs (numpy + onnxruntime).
# ----------------------------------------------------------------------------------------------

def upsample2_x(l1: np.ndarray, i0: int, i1: int) -> np.ndarray:
    """2x trilinear (align_corners=False) upsampling of l1[:, :, i0:i1]; identical to F.interpolate."""
    t = torch.from_numpy(np.ascontiguousarray(l1[:, :, i0:i1]))
    return F.interpolate(t, scale_factor=2, mode="trilinear", align_corners=False).numpy()


def onnx_features(sessions, meta, x: np.ndarray, slab: int | None = None) -> np.ndarray:
    """x: normalised (X,Y,Z) float32 -> (C,X,Y,Z) head features, as compute_features/features_lowmem."""
    shape = x.shape
    full = [max(s, m) for s, m in zip(shape, meta["min_size"])]
    full = [f + (-f) % meta["stride"] for f in full]
    lo = [(f - s) // 2 for f, s in zip(full, shape)]
    air = np.float32((meta["hu_min"] - meta["hu_mean"]) / meta["hu_std"])
    xp = np.full(full, air, dtype=np.float32)
    xp[lo[0]:lo[0] + shape[0], lo[1]:lo[1] + shape[1], lo[2]:lo[2] + shape[2]] = x
    s0, l1 = sessions["trunk"].run(None, {"x": xp[None, None]})
    nx = full[0]
    if slab is None:
        slab = max(4, int(5e5 // (full[1] * full[2])) // 2 * 2)
    c = len(meta["head_norm"]["weight"])
    h = np.empty((c, *full), dtype=np.float32)
    ssum, ssq = np.zeros(c), np.zeros(c)
    for a in range(0, nx, slab):
        b = min(nx, a + slab)
        a0, b0 = max(0, a - 2), min(nx, b + 2)
        i0, i1 = max(0, a0 // 2 - 1), min(l1.shape[2], b0 // 2 + 1)
        up = upsample2_x(l1, i0, i1)[:, :, a0 - 2 * i0:b0 - 2 * i0]
        y = sessions["head"].run(None, {"u": np.concatenate([up, s0[:, :, a0:b0]], 1)})[0][0, :, a - a0:b - a0]
        h[:, a:b] = y
        ssum += y.sum((1, 2, 3), dtype=np.float64)
        ssq += (y.astype(np.float64) ** 2).sum((1, 2, 3))
    n = h[0].size
    mean = ssum / n
    scale = np.asarray(meta["head_norm"]["weight"]) / np.sqrt(np.maximum(ssq / n - mean * mean, 0)
                                                               + meta["head_norm"]["eps"])
    shift = np.asarray(meta["head_norm"]["bias"]) - mean * scale
    h *= scale.astype(np.float32)[:, None, None, None]
    h += shift.astype(np.float32)[:, None, None, None]
    np.multiply(h, meta["leaky_slope"], out=h, where=h < 0)
    return h[:, lo[0]:lo[0] + shape[0], lo[1]:lo[1] + shape[1], lo[2]:lo[2] + shape[2]]


def verify(model, out: Path, meta: dict, scans, save_dir: Path | None):
    import nibabel as nib
    import onnxruntime as ort

    sessions = {n: ort.InferenceSession(str(out / f"{n}.onnx"), providers=["CPUExecutionProvider"])
                for n in ("trunk", "head", "classify")}
    for scan in scans:
        canon = nib.as_closest_canonical(nib.load(scan))
        vol = np.asarray(canon.dataobj, dtype=np.float32)
        shape = P.target_shape(vol.shape, canon.header.get_zooms()[:3])
        x = P.normalize(P.resample_image(torch.from_numpy(np.ascontiguousarray(vol)), shape, "cpu"))
        with torch.no_grad():
            ref = predict_labels(model, x).numpy()
            f_ref = model.features(F.pad(x[None, None], (0, 0, 0, 0, 0, 0)))[0].numpy() \
                if all(s >= m and s % 4 == 0 for s, m in zip(shape, MIN_SIZE)) else None
        f = onnx_features(sessions, meta, x.numpy())
        lab = np.concatenate([sessions["classify"].run(None, {"f": f[None, :, i:i + 16]})[0][0]
                              for i in range(0, f.shape[1], 16)])
        diff = int((lab != ref).sum())
        msg = f"{Path(scan).name}: 3 mm grid {shape}, {diff} of {ref.size} voxels differ ({diff / ref.size:.2e})"
        if f_ref is not None:
            msg += f", max |feature diff| {np.abs(f - f_ref).max():.2e}"
        print(msg)
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            stem = Path(scan).name.split(".")[0]
            np.save(save_dir / f"{stem}_x3mm.npy", x.numpy())
            np.save(save_dir / f"{stem}_lab3mm.npy", ref)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("checkpoint")
    ap.add_argument("out", type=Path)
    ap.add_argument("--verify", nargs="*", default=[], help="CT NIfTI files to compare ONNX against PyTorch on")
    ap.add_argument("--postprocess-classes", type=Path,
                    help='JSON with a "largest_component" list of label ids (as written by scripts/tune_postprocess.py) '
                         "for the browser's optional clean-up; default: the package's own list (postprocess.default_classes)")
    ap.add_argument("--save-ref", type=Path, help="directory for the verification scans' 3 mm inputs and labels")
    a = ap.parse_args()
    s = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    extra = {"iteration": int(s.get("iteration", s.get("it", -1)))}
    del s
    model = load_model(a.checkpoint, "cpu")
    digests = export(model, a.out)
    classes = (json.loads(a.postprocess_classes.read_text())["largest_component"] if a.postprocess_classes
               else default_classes())
    meta = write_meta(model, a.out, digests, Path(a.checkpoint).name, extra, classes)
    # the pieces of trunk.onnx that the page's low-memory mode runs (web/split_trunk.py)
    import importlib.util
    spec = importlib.util.spec_from_file_location("split_trunk", Path(__file__).resolve().parents[1] / "web" / "split_trunk.py")
    split_trunk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(split_trunk)
    meta["files"].update(split_trunk.split(a.out))
    if a.verify:
        verify(model, a.out, meta, a.verify, a.save_ref)


if __name__ == "__main__":
    main()
