"""Build the 1.5 mm training cache (the dataset's native resolution) for the detail stage.

    python scripts/prepare_data15.py RAW DATA3MM OUT [--splits train val]

Writes OUT/<id>_img.npy (int16 HU) and OUT/<id>_lab.npy (uint8), both in RAS orientation on the native
grid, and OUT/index.json with the foreground locations of the 3 mm index mapped to 1.5 mm voxels.
Only examinations at 1.5 mm isotropic spacing are accepted; anything else is reported and skipped.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np


def process(args):
    raw, out, cid = args
    try:
        if (out / f"{cid}_lab.npy").exists() and (out / f"{cid}_img.npy").exists():
            return cid, list(np.load(out / f"{cid}_lab.npy", mmap_mode="r").shape), None
        img = nib.as_closest_canonical(nib.load(raw / "Images" / f"{cid}.nii.gz"))
        lab = nib.as_closest_canonical(nib.load(raw / "Masks" / f"{cid}.nii.gz"))
        zooms = img.header.get_zooms()[:3]
        if img.shape != lab.shape or not np.allclose(zooms, 1.5, atol=1e-3):
            return cid, None, f"shape {img.shape} vs {lab.shape}, spacing {zooms}"
        x = np.clip(np.rint(np.asarray(img.dataobj, dtype=np.float32)), -1024, 3071).astype(np.int16)
        y = np.asarray(lab.dataobj).astype(np.uint8)
        for name, arr in (("img", x), ("lab", y)):       # write then rename: never leave a half file
            tmp = out / f"{cid}_{name}.tmp.npy"
            np.save(tmp, arr)
            os.replace(tmp, out / f"{cid}_{name}.npy")
        return cid, list(x.shape), None
    except Exception as e:
        return cid, None, repr(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", type=Path)
    ap.add_argument("data3mm", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    index3 = json.loads((a.data3mm / "index.json").read_text())["cases"]
    todo = [c for c, v in index3.items() if v["split"] in a.splits]
    cases, errors = {}, []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (cid, shape, err) in enumerate(ex.map(process, [(a.raw, a.out, c) for c in sorted(todo)])):
            if err:
                errors.append((cid, err))
                print("SKIPPED", cid, err, flush=True)
                continue
            src = index3[cid]
            # a 3 mm voxel v covers 1.5 mm voxels 2v and 2v+1; clamp for odd native sizes
            locs = {k: [[min(2 * p + 1, s - 1) for p, s in zip(pt, shape)] for pt in pts]
                    for k, pts in src["locs"].items()}
            cases[cid] = {"id": cid, "shape": shape, "split": src["split"], "locs": locs}
            if i % 50 == 0:
                print(i, len(todo), flush=True)
    (a.out / "index.json").write_text(json.dumps({"spacing": 1.5, "cases": cases}))
    print("done", len(cases), "ok", len(errors), "skipped")


if __name__ == "__main__":
    main()
