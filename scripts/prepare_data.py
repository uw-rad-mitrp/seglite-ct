"""Build the 3 mm training cache from the TotalSegmentator CT dataset.

Input  (the "CT-Lite" layout: one merged label map per case):
    RAW/Images/<id>.nii.gz, RAW/Masks/<id>.nii.gz, RAW/meta.csv
Output:
    OUT/<id>_img.npy  int16 HU,  RAS, 3 mm
    OUT/<id>_lab.npy  uint8 labels
    OUT/index.json    split, shape and a few voxel locations per class per case
"""
import argparse
import csv
import json
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seglite_ct.preprocess import SPACING, resample_image, resample_labels, target_shape  # noqa: E402


def find(raw: Path, kind: str, cid: str) -> Path:
    for pat in (f"{kind}/{cid}.nii.gz", f"{kind}/{cid}_0000.nii.gz"):
        if (raw / pat).exists():
            return raw / pat
    hits = list((raw / kind).glob(f"{cid}*.nii.gz"))
    if not hits:
        raise FileNotFoundError(f"{kind}/{cid}")
    return hits[0]


def process(args):
    raw, out, cid = args
    torch.set_num_threads(2)
    try:
        if (out / f"{cid}_lab.npy").exists() and (out / f"{cid}.json").exists():
            return json.loads((out / f"{cid}.json").read_text())
        img = nib.as_closest_canonical(nib.load(find(raw, "Images", cid)))
        lab = nib.as_closest_canonical(nib.load(find(raw, "Masks", cid)))
        if img.shape != lab.shape:
            return {"id": cid, "error": f"shape mismatch {img.shape} vs {lab.shape}"}
        shape = target_shape(img.shape, img.header.get_zooms()[:3])
        x = resample_image(torch.from_numpy(np.asarray(img.dataobj, dtype=np.float32)), shape)
        x = x.round().clamp(-1024, 3071).short().numpy()
        y = resample_labels(torch.from_numpy(np.asarray(lab.dataobj).astype(np.uint8)), shape).numpy()
        rng = np.random.default_rng(zlib.crc32(cid.encode()))
        locs = {}
        for c in np.unique(y):
            if c == 0:
                continue
            idx = np.argwhere(y == c)
            locs[int(c)] = idx[rng.choice(len(idx), min(len(idx), 20), replace=False)].tolist()
        np.save(out / f"{cid}_img.npy", x)
        np.save(out / f"{cid}_lab.npy", y)
        info = {"id": cid, "shape": list(shape), "locs": locs}
        (out / f"{cid}.json").write_text(json.dumps(info))
        return info
    except Exception as e:  # keep going, report at the end
        return {"id": cid, "error": repr(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.raw / "meta.csv", encoding="utf-8-sig") as f:
        meta = {r["image_id"]: r["split"] for r in csv.DictReader(f, delimiter=";")}
    cases, errors = {}, []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, info in enumerate(ex.map(process, [(a.raw, a.out, c) for c in sorted(meta)])):
            if "error" in info:
                errors.append(info)
                print("ERROR", info, flush=True)
            else:
                info["split"] = meta[info["id"]]
                cases[info["id"]] = info
            if i % 50 == 0:
                print(i, len(meta), flush=True)
    (a.out / "index.json").write_text(json.dumps({"spacing": SPACING, "cases": cases}))
    print("done", len(cases), "ok", len(errors), "errors")
    os._exit(0)


if __name__ == "__main__":
    main()
