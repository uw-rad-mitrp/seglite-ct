"""Decide the post-processing on the validation split (3 mm working grid).

    python scripts/tune_postprocess.py DATA3MM WEIGHTS OUT.json

For every structure it measures whether keeping only the largest connected
component improves Dice (the nnU-Net recipe), and it scores a Potts
mean-field MRF at a few strengths.  Writes the per-class verdicts to OUT.json;
copy the "largest_component" list into seglite_ct/postprocess_classes.json
to enable it.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seglite_ct.infer import compute_features, load_model  # noqa: E402
from seglite_ct.labels import CLASSES, NUM_CLASSES  # noqa: E402
from seglite_ct.metrics import dice_per_class  # noqa: E402
from seglite_ct.postprocess import island_mask, mean_field  # noqa: E402
from seglite_ct.preprocess import normalize  # noqa: E402

MRF_WEIGHTS = tuple(float(w) for w in os.environ.get("MRF_WEIGHTS", "0.25,0.5,1.0").split(","))
MODEL = None


def one(args):
    global MODEL
    root, weights, cid = args
    torch.set_num_threads(4)
    if MODEL is None:
        MODEL = load_model(weights, "cpu")
    x = normalize(torch.from_numpy(np.load(Path(root) / f"{cid}_img.npy")))
    gt = np.load(Path(root) / f"{cid}_lab.npy")
    f = compute_features(MODEL, x)
    logits = MODEL.classifier(f)
    lab = logits.argmax(1)[0].numpy().astype(np.uint8)
    base = dice_per_class(lab, gt)[1:].numpy()
    # largest component, judged class by class on that class's own mask
    removed = island_mask(lab, list(CLASSES))
    cleaned = np.where(removed, 0, lab)
    lcc = dice_per_class(cleaned, gt)[1:].numpy()
    frac = np.array([(removed & (lab == c)).sum() / max(1, (lab == c).sum()) for c in CLASSES])
    mrf = {str(w): dice_per_class(mean_field(logits, w).argmax(1)[0].numpy(), gt)[1:].numpy().tolist()
           for w in MRF_WEIGHTS}
    return {"id": cid, "base": base.tolist(), "lcc": lcc.tolist(), "removed_frac": frac.tolist(), "mrf": mrf}


def main():
    root, weights, out = sys.argv[1:4]
    cases = [c["id"] for c in json.loads((Path(root) / "index.json").read_text())["cases"].values()
             if c["split"] == "val"]
    with ProcessPoolExecutor(3) as ex:
        rows = []
        for r in ex.map(one, [(root, weights, c) for c in cases]):
            rows.append(r)
            print(len(rows), r["id"], f"base {np.nanmean(r['base']):.4f} lcc {np.nanmean(r['lcc']):.4f}", flush=True)
    base = np.array([r["base"] for r in rows], dtype=float)
    lcc = np.array([r["lcc"] for r in rows], dtype=float)
    gain = np.nanmean(lcc, 0) - np.nanmean(base, 0)
    # enable where it helps on average and never costs much in any single case
    worst = np.nanmin(lcc - base, 0)
    enabled = [int(c) for c, g, w in zip(CLASSES, gain, worst) if g > 0.001 and w > -0.05]
    chosen = np.where(np.isin(np.arange(1, NUM_CLASSES), enabled)[None], lcc, base)
    summary = {
        "cases": len(rows),
        "dice_base": float(np.nanmean(np.nanmean(base, 0))),
        "dice_lcc_all_classes": float(np.nanmean(np.nanmean(lcc, 0))),
        "dice_lcc_selected": float(np.nanmean(np.nanmean(chosen, 0))),
        "dice_mrf": {w: float(np.nanmean(np.nanmean(np.array([r["mrf"][w] for r in rows], dtype=float), 0)))
                     for w in rows[0]["mrf"]},
        "largest_component": enabled,
        "largest_component_names": [CLASSES[c] for c in enabled],
        "gain_per_class": {CLASSES[c]: float(g) for c, g in zip(CLASSES, gain)},
    }
    Path(out).write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "gain_per_class"}, indent=1))


if __name__ == "__main__":
    main()
