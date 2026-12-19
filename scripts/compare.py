"""Compare two result files from evaluate.py (e.g. the original vs. the compact model).

    python scripts/compare.py results/teacher_fast.json results/small.json
"""
import json
import sys

import numpy as np

a, b = (json.load(open(p)) for p in sys.argv[1:3])
names = a["classes"]
ids = sorted(set(a["cases"]) & set(b["cases"]))


def table(r):
    return np.array([r["cases"][i]["dice"] for i in ids], dtype=float)


da, db = table(a), table(b)
ca, cb = np.nanmean(da, 0), np.nanmean(db, 0)
print(f"cases: {len(ids)}")
print(f"mean Dice over classes:   A {np.nanmean(ca):.4f}   B {np.nanmean(cb):.4f}   diff {np.nanmean(cb) - np.nanmean(ca):+.4f}")
print(f"median Dice over classes: A {np.nanmedian(ca):.4f}   B {np.nanmedian(cb):.4f}")
if all(r["cases"][i].get("nsd") for r in (a, b) for i in ids):
    na = np.nanmean(np.array([a["cases"][i]["nsd"] for i in ids], dtype=float), 0)
    nb = np.nanmean(np.array([b["cases"][i]["nsd"] for i in ids], dtype=float), 0)
    print(f"mean surface Dice over classes: A {np.nanmean(na):.4f}   B {np.nanmean(nb):.4f}   diff {np.nanmean(nb) - np.nanmean(na):+.4f}")
else:
    na = nb = None
for key, label in (("time", "seconds per scan (median)"), ("mem_alloc_gb", "peak GPU GiB allocated (max)"),
                   ("mem_reserved_gb", "peak GPU GiB reserved (max)")):
    va = [a["cases"][i][key] for i in ids[1:] if a["cases"][i][key] is not None]
    vb = [b["cases"][i][key] for i in ids[1:] if b["cases"][i][key] is not None]
    f = np.median if key == "time" else np.max
    print(f"{label}: A {f(va) if va else float('nan'):.2f}   B {f(vb) if vb else float('nan'):.2f}")
order = np.argsort(cb - ca)
print("\nlargest losses (B - A):")
for k in order[:12]:
    print(f"  {names[k]:32s} {ca[k]:.3f} -> {cb[k]:.3f}  ({cb[k] - ca[k]:+.3f})")
print("largest gains (B - A):")
for k in order[::-1][:8]:
    print(f"  {names[k]:32s} {ca[k]:.3f} -> {cb[k]:.3f}  ({cb[k] - ca[k]:+.3f})")
groups = {"organs": range(0, 24), "vertebrae+sacrum": range(24, 50), "cardiovascular": range(50, 68),
          "bones (other)": list(range(68, 78)) + [90, 115, 116], "muscles": range(79, 89), "ribs": range(91, 115)}
print("\nby group:")
for g, idx in groups.items():
    idx = list(idx)
    extra = f"   | surface Dice A {np.nanmean(na[idx]):.3f}   B {np.nanmean(nb[idx]):.3f}" if na is not None else ""
    print(f"  {g:18s} Dice A {np.nanmean(ca[idx]):.3f}   B {np.nanmean(cb[idx]):.3f}{extra}")
