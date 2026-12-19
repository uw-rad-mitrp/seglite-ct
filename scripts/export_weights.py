"""Turn a training checkpoint into the small inference file (EMA weights, fp16, no aux head).

    python scripts/export_weights.py runs/w128/last.pt weights/seglite_ct_3mm.pt
"""
import sys
from pathlib import Path

import torch

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
s = torch.load(src, map_location="cpu", weights_only=False)
state = {k: v.half() for k, v in s["ema"].items() if not (k.startswith("aux.") or k.startswith("base.aux."))}
dst.parent.mkdir(parents=True, exist_ok=True)
torch.save({"config": s["config"], "state_dict": state, "iteration": s["it"], "val_dice": s["best"]}, dst)
print(f"{dst}: {dst.stat().st_size / 2**20:.1f} MiB, iteration {s['it']}, val dice {s['best']:.4f}")
