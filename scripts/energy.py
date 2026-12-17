#!/usr/bin/env python3
"""GPU energy per examination: reads the NVML energy counter before and after each inference call.

usage: energy.py DIR_OF_NIFTI OUT.json [--models dc3 dc15 ts3 ts15] [--limit 10]
The first examination of each model is run twice and its first run discarded (warm-up).
"""
import argparse
import ctypes
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

nv = ctypes.CDLL("libnvidia-ml.so.1")
assert nv.nvmlInit_v2() == 0
H = ctypes.c_void_p()
assert nv.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(H)) == 0


def joules() -> float:
    e = ctypes.c_ulonglong()
    assert nv.nvmlDeviceGetTotalEnergyConsumption(H, ctypes.byref(e)) == 0
    return e.value / 1000.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("out")
    p.add_argument("--models", nargs="+", default=["dc3", "dc15", "ts3", "ts15"])
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--weights-3mm", default="weights/seglite_ct_3mm.pt")
    p.add_argument("--weights-15mm", default="weights/seglite_ct_1p5mm_adapter.pt")
    a = p.parse_args()
    import torch
    from external_validation import make_runners

    cases = sorted(Path(a.input).glob("*.nii.gz"))[: a.limit]
    e0, t0 = joules(), time.time()
    time.sleep(20)
    idle_w = (joules() - e0) / (time.time() - t0)
    out = {"gpu": torch.cuda.get_device_name(0), "idle_w": idle_w, "cases": [c.name for c in cases], "models": {}}
    print(f"idle {idle_w:.1f} W", flush=True)
    runners = make_runners("cuda", a.weights_3mm, a.weights_15mm)
    for m in a.models:
        run = runners[m]
        run(str(cases[0]))
        torch.cuda.synchronize()
        rows = []
        for c in cases:
            e0, t0 = joules(), time.time()
            run(str(c))
            torch.cuda.synchronize()
            dt, de = time.time() - t0, joules() - e0
            rows.append({"id": c.name, "time": dt, "joules": de})
            print(f"  {m} {c.name}: {dt:.2f} s  {de:.0f} J  {de/dt:.0f} W", flush=True)
        wh = [r["joules"] / 3600 for r in rows]
        out["models"][m] = {"rows": rows, "median_wh": statistics.median(wh), "mean_wh": statistics.mean(wh),
                            "median_s": statistics.median(r["time"] for r in rows),
                            "mean_w": sum(r["joules"] for r in rows) / sum(r["time"] for r in rows)}
        print(f"{m}: median {out['models'][m]['median_wh']:.3f} Wh, mean {out['models'][m]['mean_wh']:.3f} Wh, "
              f"median {out['models'][m]['median_s']:.2f} s, mean power {out['models'][m]['mean_w']:.0f} W", flush=True)
        Path(a.out).write_text(json.dumps(out, indent=1))
        time.sleep(15)


if __name__ == "__main__":
    main()
