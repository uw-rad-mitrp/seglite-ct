"""Train the 1.5 mm detail stage on top of a trained 3 mm network.

    python -m seglite_ct.train_fine DATA15MM OUT --base runs/w96/last.pt

Phase 1 (--phase1 iterations): only the detail stage is trained, the 3 mm network is frozen.
Phase 2 (the rest of --iters): all weights are trained at a ten-fold lower learning rate.
Each iteration takes a 1.5 mm crop covering the same physical extent as the 3 mm training crop,
derives the 3 mm input from it exactly as the preprocessing does, and applies the detail stage
and the loss to a random sub-crop.  Resumable; stops cleanly on SIGTERM.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import CropDataset, gpu_augment
from .fine import FineSegNet, downsample2, segment_array_fine
from .labels import NUM_CLASSES
from .loss import ce_dice_loss, cldice_loss
from .metrics import dice_per_class
from .model import count_parameters
from .train import OOM, VESSEL_IDS


@torch.no_grad()
def validate(model, root, limit=None):
    model.eval()
    cases = [c for c in json.loads((Path(root) / "index.json").read_text())["cases"].values()
             if c["split"] == "val"][:limit]
    ds = []
    for c in cases:
        vol = np.load(Path(root) / f"{c['id']}_img.npy")
        lab = np.load(Path(root) / f"{c['id']}_lab.npy")
        seg, _ = segment_array_fine(model, vol, (1.5, 1.5, 1.5), "cuda")
        ds.append(dice_per_class(seg, lab)[1:])
    per_class = torch.nanmean(torch.stack(ds), 0)
    return float(torch.nanmean(per_class)), per_class.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--base", type=Path, required=True, help="checkpoint of the trained 3 mm network")
    ap.add_argument("--iters", type=int, default=60000, help="total iterations (phase 1 + phase 2)")
    ap.add_argument("--phase1", type=int, default=20000, help="iterations with the 3 mm network frozen")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--context", type=int, nargs=3, default=(256, 224, 288), help="1.5 mm crop seen by the 3 mm network")
    ap.add_argument("--crop", type=int, nargs=3, default=(192, 160, 192), help="1.5 mm sub-crop for the detail stage")
    ap.add_argument("--detail-width", type=int, default=1, help="width factor of the detail stage (x 8 and 24 channels)")
    ap.add_argument("--detail-blocks", type=int, default=0, help="residual blocks in the detail stage")
    ap.add_argument("--lr1", type=float, default=1e-3)
    ap.add_argument("--lr2", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--cldice", type=float, default=0.3)
    ap.add_argument("--cldice-classes", type=int, default=6)
    ap.add_argument("--fov-prob", type=float, default=0.15)
    ap.add_argument("--val-every", type=int, default=5000)
    ap.add_argument("--val-limit", type=int)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--mem-gb", type=float, default=0)
    ap.add_argument("--stop-at", type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    if a.mem_gb:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2**30 / total))
    torch.backends.cudnn.benchmark = True
    assert all(c % 16 == 0 for c in a.context) and all(c % 2 == 0 for c in a.crop)

    src = torch.load(a.base, map_location="cpu", weights_only=False)
    model = FineSegNet(src["config"], dict(stem_ch=8 * a.detail_width, out_ch=24 * a.detail_width,
                                           blocks=a.detail_blocks)).to(dev)
    base_state = src["ema"] if "ema" in src else src["state_dict"]
    model.base.load_state_dict({k: v.float() for k, v in base_state.items()}, strict=False)
    ema = copy.deepcopy(model).requires_grad_(False)
    scaler = torch.amp.GradScaler()

    def make_opt(phase):
        params = model.detail.parameters() if phase == 1 else model.parameters()
        return torch.optim.AdamW(params, lr=a.lr1 if phase == 1 else a.lr2, weight_decay=a.wd)

    start, best = 0, 0.0
    ckpt = a.out / "last.pt"
    if ckpt.exists():
        s = torch.load(ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(s["model"]); ema.load_state_dict(s["ema"]); scaler.load_state_dict(s["scaler"])
        start, best = s["it"], s["best"]
    phase = 1 if start < a.phase1 else 2
    opt = make_opt(phase)
    if ckpt.exists() and s.get("phase") == phase:
        opt.load_state_dict(s["opt"])
    log = open(a.out / "train.log", "a")

    def say(*args):
        line = " ".join(str(x) for x in args)
        print(line, flush=True)
        log.write(line + "\n"); log.flush()

    say(f"params {count_parameters(model) / 1e6:.2f}M (detail {count_parameters(model.detail) / 1e6:.3f}M)  "
        f"start {start}  args {vars(a)}")
    pre = tuple(int(math.ceil(c * 1.125 / 16) * 16) for c in a.context)
    loader = DataLoader(CropDataset(a.data, "train", crop=pre, length=(a.iters - start) * a.batch),
                        batch_size=a.batch, num_workers=a.workers, drop_last=True,
                        persistent_workers=True, prefetch_factor=2)
    vessels = torch.tensor(VESSEL_IDS, device=dev)

    def save(path, it):
        tmp = path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(), "it": it, "best": best, "phase": phase,
                    "config": model.config}, tmp)
        tmp.replace(path)

    def step(x, y):
        x, y = gpu_augment(x.to(dev, non_blocking=True), y.to(dev, non_blocking=True), tuple(a.context),
                           fov_prob=a.fov_prob)
        # the sub-crop is placed so that the centre of the context crop, where the sampled structure
        # lies, falls in its middle half
        off = [2 * int(torch.randint(max(0, c // 2 - 3 * s // 4) // 2, min(c - s, c // 2 - s // 4) // 2 + 1, ()))
               for c, s in zip(a.context, a.crop)]
        sub = (slice(None), slice(None)) + tuple(slice(o, o + s) for o, s in zip(off, a.crop))
        ysub = y[(slice(None),) + sub[2:]]
        with torch.autocast("cuda", dtype=torch.float16):
            x3 = downsample2(x)
            if phase == 1:
                with torch.no_grad():
                    f3 = model.base.features(x3)
                aux = x.new_zeros(())
            else:
                f3, trunk = model.base.features(x3, return_trunk=True)
                aux = F.cross_entropy(model.base.aux(trunk).float(), y[:, 4::8, 4::8, 4::8])
            # upsample only the part of the 3 mm features under the sub-crop (one voxel of margin)
            lo = [max(0, o // 2 - 1) for o in off]
            hi = [min(n, o // 2 + s // 2 + 1) for o, s, n in zip(off, a.crop, f3.shape[2:])]
            ctx = F.interpolate(f3[:, :, lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], scale_factor=2, mode="trilinear",
                                align_corners=False)
            ctx = ctx[(slice(None), slice(None)) + tuple(slice(o - 2 * l, o - 2 * l + s)
                                                         for o, l, s in zip(off, lo, a.crop))]
            feat = model.detail.features(x[sub], ctx)
            keep = vessels[torch.randperm(len(vessels), device=dev)[:a.cldice_classes]] if a.cldice else None
            loss, ce, dl, probs = ce_dice_loss(model.detail.classifier, feat, ysub, NUM_CLASSES, keep_ids=keep)
            total = loss + 0.4 * aux
            if a.cldice:
                total = total + a.cldice * cldice_loss(probs, (ysub[:, None] == keep.view(1, -1, 1, 1, 1)).float())
        opt.zero_grad(set_to_none=True)
        scaler.scale(total).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()
        return loss, ce, dl, aux

    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    t0, run = time.time(), {}
    model.train()
    for it, (x, y) in enumerate(loader, start + 1):
        if phase == 1 and it > a.phase1:                       # unfreeze the 3 mm network
            phase = 2
            opt = make_opt(2)
            say(f"it {it}: phase 2, training all weights at lr {a.lr2:g}")
        p0, p1, peak = (0, a.phase1, a.lr1) if phase == 1 else (a.phase1, a.iters, a.lr2)
        frac = (it - p0) / max(1, p1 - p0)
        lr = peak * min(1.0, (it - p0) / a.warmup) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
        for g in opt.param_groups:
            g["lr"] = lr
        while True:
            try:
                loss, ce, dl, aux = step(x, y)
                break
            except OOM as e:
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                say(f"it {it}: GPU error ({str(e)[:300]!r}), retrying in 60s")
                if stop:                                   # asked to yield while waiting for memory
                    say(f"it {it}: stopped on request while waiting for GPU memory")
                    sys.exit(3)
                time.sleep(60)
        with torch.no_grad():
            decay = min(0.999, (1 + it) / (10 + it))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - decay)
        for k, v in (("loss", loss), ("ce", ce), ("dice", dl), ("aux", aux)):
            run[k] = 0.98 * run.get(k, float(v)) + 0.02 * float(v)
        if stop:
            save(ckpt, it)
            say(f"it {it}: stopped on request, checkpoint saved")
            sys.exit(3)
        if it % a.log_every == 0:
            say(f"it {it} phase {phase} lr {lr:.2e} " + " ".join(f"{k} {v:.4f}" for k, v in run.items())
                + f" {(time.time() - t0) / a.log_every:.3f}s/it mem {torch.cuda.max_memory_allocated() / 2**30:.2f}G")
            t0 = time.time()
        if it % 500 == 0:
            save(ckpt, it)
        last = it >= a.iters or (a.stop_at and it >= a.stop_at)
        if it % a.val_every == 0 or last:
            torch.cuda.empty_cache()
            try:
                score, per_class = validate(ema, a.data, a.val_limit)
                say(f"VAL it {it} ema_dice {score:.4f}")
                if score > best:
                    best = score
                    save(a.out / "best.pt", it)
                (a.out / "val_per_class.json").write_text(
                    json.dumps({"it": it, "dice": score, "per_class": per_class}))
            except OOM as e:
                say(f"it {it}: validation skipped ({str(e)[:200]!r})")
            model.train()
            save(ckpt, it)
            torch.cuda.empty_cache()
            t0 = time.time()
        if last:
            break
    say("finished", best)


if __name__ == "__main__":
    main()
