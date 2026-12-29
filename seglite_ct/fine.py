"""The 1.5 mm model: a detail stage on top of the 3 mm network.

    CT at 1.5 mm ── conv 3^3 (8 ch) ──────────────┐
    3 mm network ── 24-ch features ── upsample ───┴─ concat ── conv 3^3 (24 ch) ── 1x1x1 ── 118 classes

Larger members of the family multiply the two widths by a factor and add residual
blocks after the fusion.  The stage has no normalisation layer, so it has a fixed
receptive field and no dependence on the field of view: at inference it is evaluated
slab by slab along X with a halo, which gives exactly the result of a single pass
while only ever holding one slab of 118 logits.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .labels import NUM_CLASSES
from .model import DilatedSegNet
from .preprocess import normalize, resample_image, target_shape

FINE_SPACING = 1.5


class ResBlock(nn.Module):
    """x + conv(lrelu(conv(x))), no normalisation; the second convolution starts at zero."""

    def __init__(self, ch: int):
        super().__init__()
        self.c1 = nn.Conv3d(ch, ch, 3, padding=1)
        self.c2 = nn.Conv3d(ch, ch, 3, padding=1)
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)

    def forward(self, x):
        return F.leaky_relu(x + self.c2(F.leaky_relu(self.c1(x), 0.01)), 0.01)


class DetailStage(nn.Module):
    """`stem_ch` and `out_ch` set the width, `blocks` the number of residual blocks after the fusion.
    The defaults (8, 24, 0) are the smallest stage; the capacity sweep multiplies both widths by a factor."""

    def __init__(self, feat_ch: int = 24, stem_ch: int = 8, out_ch: int = 24, num_classes: int = NUM_CLASSES,
                 blocks: int = 0):
        super().__init__()
        self.config = dict(feat_ch=feat_ch, stem_ch=stem_ch, out_ch=out_ch, num_classes=num_classes, blocks=blocks)
        self.stem = nn.Sequential(nn.Conv3d(1, stem_ch, 3, padding=1), nn.LeakyReLU(0.01, inplace=True))
        self.fuse = nn.Sequential(nn.Conv3d(feat_ch + stem_ch, out_ch, 3, padding=1), nn.LeakyReLU(0.01, inplace=True))
        self.blocks = nn.ModuleList(ResBlock(out_ch) for _ in range(blocks))
        self.classifier = nn.Conv3d(out_ch, num_classes, 1)
        self.halo = 2 + 2 * blocks          # voxels of context needed on each side of a slab

    def features(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """x: (B,1,X,Y,Z) image at 1.5 mm; context: (B,C,X,Y,Z) 3 mm features upsampled to the same grid."""
        f = self.fuse(torch.cat([context, self.stem(x)], 1))
        for b in self.blocks:               # checkpointed in training: one block's activations at a time
            f = checkpoint(b, f, use_reentrant=False) if self.training and f.requires_grad else b(f)
        return f

    def forward(self, x, context):
        return self.classifier(self.features(x, context))


class FineSegNet(nn.Module):
    """3 mm context network + 1.5 mm detail stage."""

    def __init__(self, base_config: dict, detail_config: dict | None = None):
        super().__init__()
        self.base = DilatedSegNet(**base_config)
        self.detail = DetailStage(**(detail_config or {}))
        self.config = dict(base_config=self.base.config, detail_config=self.detail.config)


def downsample2(x: torch.Tensor) -> torch.Tensor:
    """1.5 mm -> 3 mm exactly as `resample_image` does for a two-fold reduction of an even-sized volume:
    Gaussian (sigma 0.5 voxel) then the mean of each 2x2x2 block."""
    k = torch.tensor([math.exp(-0.5 * (i / 0.5) ** 2) for i in (-2, -1, 0, 1, 2)], device=x.device, dtype=x.dtype)
    k = k / k.sum()
    for ax in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + ax] = 5
        pad = [0, 0, 0, 0, 0, 0]
        pad[2 * (2 - ax)] = pad[2 * (2 - ax) + 1] = 2
        x = F.conv3d(F.pad(x, pad, mode="replicate"), k.view(shape).expand(1, 1, *shape[2:]))
    return F.avg_pool3d(x, 2)


def _axis_weights(n_out: int, n_in: int, device):
    """Indices of the two neighbours and the weight of the second, for each of `n_out` output positions."""
    s = ((torch.arange(n_out, device=device, dtype=torch.float32) + 0.5) * (n_in / n_out) - 0.5).clamp_(0, n_in - 1)
    i0 = s.floor().long()
    return i0, (i0 + 1).clamp_(max=n_in - 1), s - i0


def _lerp(x: torch.Tensor, ax: int, i0: torch.Tensor, i1: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    shape = [1] * x.dim()
    shape[ax] = -1
    return torch.lerp(x.index_select(ax, i0), x.index_select(ax, i1), w.view(shape))


@torch.no_grad()
def detail_labels(detail: DetailStage, f3: torch.Tensor, x15: torch.Tensor, device="cuda",
                  slab_voxels: float = 1.5e6) -> torch.Tensor:
    """Labels of the detail stage on the 1.5 mm grid, slab by slab along X (uint8, on the CPU).

    f3: (1,C,fx,fy,fz) features of the 3 mm network; x15: normalised (X,Y,Z) volume at 1.5 mm, on the CPU.
    Without a GPU the features are interpolated to each slab one axis at a time (trilinear interpolation is
    separable) and the 1x1x1 classifier is applied as one matrix product with voxels as rows.  This gives the
    result of `grid_sample` followed by the convolution, which is what runs on a GPU, in about half the time.
    """
    nx, ny, nz = x15.shape
    fx, fy, fz = f3.shape[2:]
    out = torch.empty((nx, ny, nz), dtype=torch.uint8)
    halo = detail.halo
    step = max(1, int(slab_voxels * 24 / detail.config["out_ch"] // (ny * nz)))
    slabs = [(x0, min(nx, x0 + step), max(0, x0 - halo), min(nx, min(nx, x0 + step) + halo)) for x0 in range(0, nx, step)]

    if device == "cpu":
        ax_x, ax_y, ax_z = (_axis_weights(n, m, device) for n, m in ((nx, fx), (ny, fy), (nz, fz)))
        weight = detail.classifier.weight.flatten(1).t().contiguous()      # (C, classes)
        for x0, x1, a0, a1 in slabs:                        # rows a0:a1 include the halo
            i0, i1, w = (v[a0:a1] for v in ax_x)
            lo, hi = int(i0[0]), int(i1[-1]) + 1
            ctx = _lerp(_lerp(f3[:, :, lo:hi].float(), 4, *ax_z), 3, *ax_y)
            ctx = _lerp(ctx, 2, i0 - lo, i1 - lo, w)
            f = detail.features(x15[a0:a1][None, None], ctx)[0, :, x0 - a0:x1 - a0]
            del ctx
            logits = torch.addmm(detail.classifier.bias, f.permute(1, 2, 3, 0).reshape(-1, f.shape[0]), weight)
            out[x0:x1] = logits.argmax(1).to(torch.uint8).view(x1 - x0, ny, nz)
        return out

    def src(n_out, n_in):       # centre of output voxel o in input index space (align_corners=False)
        return (torch.arange(n_out, device=device, dtype=torch.float32) + 0.5) * (n_in / n_out) - 0.5

    sx = src(nx, fx)
    gy = (src(ny, fy) + 0.5) * (2.0 / fy) - 1.0
    gz = (src(nz, fz) + 0.5) * (2.0 / fz) - 1.0
    for x0, x1, a0, a1 in slabs:
        s = sx[a0:a1]
        lo = max(0, int(math.floor(float(s[0]))))
        hi = max(lo + 1, min(fx, int(math.ceil(float(s[-1]))) + 1))
        gx = (s - lo + 0.5) * (2.0 / (hi - lo)) - 1.0
        grid = torch.stack(torch.broadcast_tensors(gz[None, None, :], gy[None, :, None], gx[:, None, None]), -1)[None]
        ctx = F.grid_sample(f3[:, :, lo:hi].float(), grid, mode="bilinear", padding_mode="border",
                            align_corners=False)
        img = x15[a0:a1].to(device)[None, None]
        with torch.autocast("cuda", dtype=torch.float16):
            logits = detail(img, ctx)[:, :, x0 - a0:x1 - a0]
            out[x0:x1] = logits.argmax(1)[0].to(torch.uint8).cpu()
    return out


def segment_array_fine(model: FineSegNet, vol: np.ndarray, spacing, device="cuda", slab_voxels: float = 1.5e6,
                       crop: bool = True):
    """vol: (X,Y,Z) HU array in RAS orientation -> uint8 labels on the same grid, and timings.
    With `crop`, the network sees only the bounding box of the body (see preprocess.body_box)."""
    if crop:
        from .preprocess import run_in_body_box
        return run_in_body_box(lambda v, sp: _segment_array_fine(model, v, sp, device, slab_voxels), vol, spacing)
    return _segment_array_fine(model, vol, spacing, device, slab_voxels)


@torch.no_grad()
def _segment_array_fine(model: FineSegNet, vol: np.ndarray, spacing, device="cuda", slab_voxels: float = 1.5e6):
    """vol: (X,Y,Z) HU array in RAS orientation -> uint8 labels on the same grid, and timings.

    The volume is brought to 1.5 mm if it is not there already, the 3 mm network gives context
    features in one pass, and the detail stage runs in slabs over the 1.5 mm grid.
    """
    import time

    from .infer import compute_features

    t, t0 = {}, time.time()
    native = tuple(vol.shape)
    shape15 = target_shape(native, spacing, FINE_SPACING)
    v = torch.from_numpy(np.ascontiguousarray(vol))
    if shape15 != native:
        x15 = resample_image(v, shape15, "cpu")
    else:
        x15 = v.float()
    shape3 = target_shape(shape15, (FINE_SPACING,) * 3)
    x3 = normalize(resample_image(x15, shape3, device))
    x15 = normalize(x15)                                    # stays on the CPU; slabs are moved as needed
    t["resample"] = time.time() - t0
    t0 = time.time()
    f3 = compute_features(model.base, x3)
    del x3
    if device != "cpu":
        torch.cuda.synchronize()
    t["network"] = time.time() - t0
    t0 = time.time()

    out = detail_labels(model.detail, f3, x15, device, slab_voxels)
    if shape15 != native:       # other native spacings: nearest-neighbour back to the input grid
        idx = [((torch.arange(n) + 0.5) * (m / n)).long().clamp_(max=m - 1) for n, m in zip(native, shape15)]
        out = out[idx[0]][:, idx[1]][:, :, idx[2]]
    t["detail"] = time.time() - t0
    return out.numpy(), t
