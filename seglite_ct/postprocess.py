"""Optional clean-up of the working-resolution label map.

Two things live here:

* `remove_islands`: keep only the largest connected component of selected
  structures (the ones for which that helped on the validation split, see
  scripts/tune_postprocess.py) and hand the removed voxels to their next-best
  class.
* `mean_field`: a Potts-model Markov random field solved by mean-field
  iterations.  Kept for experiments; it is not used by default because it did
  not help (see README).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_CLASSES_FILE = Path(__file__).with_name("postprocess_classes.json")


def default_classes() -> list[int]:
    """Label ids for which largest-component filtering is enabled."""
    return json.loads(_CLASSES_FILE.read_text())["largest_component"] if _CLASSES_FILE.exists() else []


def island_mask(lab: np.ndarray, classes) -> np.ndarray:
    """Boolean mask of voxels that belong to a non-largest component of one of `classes`."""
    from scipy import ndimage

    removed = np.zeros(lab.shape, dtype=bool)
    boxes = ndimage.find_objects(lab, max_label=int(max(classes, default=0)))
    full = np.ones((3, 3, 3), dtype=bool)
    for c in classes:
        sl = boxes[c - 1] if c - 1 < len(boxes) else None
        if sl is None:
            continue
        m = lab[sl] == c
        cc, n = ndimage.label(m, structure=full)
        if n < 2:
            continue
        keep = np.bincount(cc.ravel())[1:].argmax() + 1
        removed[sl] |= m & (cc != keep)
    return removed


@torch.no_grad()
def remove_islands(model, f: torch.Tensor, lab: torch.Tensor, classes=None) -> torch.Tensor:
    """lab: (X,Y,Z) uint8 labels predicted from features f (1,C,X,Y,Z). Returns the cleaned map."""
    classes = default_classes() if classes is None else list(classes)
    if not classes:
        return lab
    idx = torch.from_numpy(island_mask(lab.cpu().numpy(), classes)).to(lab.device).nonzero()
    if len(idx) == 0:
        return lab
    v = f[0][:, idx[:, 0], idx[:, 1], idx[:, 2]].float()
    logits = torch.addmm(model.classifier.bias.float()[:, None], model.classifier.weight.flatten(1).float(), v)
    old = lab[idx[:, 0], idx[:, 1], idx[:, 2]].long()
    logits[old, torch.arange(len(old), device=lab.device)] = float("-inf")
    lab = lab.clone()
    lab[idx[:, 0], idx[:, 1], idx[:, 2]] = logits.argmax(0).to(torch.uint8)
    return lab


@torch.no_grad()
def mean_field(logits: torch.Tensor, weight: float = 0.5, iters: int = 5) -> torch.Tensor:
    """Potts MRF on (1,K,X,Y,Z) logits: each voxel is pulled towards the labels of its 26 neighbours.

    Q <- softmax(unary + weight * sum_of_neighbour_Q), repeated `iters` times.
    Returns the refined probabilities.
    """
    unary = F.log_softmax(logits.float(), 1)
    q = unary.exp()
    for _ in range(iters):
        msg = F.avg_pool3d(q, 3, 1, 1, count_include_pad=False) * 27 - q
        q = F.softmax(unary + weight * msg, 1)
    return q
