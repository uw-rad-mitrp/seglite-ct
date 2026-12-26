"""Trained weights from the Hugging Face Hub (https://huggingface.co/mitrp/seglite-ct).

    from seglite_ct.hub import from_pretrained
    model = from_pretrained("3mm")          # or "1.5mm"

The files are downloaded once and kept in the Hugging Face cache.
"""
from __future__ import annotations

REPO = "mitrp/seglite-ct"
FILES = {"3mm": "seglite_ct_3mm.pt", "1.5mm": "seglite_ct_1p5mm_adapter.pt"}


def download_weights(model: str = "3mm") -> str:
    """Path of the weights file of `model` ("3mm" or "1.5mm"), downloaded if not yet in the cache."""
    from huggingface_hub import hf_hub_download

    if model not in FILES:
        raise ValueError(f"unknown model {model!r}; choose from {sorted(FILES)}")
    hf_hub_download(REPO, "config.json")    # the repository's description of the models; the Hub counts downloads by it
    return hf_hub_download(REPO, FILES[model])


def from_pretrained(model: str = "3mm", device: str = "cuda"):
    """Download (if needed) and load SegLite-CT "3mm" or "1.5mm"."""
    from .infer import load_model

    return load_model(download_weights(model), device)
