"""Shared helpers for the external-server tools: finding examinations, safe file handling, system checks.

Nothing in here needs a GPU.  pydicom / dicom2nifti / nibabel are imported only where they are used.
"""
import csv
import json
import os
import shutil
import signal
import sys
import time
from pathlib import Path

MIN_SLICES = 20


def log(*x):
    print(time.strftime("[%H:%M:%S]"), *x, flush=True)


def die(msg):
    """Stop for a reason that restarting will not fix (exit code 2, which run_external.py does not retry)."""
    print("CANNOT CONTINUE: " + str(msg), flush=True)
    sys.exit(2)


# ------------------------------------------------------------------------------------------ safe files

def write_json(path: Path, obj):
    """Write atomically: an interrupted run never leaves a half-written file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


def read_json(path: Path, default=None):
    """Read a JSON file; a missing or damaged file gives `default` instead of an exception."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def read_jsonl(path: Path):
    out = []
    try:
        for line in Path(path).read_text().splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass                                   # a line cut off by a crash
    except OSError:
        pass
    return out


def free_gb(path: Path) -> float:
    p = Path(path)
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free / 2**30


class Lock:
    """One run per output directory.  A lock left by a dead process is taken over."""

    def __init__(self, directory: Path, name=".lock"):
        self.path = Path(directory) / name

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        old = read_json(self.path, {})
        pid = old.get("pid")
        if pid and pid != os.getpid():
            try:
                os.kill(pid, 0)
                die(f"another run (process {pid}) is already using {self.path.parent}; "
                         f"wait for it, stop it, or choose another output directory")
            except ProcessLookupError:
                pass                                   # stale lock
            except PermissionError:
                die(f"another user's run (process {pid}) is using {self.path.parent}")
        write_json(self.path, {"pid": os.getpid(), "started": time.time()})
        return self

    def __exit__(self, *exc):
        if read_json(self.path, {}).get("pid") == os.getpid():
            self.path.unlink(missing_ok=True)


def terminate_as_interrupt():
    """Make `kill` behave like Ctrl-C so the run stops between steps with its state saved."""
    owner = os.getpid()

    def handler(*_):
        if os.getpid() != owner:
            # A helper process started by a model inherits this handler.  It must die on SIGTERM as usual:
            # otherwise the pool that owns it waits for ever when it shuts the helper down.
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            os.kill(os.getpid(), signal.SIGTERM)
            return
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, handler)


# ------------------------------------------------------------------------------------- finding the data

def is_nifti(p: Path) -> bool:
    return p.is_file() and p.name.endswith((".nii", ".nii.gz")) and not p.name.startswith(".")


def _dicom_series(folder: Path, min_slices: int):
    """Group the DICOM files directly inside `folder` into CT series.  Returns (series, notes)."""
    import pydicom
    tags = ["SeriesInstanceUID", "StudyInstanceUID", "Modality", "ImageType", "SliceThickness",
            "NumberOfFrames", "SOPClassUID"]
    groups, notes, unreadable = {}, [], 0
    for f in sorted(q for q in folder.iterdir() if q.is_file() and not q.name.startswith(".")):
        if is_nifti(f) or f.name.upper() == "DICOMDIR" or f.suffix.lower() in (".json", ".txt", ".csv", ".xml", ".pdf", ".png", ".jpg"):
            continue
        try:
            ds = pydicom.dcmread(str(f), stop_before_pixels=True, specific_tags=tags)
            uid = str(ds.SeriesInstanceUID)
        except Exception:
            unreadable += 1
            continue
        g = groups.setdefault(uid, {"files": [], "study": str(ds.get("StudyInstanceUID", "")),
                                    "modality": str(ds.get("Modality", "")),
                                    "image_type": [str(v).upper() for v in (ds.get("ImageType") or [])],
                                    "thickness": float(ds.get("SliceThickness") or 0) or None, "frames": 0})
        g["files"].append(str(f))
        g["frames"] += int(ds.get("NumberOfFrames", 1) or 1)
    series = []
    for uid, g in groups.items():
        why = None
        if g["modality"] != "CT":
            why = f"modality {g['modality'] or 'unknown'}, not CT"
        elif "LOCALIZER" in g["image_type"]:
            why = "localizer"
        elif g["frames"] < min_slices:
            why = f"only {g['frames']} slices"
        if why:
            notes.append(f"{folder}: skipped a series ({why})")
        else:
            series.append(g)
    if unreadable and not groups:
        notes.append(f"{folder}: {unreadable} files, none readable as DICOM")
    return series, notes


def discover(inp: Path, min_slices=MIN_SLICES, all_series=False):
    """Find every examination under `inp`.

    Returns (cases, notes).  A case is {"kind": "nifti", "source": path} or {"kind": "dicom", "source":
    folder, "files": [...]}.  NIfTI files are found at any depth.  Every folder that holds DICOM files
    is read header by header and split into series; non-CT series, localizers and series with fewer than
    `min_slices` slices are skipped, and unless `all_series` is set only one series per study is kept
    (the one with the most slices among those no thicker than 5 mm), so that an examination is counted once.
    """
    inp = Path(inp)
    notes = []
    if inp.is_file() and not is_nifti(inp):               # a list file
        cases = []
        for line in inp.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            c, n = discover(Path(line), min_slices, all_series)
            if not c:
                n.append(f"{line}: nothing usable found")
            cases += c
            notes += n
        return cases, notes
    if is_nifti(inp):
        return [{"kind": "nifti", "source": str(inp)}], notes
    if not inp.is_dir():
        return [], [f"{inp}: not found"]
    cases, by_study = [], {}
    for root, dirs, files in os.walk(inp, followlinks=True):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        root = Path(root)
        nif = sorted(root / f for f in files if is_nifti(root / f))
        cases += [{"kind": "nifti", "source": str(p)} for p in nif]
        others = [f for f in files if not (root / f).name.endswith((".nii", ".nii.gz")) and not f.startswith(".")]
        if not others:
            continue
        try:
            series, n = _dicom_series(root, min_slices)
        except ImportError:
            notes.append(f"{root}: holds non-NIfTI files but pydicom is not installed; skipped")
            continue
        notes += n
        for g in series:
            c = {"kind": "dicom", "source": str(root), "files": g["files"], "slices": g["frames"],
                 "thickness": g["thickness"]}
            if all_series or not g["study"]:
                cases.append(c)
            else:
                by_study.setdefault(g["study"], []).append(c)
    for study, cs in by_study.items():
        thin = [c for c in cs if (c["thickness"] or 0) <= 5.0] or cs
        best = max(thin, key=lambda c: c["slices"])
        cases.append(best)
        if len(cs) > 1:
            notes.append(f"{best['source']}: study has {len(cs)} CT series; kept the one with {best['slices']} "
                         f"slices (use --all-series to keep all)")
    cases.sort(key=lambda c: (c["source"], c.get("slices", 0)))
    return cases, notes


def prepare_cases(inp: Path, cache: Path, limit=None, min_slices=MIN_SLICES, all_series=False, rescan=False):
    """Discover the examinations once and give each a stable id (ext0001, ...).

    The list is kept in cache/cases.json so that every tool, and every restart, sees the same ids.  The
    mapping to paths is also written to cache/case_map.csv.  Both stay on this server.
    """
    cache = Path(cache)
    (cache / "nifti").mkdir(parents=True, exist_ok=True)
    state = read_json(cache / "cases.json") if not rescan else None
    if not state or state.get("input") != str(Path(inp).resolve()):
        cases, notes = discover(inp, min_slices, all_series)
        old = {json.dumps([c["source"], c.get("files", [])[:1]]): c["id"] for c in (state or {}).get("cases", [])}
        used = set(old.values())
        n = 0
        for c in cases:
            key = json.dumps([c["source"], c.get("files", [])[:1]])
            if key in old:
                c["id"] = old[key]
            else:
                n += 1
                while f"ext{n:04d}" in used:
                    n += 1
                c["id"] = f"ext{n:04d}"
                used.add(c["id"])
        state = {"input": str(Path(inp).resolve()), "cases": cases, "notes": notes}
        write_json(cache / "cases.json", state)
        with open(cache / "case_map.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "kind", "source", "slices"])
            w.writerows((c["id"], c["kind"], c["source"], c.get("slices", "")) for c in cases)
    cases = state["cases"][:limit] if limit else state["cases"]
    return cases, state.get("notes", [])


def dicom_meta(first_file: str) -> dict:
    """A few acquisition fields for the cohort table.  No names, dates, identifiers or UIDs."""
    fields = ["Manufacturer", "ManufacturerModelName", "KVP", "SliceThickness", "ConvolutionKernel",
              "PatientSex", "BodyPartExamined"]
    try:
        import pydicom
        ds = pydicom.dcmread(first_file, stop_before_pixels=True, force=True)
        meta = {k: str(ds.get(k)) for k in fields if ds.get(k) not in (None, "")}
        age = str(ds.get("PatientAge", "")).strip()
        if age[:3].isdigit() and age.upper().endswith("Y"):
            meta["age_years"] = min(int(age[:3]), 90)    # 90 means 90 or older
        meta["contrast_agent_recorded"] = bool(str(ds.get("ContrastBolusAgent", "")).strip())
        return meta
    except Exception:
        return {}


def to_nifti(case: dict, cache: Path):
    """Return (path of a NIfTI file for this case, metadata, warnings).  Converts DICOM once."""
    import nibabel as nib
    import numpy as np
    dst = Path(cache) / "nifti" / f"{case['id']}.nii.gz"
    meta, warn = {}, []
    if case["kind"] == "nifti":
        path = Path(case["source"])
    else:
        path = dst
        meta = dicom_meta(case["files"][0])
        if not dst.exists():
            import dicom2nifti
            import dicom2nifti.settings as settings
            settings.disable_validate_slice_increment()          # the models resample anyway
            settings.disable_validate_orthogonal()               # tolerate gantry tilt; it is resampled
            tmp = Path(cache) / "tmp" / case["id"]
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True)
            try:
                for i, f in enumerate(case["files"]):            # only this series, whatever else is in the folder
                    os.symlink(os.path.abspath(f), tmp / f"{i:06d}.dcm")
                out = tmp / "out.nii.gz"
                dicom2nifti.dicom_series_to_nifti(str(tmp), str(out), reorient_nifti=False)
                os.replace(out, dst)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
    img = nib.load(str(path))
    shape = img.shape
    if len(shape) == 4 and shape[3] == 1:
        img = nib.Nifti1Image(np.asarray(img.dataobj)[..., 0], img.affine)
        nib.save(img, str(dst))
        path, shape = dst, img.shape
    if len(shape) != 3:
        raise ValueError(f"not a single 3D volume (shape {shape})")
    if min(shape) < 8:
        raise ValueError(f"too few slices (shape {shape})")
    zooms = [float(z) for z in img.header.get_zooms()[:3]]
    if not all(0.1 <= z <= 20 for z in zooms):
        raise ValueError(f"implausible voxel size {zooms} mm")
    # a cheap look at the intensities: is this plausibly CT in Hounsfield units?
    step = tuple(slice(None, None, max(1, s // 48)) for s in shape)
    sample = np.asarray(img.dataobj[step], dtype=np.float32)
    lo, hi = np.percentile(sample, [1, 99])
    if sample.min() >= 0 and np.unique(sample).size <= 300 and np.all(sample == np.round(sample)):
        raise ValueError("looks like a segmentation or label map (a few non-negative integer values), not a CT image")
    if lo >= -50:
        warn.append(f"lowest intensities are about {lo:.0f}: no air at -1000 HU, so this may not be in "
                    f"Hounsfield units or may not be CT")
    if hi > 4000 or lo < -2500:
        warn.append(f"unusual intensity range ({lo:.0f} to {hi:.0f})")
    return path, meta, warn


# -------------------------------------------------------------------------------------------- GPU, system

def is_oom(e: BaseException) -> bool:
    return "out of memory" in str(e).lower() or type(e).__name__ == "OutOfMemoryError"


def gpu_free_gb():
    import torch
    free, _ = torch.cuda.mem_get_info()
    return free / 2**30


def wait_for_gpu(need_gb: float, max_minutes: float, what="the GPU") -> bool:
    """Wait until `need_gb` of GPU memory is free.  False if it never was within `max_minutes`."""
    import torch
    t0, told = time.time(), False
    while True:
        torch.cuda.empty_cache()
        free = gpu_free_gb()
        if free >= need_gb:
            return True
        if time.time() - t0 > max_minutes * 60:
            return False
        if not told:
            log(f"{what} has {free:.1f} GB free, {need_gb:.1f} GB needed: another job is using it; "
                f"waiting up to {max_minutes:.0f} min")
            told = True
        time.sleep(30)
