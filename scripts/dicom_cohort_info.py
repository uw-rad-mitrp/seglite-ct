#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = ["pydicom>=2.4"]
# ///
"""Describe a CT cohort from DICOM headers.

Walks one folder recursively, reads every DICOM header (no pixel data), groups
files into series, picks one CT series per examination (the series with the
most slices, localizers excluded), and writes:

  PREFIX_series.csv    one row per CT series found (selected = 1 marks the one used)
  PREFIX_patients.csv  one row per patient
  PREFIX_summary.csv   cohort summary (also printed)
  PREFIX_errors.csv    files that could not be read (only if there are any)

Usage:
  uv run dicom_cohort_info.py /path/to/dicom_folder -o cohort

By default the output holds no identifiers: patients and examinations get
arbitrary codes, and only the year of the examination is written.  Use
--keep-ids to write PatientID, StudyInstanceUID, full dates and a file path.
"""
import argparse
import csv
import hashlib
import math
import os
import re
import statistics
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import date

import pydicom
from pydicom.errors import InvalidDicomError

TAGS = [
    "Modality", "PatientID", "StudyInstanceUID", "SeriesInstanceUID", "StudyDate",
    "PatientAge", "PatientBirthDate", "PatientSex", "Manufacturer",
    "ManufacturerModelName", "KVP", "SliceThickness", "SpacingBetweenSlices",
    "PixelSpacing", "Rows", "Columns", "ReconstructionDiameter", "ConvolutionKernel",
    "ContrastBolusAgent", "XRayTubeCurrent", "ImageType", "SeriesDescription",
    "BodyPartExamined", "ImagePositionPatient", "ImageOrientationPatient",
    "SliceLocation", "NumberOfFrames", "SharedFunctionalGroupsSequence",
    "PerFrameFunctionalGroupsSequence",
]
SKIP_EXT = {
    ".nii", ".gz", ".json", ".csv", ".txt", ".png", ".jpg", ".jpeg", ".pdf", ".xml",
    ".zip", ".tar", ".py", ".md", ".html", ".log", ".npy", ".npz", ".mha", ".mhd",
    ".nrrd", ".bval", ".bvec", ".xlsx", ".docx",
}
# Fields kept per series; the most frequent value across the series' files is used.
FIELDS = [
    "patient_id", "study_uid", "study_date", "age_raw", "birth_date", "sex",
    "manufacturer", "model", "kvp", "slice_thickness", "spacing_between",
    "pixel_spacing", "rows", "cols", "recon_diameter", "kernel", "contrast_agent",
    "image_type", "series_description", "body_part",
]


# ---------------------------------------------------------------- reading
def _find(ds, kw):
    """Value of a keyword at the top level or, for enhanced (multi-frame)
    objects, inside the shared / first per-frame functional groups."""
    v = ds.get(kw)
    if v is not None and v != "":
        return v
    for seq_kw in ("SharedFunctionalGroupsSequence", "PerFrameFunctionalGroupsSequence"):
        seq = ds.get(seq_kw)
        if not seq:
            continue
        for el in seq[0]:
            if el.VR == "SQ" and el.value:
                v = el.value[0].get(kw)
                if v is not None and v != "":
                    return v
    return None


def _num(v):
    try:
        if v is None or v == "":
            return None
        if not isinstance(v, (str, bytes, int, float)) and hasattr(v, "__len__"):
            v = v[0]
        x = float(v)
        return x if math.isfinite(x) else None
    except Exception:
        return None


def _txt(v):
    if v is None:
        return ""
    try:
        if not isinstance(v, (str, bytes)) and hasattr(v, "__iter__"):
            return "/".join(str(x).strip() for x in v)
        return " ".join(str(v).split())
    except Exception:
        return ""


def _position(ipp, iop):
    """Slice position along the slice normal, in mm."""
    try:
        p = [float(x) for x in ipp]
        if iop is not None and len(iop) == 6:
            r = [float(x) for x in iop[:3]]
            c = [float(x) for x in iop[3:]]
            n = (r[1] * c[2] - r[2] * c[1], r[2] * c[0] - r[0] * c[2], r[0] * c[1] - r[1] * c[0])
            return p[0] * n[0] + p[1] * n[1] + p[2] * n[2]
        return p[2]
    except Exception:
        return None


def read_header(args):
    """Returns None (not DICOM), {'other': modality}, {'error': ..} or a record."""
    path, modality = args
    try:
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=TAGS)
        except InvalidDicomError:
            try:  # files written without the 128-byte preamble
                ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=TAGS, force=True)
            except Exception:
                return None
            if "SeriesInstanceUID" not in ds or "Modality" not in ds:
                return None
        mod = _txt(ds.get("Modality")).upper()
        if not ds.get("SeriesInstanceUID"):
            return None  # DICOMDIR, structured reports without series, etc.
        if mod != modality:
            return {"other": mod or "(none)"}

        iop = _find(ds, "ImageOrientationPatient")
        positions = []
        frames = ds.get("PerFrameFunctionalGroupsSequence")
        if frames:
            for fr in frames:
                try:
                    positions.append(_position(fr.PlanePositionSequence[0].ImagePositionPatient, iop))
                except Exception:
                    pass
        else:
            pos = _position(ds.get("ImagePositionPatient"), iop)
            if pos is None:
                pos = _num(ds.get("SliceLocation"))
            positions.append(pos)

        px = _find(ds, "PixelSpacing")
        return {
            "series_uid": str(ds.SeriesInstanceUID),
            "path": path,
            "positions": [p for p in positions if p is not None],
            "tube_current": _num(_find(ds, "XRayTubeCurrent")),
            "patient_id": _txt(ds.get("PatientID")),
            "study_uid": _txt(ds.get("StudyInstanceUID")),
            "study_date": _txt(ds.get("StudyDate")),
            "age_raw": _txt(ds.get("PatientAge")),
            "birth_date": _txt(ds.get("PatientBirthDate")),
            "sex": _txt(ds.get("PatientSex")).upper(),
            "manufacturer": _txt(ds.get("Manufacturer")),
            "model": _txt(ds.get("ManufacturerModelName")),
            "kvp": _num(_find(ds, "KVP")),
            "slice_thickness": _num(_find(ds, "SliceThickness")),
            "spacing_between": _num(_find(ds, "SpacingBetweenSlices")),
            "pixel_spacing": _num(px),
            "rows": _num(ds.get("Rows")),
            "cols": _num(ds.get("Columns")),
            "recon_diameter": _num(_find(ds, "ReconstructionDiameter")),
            "kernel": _txt(_find(ds, "ConvolutionKernel")),
            "contrast_agent": _txt(_find(ds, "ContrastBolusAgent")),
            "image_type": _txt(ds.get("ImageType")).upper(),
            "series_description": _txt(ds.get("SeriesDescription")),
            "body_part": _txt(ds.get("BodyPartExamined")),
        }
    except Exception as e:  # never let one bad file stop the run
        return {"error": f"{type(e).__name__}: {e}", "path": path}


def list_files(root):
    out = []
    for d, _, names in os.walk(root):
        for n in names:
            if n.startswith(".") or n.upper() == "DICOMDIR":
                continue
            if os.path.splitext(n)[1].lower() in SKIP_EXT:
                continue
            out.append(os.path.join(d, n))
    out.sort()
    return out


# ---------------------------------------------------------------- helpers
def parse_date(s):
    m = re.match(r"^(\d{4})[-./]?(\d{2})[-./]?(\d{2})", s or "")
    if not m:
        return None
    try:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def age_years(age_raw, birth, study):
    m = re.fullmatch(r"\s*(\d{1,3})\s*([DWMY]?)\s*", age_raw or "", re.I)
    if m and int(m.group(1)) > 0:
        a = int(m.group(1)) / {"D": 365.25, "W": 52.18, "M": 12.0, "Y": 1.0}[(m.group(2) or "Y").upper()]
        if a < 120:
            return round(a, 1)
    b, s = parse_date(birth), parse_date(study)
    if b and s:
        a = (s - b).days / 365.25
        if 0 <= a < 120:
            return round(a, 1)
    return None


def top(counter):
    """Most frequent non-empty value."""
    for v, _ in counter.most_common():
        if v is not None and v != "":
            return v
    return None


def fmt(x, nd=1):
    if x is None:
        return ""
    if isinstance(x, float):
        return f"{x:.{nd}f}".rstrip("0").rstrip(".") if nd else f"{x:.0f}"
    return str(x)


def describe(vals, nd=1):
    v = sorted(x for x in vals if x is not None)
    if not v:
        return [("n", 0)]
    out = [("n", len(v)), ("median", fmt(float(statistics.median(v)), nd)),
           ("minimum", fmt(float(v[0]), nd)), ("maximum", fmt(float(v[-1]), nd))]
    if len(v) >= 2:
        q = statistics.quantiles(v, n=4, method="inclusive")
        out.append(("interquartile range", f"{fmt(float(q[0]), nd)}-{fmt(float(q[2]), nd)}"))
    return out


def counts(vals, missing="not recorded"):
    c = Counter(fmt(v, 2) if v not in (None, "") else missing for v in vals)
    return sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))


def code_map(keys, prefix):
    """Arbitrary codes whose order does not follow the identifiers."""
    order = sorted(keys, key=lambda k: hashlib.sha256(k.encode()).hexdigest())
    w = max(4, len(str(len(order))))
    return {k: f"{prefix}{i + 1:0{w}d}" for i, k in enumerate(order)}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("-o", "--out", default="cohort", help="output prefix (default: cohort)")
    ap.add_argument("--modality", default="CT")
    ap.add_argument("--min-slices", type=int, default=30,
                    help="series with fewer slices are not used as the examination (default 30)")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--keep-ids", action="store_true",
                    help="write PatientID, StudyInstanceUID, full dates and a file path")
    a = ap.parse_args()

    if not os.path.isdir(a.folder):
        sys.exit(f"Not a folder: {a.folder}")
    files = list_files(a.folder)
    print(f"{len(files)} candidate files under {a.folder}", file=sys.stderr)
    if not files:
        sys.exit("No files found.")

    series = {}
    other, errors, not_dicom = Counter(), [], 0
    jobs = ((f, a.modality.upper()) for f in files)

    def consume(results):
        nonlocal not_dicom
        for i, r in enumerate(results, 1):
            if i % 5000 == 0:
                print(f"  {i}/{len(files)} files", file=sys.stderr)
            if r is None:
                not_dicom += 1
            elif "other" in r:
                other[r["other"]] += 1
            elif "error" in r:
                errors.append(r)
            else:
                s = series.setdefault(r["series_uid"], {
                    "files": 0, "positions": [], "tube": [], "path": r["path"],
                    "f": {k: Counter() for k in FIELDS}})
                s["files"] += 1
                s["positions"].extend(r["positions"])
                if r["tube_current"] is not None:
                    s["tube"].append(r["tube_current"])
                for k in FIELDS:
                    s["f"][k][r[k]] += 1

    if a.workers > 1:
        try:
            with ProcessPoolExecutor(a.workers) as ex:
                consume(ex.map(read_header, jobs, chunksize=200))
        except (OSError, PermissionError) as e:  # no process pool available
            print(f"Parallel reading unavailable ({e}); reading serially.", file=sys.stderr)
            series.clear(); other.clear(); errors.clear(); not_dicom = 0
            consume(map(read_header, ((f, a.modality.upper()) for f in files)))
    else:
        consume(map(read_header, jobs))

    if not series:
        sys.exit(f"No {a.modality} series found ({not_dicom} files were not DICOM; "
                 f"other modalities: {dict(other) or 'none'}; {len(errors)} read errors).")

    # ---- one row per series
    rows = []
    for uid, s in series.items():
        v = {k: top(c) for k, c in s["f"].items()}
        pos = sorted({round(p, 2) for p in s["positions"]})
        diffs = [round(b - x, 2) for x, b in zip(pos, pos[1:])]
        spacing = float(statistics.median(diffs)) if diffs else v["spacing_between"]
        coverage = (pos[-1] - pos[0] + spacing) if diffs else None
        fov = v["recon_diameter"]
        if fov is None and v["pixel_spacing"] and v["cols"]:
            fov = v["pixel_spacing"] * v["cols"]
        pid = v["patient_id"] or f"UNKNOWN_{v['study_uid'] or uid}"
        rows.append({
            "_pid": pid, "_study": v["study_uid"] or f"NOSTUDY_{uid}", "_series": uid,
            "_date": v["study_date"] or "", "_path": s["path"],
            "age_years": age_years(v["age_raw"], v["birth_date"], v["study_date"]),
            "sex": v["sex"] if v["sex"] in ("M", "F", "O") else "",
            "manufacturer": v["manufacturer"] or "", "model": v["model"] or "",
            "kvp": v["kvp"], "tube_current_mean_mA": round(statistics.mean(s["tube"]), 0) if s["tube"] else None,
            "slice_thickness_mm": v["slice_thickness"],
            "slice_spacing_mm": round(spacing, 2) if spacing is not None else None,
            "slice_spacing_irregular": int(bool(diffs) and max(diffs) - min(diffs) > 0.1),
            "n_slices": len(pos) or s["files"], "n_files": s["files"],
            "coverage_mm": round(coverage, 1) if coverage is not None else None,
            "rows": int(v["rows"]) if v["rows"] else None, "columns": int(v["cols"]) if v["cols"] else None,
            "pixel_spacing_mm": round(v["pixel_spacing"], 4) if v["pixel_spacing"] else None,
            "fov_mm": round(fov, 0) if fov else None,
            "kernel": v["kernel"] or "",
            "contrast_agent": v["contrast_agent"] or "",
            "body_part": v["body_part"] or "", "series_description": v["series_description"] or "",
            "image_type": v["image_type"] or "", "selected": 0,
        })

    # ---- one series per examination
    exams = defaultdict(list)
    for r in rows:
        exams[(r["_pid"], r["_study"])].append(r)
    selected, no_series = [], 0
    for key, rs in exams.items():
        ok = [r for r in rs if "LOCALIZER" not in r["image_type"] and r["n_slices"] >= a.min_slices]
        if not ok:
            no_series += 1
            continue
        best = max(ok, key=lambda r: (r["n_slices"], -(r["slice_thickness_mm"] or 1e9)))
        best["selected"] = 1
        selected.append(best)
    if not selected:
        sys.exit(f"No series with at least {a.min_slices} slices; lower --min-slices.")

    pcode = code_map({r["_pid"] for r in rows}, "P")
    ecode = code_map({r["_study"] for r in rows}, "E")
    for r in rows:
        r["patient"], r["examination"] = pcode[r["_pid"]], ecode[r["_study"]]
        r["year"] = r["_date"][:4]

    cols = ["patient", "examination", "selected", "year", "age_years", "sex", "manufacturer", "model",
            "kvp", "tube_current_mean_mA", "slice_thickness_mm", "slice_spacing_mm",
            "slice_spacing_irregular", "n_slices", "n_files", "coverage_mm", "rows", "columns",
            "pixel_spacing_mm", "fov_mm", "kernel", "contrast_agent", "body_part",
            "series_description", "image_type"]
    if a.keep_ids:
        cols += ["patient_id", "study_uid", "series_uid", "study_date", "example_file"]
        for r in rows:
            r.update(patient_id=r["_pid"], study_uid=r["_study"], series_uid=r["_series"],
                     study_date=r["_date"], example_file=r["_path"])
    rows.sort(key=lambda r: (r["patient"], r["examination"], -r["selected"], -r["n_slices"]))
    with open(f"{a.out}_series.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows({k: fmt(v, 4) if isinstance(v, float) else ("" if v is None else v) for k, v in r.items()}
                    for r in rows)

    # ---- one row per patient
    by_pat = defaultdict(list)
    for r in selected:
        by_pat[r["patient"]].append(r)
    patients = []
    for p in sorted(by_pat):
        rs = sorted(by_pat[p], key=lambda r: r["_date"])
        ages = [r["age_years"] for r in rs if r["age_years"] is not None]
        uniq = lambda k, nd=1: "; ".join(sorted({fmt(r[k], nd) for r in rs if r[k] not in (None, "")}))
        patients.append({
            "patient": p, "n_examinations": len(rs),
            "age_first_exam_years": ages[0] if ages else None,
            "age_last_exam_years": ages[-1] if ages else None,
            "sex": top(Counter(r["sex"] for r in rs)) or "",
            "first_year": rs[0]["year"], "last_year": rs[-1]["year"],
            "scanners": "; ".join(sorted({f"{r['manufacturer']} {r['model']}".strip() for r in rs} - {""})),
            "kvp": uniq("kvp"), "slice_thickness_mm": uniq("slice_thickness_mm", 2),
            "slice_spacing_mm": uniq("slice_spacing_mm", 2), "fov_mm": uniq("fov_mm"),
            "contrast_agent": uniq("contrast_agent"),
            **({"patient_id": rs[0]["_pid"]} if a.keep_ids else {}),
        })
    with open(f"{a.out}_patients.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(patients[0].keys()))
        w.writeheader()
        w.writerows({k: ("" if v is None else fmt(v)) for k, v in p.items()} for p in patients)

    # ---- summary
    S = []
    add = lambda group, pairs: S.extend((group, str(k), str(v)) for k, v in pairs)
    years = sorted(r["year"] for r in selected if r["year"])
    add("Cohort", [("patients", len(patients)), ("examinations", len(selected)),
                   ("patients with more than one examination", sum(p["n_examinations"] > 1 for p in patients)),
                   ("examination years", f"{years[0]}-{years[-1]}" if years else "not recorded"),
                   ("examinations without a usable series", no_series)])
    add("Age at first examination, years (patients)", describe([p["age_first_exam_years"] for p in patients]))
    add("Age, patients without a recorded age", [("n", sum(p["age_first_exam_years"] is None for p in patients))])
    add("Sex (patients)", counts([p["sex"] for p in patients]))
    add("Scanner (examinations)", counts([f"{r['manufacturer']} {r['model']}".strip() for r in selected]))
    add("Tube voltage, kVp (examinations)", counts([r["kvp"] for r in selected]))
    add("Tube current, mA, series mean (examinations)", describe([r["tube_current_mean_mA"] for r in selected], 0))
    add("Slice thickness, mm (examinations)", counts([r["slice_thickness_mm"] for r in selected]))
    add("Slice spacing, mm (examinations)", describe([r["slice_spacing_mm"] for r in selected], 2))
    add("Matrix (examinations)", counts([f"{r['rows']} x {r['columns']}" if r["rows"] else "" for r in selected]))
    add("Field of view, mm (examinations)", counts([r["fov_mm"] for r in selected]))
    add("In-plane pixel size, mm (examinations)", describe([r["pixel_spacing_mm"] for r in selected], 3))
    add("Axial coverage, mm (examinations)", describe([r["coverage_mm"] for r in selected], 0))
    add("Number of slices (examinations)", describe([float(r["n_slices"]) for r in selected], 0))
    add("Reconstruction kernel (examinations)", counts([r["kernel"] for r in selected]))
    add("Contrast agent in header (examinations)", counts([r["contrast_agent"] for r in selected], "none recorded"))
    add("Files", [("read", len(files)), (f"{a.modality} series found", len(rows)), ("not DICOM", not_dicom),
                  ("could not be read", len(errors))] + [(f"other modality: {m}", n) for m, n in sorted(other.items())])
    with open(f"{a.out}_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "item", "value"])
        w.writerows(S)

    if errors:
        with open(f"{a.out}_errors.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file", "error"])
            w.writerows((e["path"], e["error"]) for e in errors)

    last = None
    for g, k, v in S:
        if g != last:
            print(f"\n{g}")
            last = g
        print(f"  {k:<44} {v}")
    print(f"\nWrote {a.out}_series.csv, {a.out}_patients.csv, {a.out}_summary.csv"
          + (f", {a.out}_errors.csv" if errors else ""))
    if a.keep_ids:
        print("These files contain patient identifiers.")


if __name__ == "__main__":
    main()
