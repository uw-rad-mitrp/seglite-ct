"""Agreement of the compact networks with TotalSegmentator on a local cohort.  No ground truth is used.

    python scripts/external_validation.py INPUT WORK                  # run everything, then report
    python scripts/external_validation.py INPUT WORK --dry-run        # only list what was found
    python scripts/external_validation.py INPUT WORK --limit 3        # the first three examinations
    python scripts/external_validation.py INPUT WORK --report-only    # recompute the report from WORK

Most people should use run_external.py in the directory above, which calls this.

INPUT is a directory searched at any depth for NIfTI files (*.nii, *.nii.gz) and DICOM CT series, or a
text file with one path per line.  WORK is a directory on the same server; everything is written there.

Four models are run on every examination, each in its own process, timed from "file path" to "label map in
memory" with its weights reloaded, as in the paper:

    ts15   TotalSegmentator, default 1.5 mm configuration   (the reference standard)
    ts3    TotalSegmentator, 3 mm ("fast")
    dc3    compact dilated-convolution network, 3 mm
    dc15   the same with the 1.5 mm detail stage

ts3, dc3 and dc15 are scored against ts15: Dice and normalised surface Dice (3 mm and 1.5 mm tolerance)
per structure, and structure volumes.

Built to be left alone: finished work is never redone; an examination that fails is recorded with its
reason and the run goes on; a GPU out-of-memory error is retried and then falls back to the CPU for that
model; a model that hangs is stopped after an hour and retried once; if another job holds the GPU the run waits; an examination that crashes the process twice is set
aside; files are written atomically; Ctrl-C or `kill` stops between steps and the same command resumes.

Written to WORK:
    cases.json, case_map.csv   examination id -> input path.  STAY ON THIS SERVER.
    nifti/, preds/             converted inputs and label maps.  STAY ON THIS SERVER.
    cases/extNNNN.json         per-examination metrics
    results/external_results.json   all metrics, keyed by extNNNN only   <- send this back
    results/report.txt              the analysis of the paper's supplement   <- and this
    results/{ts3,dc3,dc15}.json     the same metrics in the format of scripts/stats.py
"""
import argparse
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (Lock, die, free_gb, is_oom, log, prepare_cases, read_json, terminate_as_interrupt,  # noqa: E402
                    to_nifti, wait_for_gpu, write_json)

REPO = Path(__file__).resolve().parents[1]
MODELS = ["ts15", "ts3", "dc3", "dc15"]          # ts15 first: it is the reference
SCORED = ["ts3", "dc3", "dc15"]
NAMES = {"ts15": "TotalSegmentator 1.5 mm", "ts3": "TotalSegmentator 3 mm", "dc3": "DC 3 mm", "dc15": "DC 1.5 mm"}
TS_VERSION = "2.18.0"
BLAND_ALTMAN = ["liver", "spleen", "kidney_left", "kidney_right", "iliopsoas_left", "iliopsoas_right",
                "autochthon_left", "autochthon_right", "vertebrae_L1", "vertebrae_L3"]


# ---------------------------------------------------------------------------------------------- models

def make_runners(device: str, w3: Path, w15: Path):
    """Functions path -> nibabel label image, one per model, on `device` ("cuda" or "cpu")."""
    from seglite_ct.infer import load_model, segment_nifti

    def ts(fast):
        def run(path):
            from totalsegmentator.python_api import totalsegmentator
            return totalsegmentator(str(path), None, ml=True, fast=fast, quiet=True,
                                    device="gpu" if device == "cuda" else "cpu")
        return run

    def dc(weights):
        def run(path):
            return segment_nifti(load_model(weights, device), path, None, device)[0]
        return run

    return {"ts15": ts(False), "ts3": ts(True), "dc3": dc(w3), "dc15": dc(w15)}


def timed(run, path, device):
    import torch
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    seg = run(path)
    if device == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0
    mem = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else None
    return np.asarray(seg.dataobj).astype(np.uint8), dt, mem


def one(a):
    """Child process: run one model on one examination, write the label map and a small record.

    Every model run gets its own process so that a hang, a crash or the system killing it for memory
    costs one model run, never the whole job, and so that it can be given a time limit.
    """
    import os
    if a.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""          # the GPU is disabled, not merely unused
    import nibabel as nib
    try:
        lab, dt, mem = timed(make_runners(a.device, a.weights_3mm, a.weights_15mm)[a.one], a.one_input, a.device)
    except Exception as e:
        if a.device == "cuda" and is_oom(e):
            print("GPU out of memory", flush=True)
            sys.exit(77)
        traceback.print_exc()
        sys.exit(1)
    out = Path(a.one_output)
    tmp = out.with_name("tmp_" + out.name)
    nib.save(nib.Nifti1Image(lab, nib.load(str(a.one_input)).affine), str(tmp))
    tmp.replace(out)
    write_json(out.with_suffix(".json"), {"time": dt, "mem_alloc_gb": mem, "device": a.device})


def call_model(m, nii, pf, device, a):
    """Run one model in a child process with a time limit.  Returns ("ok", record) or (reason, detail)."""
    import os
    import signal
    import subprocess
    cmd = [sys.executable, __file__, str(a.input), str(a.work), "--one", m, "--one-input", str(nii),
           "--one-output", str(pf), "--device", device, "--weights-3mm", str(a.weights_3mm),
           "--weights-15mm", str(a.weights_15mm)]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                            start_new_session=True)
    try:
        out, _ = proc.communicate(timeout=a.model_timeout * 60)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        return "timeout", f"no result after {a.model_timeout:.0f} min"
    except KeyboardInterrupt:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait()
        raise
    if proc.returncode == 0:
        rec = read_json(pf.with_suffix(".json"))
        pf.with_suffix(".json").unlink(missing_ok=True)
        if rec and pf.exists():
            return "ok", rec
        return "error", "the model finished without writing its output"
    if proc.returncode == 77:
        return "oom", "GPU out of memory"
    if proc.returncode < 0:
        return "killed", (f"stopped by signal {-proc.returncode}" + (": the system probably ran out of memory"
                                                                    if proc.returncode == -9 else ""))
    tail = [x for x in out.strip().splitlines() if x.strip()][-1:] or ["no message"]
    return "error", tail[0][:300]


def run_model(m, nii, pf, a):
    """Run one model, surviving GPU out-of-memory and hangs.  Returns the record for this model."""
    devices = ["cuda", "cuda"] + (["cpu"] if a.cpu_fallback else []) if a.device == "cuda" else ["cpu", "cpu"]
    last = None
    for k, device in enumerate(devices):
        status, info = call_model(m, nii, pf, device, a)
        if status == "ok":
            if device != a.device:
                info["note"] = "ran on the CPU after GPU out-of-memory; time not comparable"
            elif k:
                info["retried"] = last
            return info
        last = f"{status}: {info}"
        if status == "oom" and k + 1 < len(devices):
            log(f"    {m}: GPU out of memory; " + ("waiting 30 s and trying once more" if devices[k + 1] == "cuda"
                                                   else "running this model on the CPU for this examination"))
            time.sleep(30)
        elif status in ("timeout", "killed") and k == 0:
            log(f"    {m}: {info}; trying once more")
            if device == "cuda" and a.cpu_fallback and status == "killed":
                continue
        else:
            break
    raise RuntimeError(f"{m}: {last}")


# ----------------------------------------------------------------------------------------------- run

def resolve_device(a):
    import torch
    if a.device == "auto":
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    elif a.device == "cuda" and not torch.cuda.is_available():
        die("--device cuda was asked for but PyTorch sees no GPU (check the driver and the PyTorch build)")
    if a.device == "cpu":
        log("running on the CPU: expect many minutes per examination for TotalSegmentator 1.5 mm")
    else:
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        a.gpu_need_gb = min(a.gpu_need_gb, 0.8 * total)
        if total < 8:
            log(f"WARNING: the GPU has {total:.1f} GB; TotalSegmentator 1.5 mm may not fit and will then fall "
                f"back to the CPU for the examinations where it does not")


#: version of the compact networks' inference.  2: they run on the bounding box of the body.
DC_VERSION = 2


def redo_compact(work):
    """Results of the compact networks from an older version of this tool are set aside and redone.
    TotalSegmentator's label maps are kept, so only the two compact networks run again."""
    stale = []
    for p in sorted((work / "cases").glob("*.json")):
        rec = read_json(p, {}) or {}
        if rec.get("dc_version", 1) != DC_VERSION and any(m in rec.get("models", {}) for m in ("dc3", "dc15")):
            stale.append(p)
    if not stale:
        return
    keep = work / f"before_dc_version_{DC_VERSION}"
    if not keep.exists():
        tmp = work / (keep.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        for d in ("cases", "results"):
            shutil.copytree(work / d, tmp / d)
        os.replace(tmp, keep)
    log(f"{len(stale)} examinations have compact-network results from an older version of this tool; "
        f"those are kept in {keep} and the two compact networks are run again (TotalSegmentator is not)")
    for p in stale:
        rec = read_json(p, {})
        for m in ("dc3", "dc15"):
            rec["models"].pop(m, None)
            (work / "preds" / m / f"{p.stem}.nii.gz").unlink(missing_ok=True)
        rec.pop("error", None)
        rec.update(complete=False, attempts=0, dc_version=DC_VERSION)
        write_json(p, rec)


def run_cases(a):
    import nibabel as nib
    import torch

    from seglite_ct.labels import NUM_CLASSES
    from seglite_ct.metrics import dice_per_class, nsd_per_class
    work = a.work
    for d in ("cases", "results", *(f"preds/{m}" for m in MODELS)):
        (work / d).mkdir(parents=True, exist_ok=True)
    cases, notes = prepare_cases(a.input, a.cache or work, a.limit, a.min_slices, a.all_series, a.rescan)
    for n in notes:
        log("note:", n)
    log(f"{len(cases)} examinations: {sum(c['kind'] == 'nifti' for c in cases)} NIfTI, "
        f"{sum(c['kind'] == 'dicom' for c in cases)} DICOM series")
    if not cases:
        die(f"no NIfTI files or DICOM CT series found in {a.input}")
    if a.dry_run:
        for c in cases:
            print(f"  {c['id']}  {c['kind']:5s}  {c['source']}" + (f"  ({c['slices']} slices)" if c.get("slices") else ""))
        return False

    try:
        from importlib.metadata import version
        tsv = version("TotalSegmentator")
        import totalsegmentator  # noqa: F401
    except Exception as e:
        die(f"TotalSegmentator is not installed in this Python ({type(e).__name__}: {e}).\n"
                 f"Use run_external.py, which sets it up, or: pip install TotalSegmentator=={TS_VERSION}")
    if tsv != TS_VERSION:
        log(f"WARNING: TotalSegmentator version is {tsv}; the paper used {TS_VERSION}")
    resolve_device(a)
    redo_compact(work)
    models = [m for m in MODELS if not (m == "ts15" and a.reference_dir)]
    done_now, t_run = 0, time.time()
    todo = []
    for c in cases:
        rec = read_json(work / "cases" / f"{c['id']}.json", {})
        if rec.get("complete"):
            continue
        if rec.get("attempts", 0) >= a.max_attempts:
            if "error" not in rec:
                rec["error"] = f"the process crashed or was killed {rec['attempts']} times on this examination"
                write_json(work / "cases" / f"{c['id']}.json", rec)
            continue
        todo.append(c)
    log(f"{len(cases) - len(todo)} already finished or set aside, {len(todo)} to do")

    for n, c in enumerate(todo):
        cid = c["id"]
        out = work / "cases" / f"{cid}.json"
        rec = read_json(out, {}) or {}
        rec.setdefault("models", {})
        rec["attempts"] = rec.get("attempts", 0) + 1
        write_json(out, rec)                                # if the process dies now, this attempt is on record
        try:
            if free_gb(work) < a.min_free_disk_gb:
                log(f"only {free_gb(work):.1f} GB of disk left in {work}; stopping. Free some space and run again.")
                rec["attempts"] -= 1
                write_json(out, rec)
                return True
            if a.device == "cuda" and not wait_for_gpu(a.gpu_need_gb, a.gpu_wait):
                log(f"the GPU did not free up within {a.gpu_wait:.0f} min; stopping. Run the same command later.")
                rec["attempts"] -= 1
                write_json(out, rec)
                return True
            nii, meta, warn = to_nifti(c, a.cache or work)
            for w in warn:
                log(f"  {cid}: warning: {w}")
            img = nib.load(str(nii))
            spacing = [float(z) for z in img.header.get_zooms()[:3]]
            rec.update(dc_version=DC_VERSION, meta=meta, warnings=warn, shape=list(img.shape), spacing=spacing,
                       voxels=int(np.prod(img.shape)), totalsegmentator_version=tsv, device=a.device,
                       gpu=torch.cuda.get_device_name(0) if a.device == "cuda" else None)
            vox_ml = float(np.prod(spacing)) / 1000.0
            preds = {}
            if a.reference_dir:
                name = Path(c["source"]).name
                cand = [a.reference_dir / name, a.reference_dir / f"{name}.nii.gz", a.reference_dir / f"{cid}.nii.gz"]
                ref_file = next((p for p in cand if p.is_file()), None)
                if ref_file is None:
                    raise FileNotFoundError(f"no reference label map for {name} in {a.reference_dir}")
                preds["ts15"] = np.asarray(nib.load(str(ref_file)).dataobj).astype(np.uint8)
                rec["models"].setdefault("ts15", {"time": None, "mem_alloc_gb": None})
            for m in models:
                pf = work / "preds" / m / f"{cid}.nii.gz"
                if pf.exists() and "time" in rec["models"].get(m, {}):
                    try:
                        preds[m] = np.asarray(nib.load(str(pf)).dataobj)
                        continue
                    except Exception:
                        pf.unlink(missing_ok=True)          # a damaged file from an interrupted run
                rec["models"][m] = run_model(m, nii.resolve() if hasattr(nii, "resolve") else nii, pf, a)
                preds[m] = np.asarray(nib.load(str(pf)).dataobj)
                write_json(out, rec)
            ref = preds["ts15"]
            if not ref.any():
                raise ValueError("TotalSegmentator 1.5 mm found no structure in this examination")
            for m in MODELS:
                if preds[m].shape != ref.shape:
                    raise ValueError(f"{m}: shape {preds[m].shape} differs from the reference {ref.shape}")
                r = rec["models"][m]
                r["volume_ml"] = (np.bincount(preds[m].ravel(), minlength=NUM_CLASSES)[1:NUM_CLASSES]
                                  * vox_ml).tolist()
                if m in SCORED and "nsd2" not in r:
                    r["dice"] = dice_per_class(preds[m], ref)[1:].tolist()
                    try:
                        r["nsd"] = nsd_per_class(preds[m], ref, spacing, 3.0, device=a.device)
                        r["nsd2"] = nsd_per_class(preds[m], ref, spacing, 1.5, device=a.device)
                    except Exception as e:
                        if not (a.device == "cuda" and is_oom(e)):
                            raise
                        torch.cuda.empty_cache()             # the surface metric is exact on the CPU too
                        r["nsd"] = nsd_per_class(preds[m], ref, spacing, 3.0, device="cpu")
                        r["nsd2"] = nsd_per_class(preds[m], ref, spacing, 1.5, device="cpu")
            rec["complete"] = True
            rec.pop("error", None)
            done_now += 1
            left = len(todo) - n - 1
            eta = (time.time() - t_run) / done_now * left / 60
            line = "  ".join(f"{m} {rec['models'][m]['time'] or 0:.1f}s"
                             + (f" dice {np.nanmean(rec['models'][m]['dice']):.3f}" if m in SCORED else "")
                             for m in MODELS)
            log(f"[{n + 1}/{len(todo)}] {cid}  {line}" + (f"   about {eta:.0f} min left" if left else ""))
        except KeyboardInterrupt:
            rec["attempts"] -= 1                             # not the examination's fault
            write_json(out, rec)
            log("stopped on request; run the same command to continue where it left off")
            raise
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"[:500]
            log(f"[{n + 1}/{len(todo)}] {cid}  FAILED: {rec['error']}"
                + ("  (will be tried once more on the next run)" if rec["attempts"] < a.max_attempts else ""))
            (work / "errors.log").open("a").write(f"{cid}\n{traceback.format_exc()}\n")
            if a.device == "cuda":
                torch.cuda.empty_cache()
        write_json(out, rec)
    return False


# ---------------------------------------------------------------------------------------------- report

def boot_ci(fn, n, rng, reps=2000):
    vals = [fn(rng.integers(0, n, n)) for _ in range(reps)]
    return np.percentile(vals, [2.5, 97.5])


def report(a):
    import warnings

    from scipy import stats as st
    from stats import headline, hodges_lehmann
    from seglite_ct.labels import CLASSES

    warnings.simplefilter("ignore")
    np.seterr(all="ignore")
    work = a.work
    recs = {p.stem: read_json(p, {}) for p in sorted((work / "cases").glob("ext*.json"))}
    failed = {c: r.get("error", "not finished") for c, r in recs.items() if not r.get("complete")}
    recs = {c: r for c, r in recs.items() if r.get("complete")}
    ids = sorted(recs)
    n = len(ids)
    names = [CLASSES[k] for k in sorted(CLASSES)]
    lines = []

    def say(*x):
        lines.append(" ".join(str(v) for v in x))

    (work / "results").mkdir(parents=True, exist_ok=True)
    share = {"classes": names, "margin": a.margin,
             "cases": {c: {k: v for k, v in recs[c].items() if k not in ("complete", "attempts")} for c in ids},
             "failed": failed}
    write_json(work / "results" / "external_results.json", share)
    for m in SCORED:
        write_json(work / "results" / f"{m}.json", {"classes": names, "cases": {
            c: {k: recs[c]["models"][m].get(k) for k in ("dice", "nsd", "nsd2", "time", "mem_alloc_gb")}
            | {"voxels": recs[c]["voxels"]} for c in ids}})

    say("Agreement with TotalSegmentator on a local cohort (no ground truth; reference = TotalSegmentator 1.5 mm)")
    say(f"{n} examinations scored, {len(failed)} failed or not finished")
    for c, e in failed.items():
        say(f"  {c}: {e}")
    warned = {c: recs[c]["warnings"] for c in ids if recs[c].get("warnings")}
    if warned:
        say(f"{len(warned)} examinations carry a warning about their intensities (possibly not CT in HU):")
        for c, w in warned.items():
            say(f"  {c}: {'; '.join(w)}")
    fell = [(c, m) for c in ids for m in MODELS if recs[c]["models"][m].get("note")]
    if fell:
        say(f"{len(fell)} model runs fell back to the CPU after GPU out-of-memory; their times are left out below: "
            + ", ".join(f"{c}/{m}" for c, m in fell[:20]) + (" ..." if len(fell) > 20 else ""))

    def finish():
        (work / "results" / "report.txt").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        print(f"\nSend back: {work / 'results' / 'external_results.json'} and {work / 'results' / 'report.txt'}")

    if n == 0:
        return finish()
    if n < 10:
        say(f"NOTE: with only {n} examinations the intervals and tests below are indicative at best.")
    rng = np.random.default_rng(0)
    M = {m: {k: np.array([recs[c]["models"][m][k] for c in ids], dtype=float) for k in ("dice", "nsd", "nsd2")}
         for m in SCORED}
    V = {m: np.array([recs[c]["models"][m]["volume_ml"] for c in ids], dtype=float) for m in MODELS}
    present = V["ts15"] > 0
    say(f"Structures present in the reference per examination: median {int(np.median(present.sum(1)))}, "
        f"range {int(present.sum(1).min())}-{int(present.sum(1).max())}; "
        f"{int((present.sum(0) > 0).sum())} of {len(names)} structures occur at least once")
    vox = np.array([recs[c]["voxels"] for c in ids]) / 1e6
    say(f"Voxels per examination (millions): median {np.median(vox):.1f}, range {vox.min():.1f}-{vox.max():.1f}")
    if recs[ids[0]].get("gpu"):
        say(f"Device: {recs[ids[0]]['gpu']};  TotalSegmentator {recs[ids[0]].get('totalsegmentator_version')}")
        say("Compact networks: " + ("run on the bounding box of the body" if all(
            recs[i].get("dc_version", 1) >= 2 for i in ids) else "an older version, run on the whole volume"))

    say("\n== Agreement with the reference (TotalSegmentator 1.5 mm): mean over structures (95% CI)")
    for m in SCORED:
        row = []
        for k, label in (("dice", "Dice"), ("nsd", "NSD 3 mm"), ("nsd2", "NSD 1.5 mm")):
            lo, hi = boot_ci(lambda s: headline(M[m][k][s]), n, rng)
            row.append(f"{label} {headline(M[m][k]):.4f} ({lo:.4f}, {hi:.4f})")
        say(f"  {NAMES[m]:24s} " + "   ".join(row))

    def paired(new, ref, title):
        say(f"\n== {title}: {NAMES[new]} minus {NAMES[ref]} (margin {a.margin})")
        for k, label in (("dice", "Dice"), ("nsd", "NSD 3 mm"), ("nsd2", "NSD 1.5 mm")):
            A, B = M[new][k], M[ref][k]
            diff = headline(A) - headline(B)
            lo, hi = boot_ci(lambda s: headline(A[s]) - headline(B[s]), n, rng)
            d = np.nanmean(A, 1) - np.nanmean(B, 1)
            d = d[~np.isnan(d)]
            hl = hodges_lehmann(d) if len(d) > 1 else (float("nan"),) * 3
            try:
                p_ni = st.wilcoxon(d + a.margin, alternative="greater").pvalue
                p_sup = st.wilcoxon(d, alternative="greater").pvalue
            except ValueError:
                p_ni = p_sup = float("nan")
            say(f"  {label:11s} diff {diff:+.4f} (95% CI {lo:+.4f}, {hi:+.4f})  per-exam HL {hl[0]:+.4f} "
                f"({hl[1]:+.4f}, {hl[2]:+.4f})  higher in {int((d > 0).sum())}/{len(d)}  "
                f"P non-inferiority {p_ni:.2g}  P superiority {p_sup:.2g}")

    paired("dc3", "ts3", "Primary comparison")
    paired("dc15", "ts3", "Secondary comparison")

    say(f"\n== Volume equivalence with the reference (90% CI of the mean relative difference within "
        f"+/-{a.equivalence:g}%; structures present in at least {a.min_cases} examinations"
        + (f"; reference volume at least {a.min_ref_ml:g} mL" if a.min_ref_ml else "") + ")")
    ok = present & (V["ts15"] >= a.min_ref_ml)
    rel = {m: np.where(ok, (V[m] - V["ts15"]) / np.where(ok, V["ts15"], 1) * 100, np.nan) for m in SCORED}
    cnt = ok.sum(0)
    use = cnt >= max(2, a.min_cases)
    eq = {}
    if not use.any():
        say(f"  no structure is present in at least {a.min_cases} examinations; skipped")
    else:
        for m in SCORED:
            mean = np.nanmean(rel[m][:, use], 0)
            sem = np.nanstd(rel[m][:, use], 0, ddof=1) / np.sqrt(cnt[use])
            half = st.t.ppf(0.95, cnt[use] - 1) * sem
            eq[m] = (mean - half > -a.equivalence) & (mean + half < a.equivalence)
            say(f"  {NAMES[m]:24s} equivalent for {int(eq[m].sum())} of {int(use.sum())} structures;  "
                f"median over structures of the mean relative difference {np.median(mean):+.2f}%, "
                f"of its absolute value {np.median(np.abs(mean)):.2f}%")
        say("\n  Bland-Altman against the reference, mL: bias (95% limits of agreement); "
            "mean relative difference %")
        for s in BLAND_ALTMAN:
            j = names.index(s)
            k = ok[:, j]
            if k.sum() < 3:
                continue
            row = []
            for m in SCORED:
                d = (V[m][k, j] - V["ts15"][k, j])
                row.append(f"{NAMES[m]}: {d.mean():+.1f} ({d.mean() - 1.96 * d.std(ddof=1):+.1f}, "
                           f"{d.mean() + 1.96 * d.std(ddof=1):+.1f}); {np.nanmean(rel[m][k, j]):+.1f}%")
            say(f"  {s:18s} n={int(k.sum()):3d}  " + "   ".join(row))
        say("\n  Structures not meeting the equivalence criterion, mean relative difference % "
            "(DC 3 mm / DC 1.5 mm / TotalSegmentator 3 mm):")
        for q, j in enumerate(np.flatnonzero(use)):
            if not (eq["dc3"][q] and eq["dc15"][q]):
                say(f"    {names[j]:28s} n={int(cnt[j]):3d}  {np.nanmean(rel['dc3'][:, j]):+7.1f}  "
                    f"{np.nanmean(rel['dc15'][:, j]):+7.1f}  {np.nanmean(rel['ts3'][:, j]):+7.1f}")

    say("\n== Structures present in the reference and absent from the output")
    for m in SCORED:
        miss = present & (V[m] == 0)
        say(f"  {NAMES[m]:24s} {int(miss.sum())} of {int(present.sum())} instances "
            f"({100 * miss.sum() / max(1, present.sum()):.2f}%)")

    say("\n== Time and memory per examination (median time excludes the first examination; for clean timings "
        "use scripts/benchmark.py)")
    for m in MODELS:
        t = np.array([np.nan if recs[c]["models"][m].get("note") else recs[c]["models"][m]["time"] for c in ids],
                     dtype=float)
        g = np.array([recs[c]["models"][m]["mem_alloc_gb"] for c in ids], dtype=float)
        if np.isnan(t).all():
            continue
        tt = t[1:] if n > 1 and not np.isnan(t[1:]).all() else t
        mem = ("not measured (CPU)" if np.isnan(g).all()
               else f"median {np.nanmedian(g):.2f} GB, max {np.nanmax(g):.2f} GB")
        say(f"  {NAMES[m]:24s} time median {np.nanmedian(tt):.2f} s, mean {np.nanmean(tt):.2f} s, "
            f"max {np.nanmax(t):.1f} s;  GPU memory {mem}")
    finish()


def parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("input", type=Path, help="directory (searched at any depth) or a text file listing paths")
    ap.add_argument("work", type=Path, help="working directory (created)")
    g = ap.add_argument_group("what to run")
    g.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    g.add_argument("--limit", type=int, help="only the first N examinations")
    g.add_argument("--dry-run", action="store_true", help="list the examinations found and stop")
    g.add_argument("--report-only", action="store_true", help="rebuild the report from finished work")
    g.add_argument("--reference-dir", type=Path,
                   help="existing TotalSegmentator 1.5 mm label maps, named like the inputs, instead of running it")
    g.add_argument("--weights-3mm", type=Path, default=REPO / "weights" / "seglite_ct_3mm.pt")
    g.add_argument("--weights-15mm", type=Path, default=REPO / "weights" / "seglite_ct_1p5mm_adapter.pt")
    g = ap.add_argument_group("finding examinations")
    g.add_argument("--cache", type=Path, help="directory for the examination list and converted files "
                                              "(default: the work directory)")
    g.add_argument("--min-slices", type=int, default=20, help="ignore DICOM series with fewer slices")
    g.add_argument("--all-series", action="store_true", help="keep every CT series of a study, not just one")
    g.add_argument("--rescan", action="store_true", help="search the input again instead of using the saved list")
    g = ap.add_argument_group("resilience")
    g.add_argument("--model-timeout", type=float, default=60,
                   help="minutes one model may take on one examination before it is stopped and retried once")
    g.add_argument("--max-attempts", type=int, default=2, help="tries per examination across runs before it is set aside")
    g.add_argument("--no-cpu-fallback", dest="cpu_fallback", action="store_false",
                   help="fail an examination instead of running a model on the CPU after GPU out-of-memory")
    g.add_argument("--gpu-need-gb", type=float, default=9.5, help="free GPU memory to wait for before each examination")
    g.add_argument("--gpu-wait", type=float, default=120, help="minutes to wait for the GPU before stopping")
    g.add_argument("--min-free-disk-gb", type=float, default=2.0, help="stop when less disk space than this is left")
    g = ap.add_argument_group("analysis")
    g.add_argument("--margin", type=float, default=0.02, help="non-inferiority margin for Dice and NSD")
    g.add_argument("--equivalence", type=float, default=5.0, help="volume equivalence margin, percent")
    g.add_argument("--min-cases", type=int, default=10, help="examinations needed to test a structure's volume")
    g.add_argument("--min-ref-ml", type=float, default=0.0,
                   help="ignore a structure in the volume analysis where its reference volume is below this")
    for name in ("--one", "--one-input", "--one-output"):
        ap.add_argument(name, help=argparse.SUPPRESS)
    return ap


def main():
    a = parser().parse_args()
    if a.one:
        return one(a)
    terminate_as_interrupt()
    stopped = False
    if not a.report_only:
        for w in (a.weights_3mm, a.weights_15mm):
            if not w.exists():
                die(f"weights file not found: {w}")
        if a.reference_dir and not a.reference_dir.is_dir():
            die(f"--reference-dir not found: {a.reference_dir}")
        try:
            with Lock(a.work, ".validation.lock"):
                stopped = run_cases(a)
        except KeyboardInterrupt:
            sys.exit(130)
        if a.dry_run:
            return
    report(a)
    if stopped:
        sys.exit(75)                                        # stopped early for a reason that will pass


if __name__ == "__main__":
    main()
