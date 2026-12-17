"""Time and memory of the four models on a set of CT examinations, on the GPU and with the GPU disabled.

    python scripts/benchmark.py INPUT OUT_DIR                          # GPU and CPU, all four models
    python scripts/benchmark.py INPUT OUT_DIR --devices cpu --limit 10 # CPU only, first 10 examinations
    python scripts/benchmark.py INPUT OUT_DIR --report-only

INPUT is what scripts/external_validation.py takes: a directory searched at any depth for NIfTI files and
DICOM CT series, or a list file.  Most people should use run_external.py in the directory above.  Run it on an idle
machine: the script warns if the CPU or the GPU is in use.

Each (model, device) pair runs in its own process, one examination after another, timed from "file
path" to "label map in memory" with the weights reloaded for every examination, as in the paper.
Recorded per examination: wall time, peak GPU memory allocated (GPU runs), and the peak resident memory
of the process and its children so far.

No ground truth is needed or used.  The only accuracy figure is agreement with TotalSegmentator: the Dice
of every output against the TotalSegmentator 1.5 mm output of the same examination (the full analysis
with statistics is scripts/external_validation.py).  GPU and CPU outputs of each model are compared too.

Was it a clean benchmark?  While each model runs, the script samples what everything else on the machine
is doing (CPU used by other processes, other processes on the GPU), and afterwards it repeats the first
few examinations and compares their times with the first pass.  The report gives a verdict per run.

Built to be left alone: restartable; a worker that crashes or hangs is stopped, the examination it was on
is recorded as failed, and the run goes on; a GPU out-of-memory error is retried once; if another job
holds the GPU the run waits for it.

Written to OUT_DIR:
    benchmark.json   hardware, settings and per-examination measurements, keyed by bench0001, ...  <- send back
    benchmark.txt    the summary table                                                           <- send back
    cases.json, case_map.csv   id -> input path.  STAY ON THIS SERVER.
    nifti/, preds/   converted inputs and label maps.  STAY ON THIS SERVER.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Lock, die, free_gb, is_oom, log, prepare_cases, read_json, read_jsonl, terminate_as_interrupt, to_nifti, write_json  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
MODELS = ["dc3", "dc15", "ts3", "ts15"]
NAMES = {"ts15": "TotalSegmentator 1.5 mm", "ts3": "TotalSegmentator 3 mm", "dc3": "DC 3 mm", "dc15": "DC 1.5 mm"}


def peak_rss_gb() -> float:
    """Peak resident memory of this process plus its largest finished child, in GB (Linux: ru_maxrss is KB)."""
    scale = 2**20 if sys.platform != "darwin" else 2**30
    return (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            + resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss) / scale


def hardware(device_list):
    import torch
    info = {"platform": platform.platform(), "python": platform.python_version(), "torch": torch.__version__,
            "cpu": platform.processor() or platform.machine(), "logical_cpus": os.cpu_count(),
            "load_average": os.getloadavg() if hasattr(os, "getloadavg") else None}
    try:
        for line in open("/etc/os-release"):
            if line.startswith("PRETTY_NAME="):
                info["os"] = line.split("=", 1)[1].strip().strip('"')
    except Exception:
        pass
    try:
        info["numpy"] = np.__version__
        info["torch_threads"] = torch.get_num_threads()
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                info["cpu"] = line.split(":", 1)[1].strip()
                break
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal"):
                info["ram_gb"] = round(int(line.split()[1]) / 2**20, 1)
                break
        cores, phys = set(), None
        for line in open("/proc/cpuinfo"):
            if line.startswith("physical id"):
                phys = line.split(":", 1)[1].strip()
            elif line.startswith("core id"):
                cores.add((phys, line.split(":", 1)[1].strip()))
        info["physical_cores"] = len(cores) or None
    except Exception:
        pass
    if sys.platform == "darwin":                          # no /proc: ask sysctl
        def sysctl(key):
            return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=10).stdout.strip()
        for key, name, conv in (("machdep.cpu.brand_string", "cpu", str), ("hw.physicalcpu", "physical_cores", int),
                                ("hw.memsize", "ram_gb", lambda v: round(int(v) / 2**30, 1)),
                                ("hw.perflevel0.physicalcpu", "performance_cores", int)):
            try:
                info[name] = conv(sysctl(key))
            except Exception:
                pass
        info["os"] = f"macOS {platform.mac_ver()[0]}"
    if "cuda" in device_list and torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_count"] = torch.cuda.device_count()
        info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
        info["cuda"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version()
        try:
            info["gpu_driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                                capture_output=True, text=True).stdout.split("\n")[0].strip()
        except Exception:
            pass
        try:
            q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split(",")
            info["gpu_used_mib_at_start"], info["gpu_utilization_at_start"] = int(q[0]), int(q[1])
        except Exception:
            pass
    try:
        from importlib.metadata import version
        info["totalsegmentator"] = version("TotalSegmentator")
    except Exception:
        info["totalsegmentator"] = None
    return info


# ---------------------------------------------------------------------------------------------- worker

def worker(a):
    """Run one model on one device over the examinations listed in a.cases; append one JSON line each."""
    if a.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""          # the GPU is disabled, not merely unused
    import nibabel as nib  # noqa: F401
    import torch

    from external_validation import make_runners
    from seglite_ct.labels import NUM_CLASSES
    if a.threads:
        torch.set_num_threads(a.threads)
    run = make_runners(a.device, a.weights_3mm, a.weights_15mm)[a.model]
    cases = json.loads(Path(a.cases).read_text())
    # No signal handler here: TotalSegmentator starts helper processes that inherit it, and a helper that
    # cannot be terminated makes the run wait for ever.  Results are flushed line by line, so being killed is safe.
    with open(a.out, "a") as f:
        for cid, path in cases:
            rec = {"id": cid, "model": a.model, "device": a.device}
            try:
                if a.device == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                try:
                    t0 = time.time()
                    seg = run(path)
                except Exception as e:
                    if not (a.device == "cuda" and is_oom(e)):
                        raise
                    print(f"  {a.model} {cid}: GPU out of memory; waiting 30 s and trying once more", flush=True)
                    del e
                    torch.cuda.empty_cache()
                    time.sleep(30)
                    torch.cuda.reset_peak_memory_stats()
                    rec["retried_after_oom"] = True
                    t0 = time.time()
                    seg = run(path)
                if a.device == "cuda":
                    torch.cuda.synchronize()
                rec["time"] = time.time() - t0
                lab = np.ascontiguousarray(np.asarray(seg.dataobj).astype(np.uint8))
                rec.update(voxels=int(lab.size), sha1=hashlib.sha1(lab.tobytes()).hexdigest(),
                           counts=np.bincount(lab.ravel(), minlength=NUM_CLASSES).tolist(),
                           gpu_mem_gb=torch.cuda.max_memory_allocated() / 2**30 if a.device == "cuda" else None,
                           peak_rss_gb=peak_rss_gb(), threads=torch.get_num_threads())
                if a.save_dir:
                    Path(a.save_dir).mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(Path(a.save_dir) / f"{cid}.npz", lab=lab)
                print(f"  {a.model} {a.device} {cid}: {rec['time']:.1f} s", flush=True)
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {e}"[:500]
                print(f"  {a.model} {a.device} {cid}: FAILED {rec['error']}", flush=True)
                if a.device == "cuda":
                    torch.cuda.empty_cache()
            f.write(json.dumps(rec) + "\n")
            f.flush()


# ------------------------------------------------------------------------------------------- monitoring

HZ = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100


def _busy_jiffies():
    v = [int(x) for x in open("/proc/stat").readline().split()[1:9]]
    return sum(v) - v[3] - v[4]                           # everything except idle and iowait


def _session_jiffies(sid):
    """CPU time of every process in session `sid` (the worker and whatever it starts)."""
    total, pids = 0, set()
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            f = open(f"/proc/{d}/stat").read().rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            continue
        if int(f[3]) == sid:
            total += int(f[11]) + int(f[12]) + int(f[13]) + int(f[14])
            pids.add(int(d))
    return total, pids


def _gpu_others(pids):
    """(number, MiB) of compute processes on the GPU that are not ours; GPU utilisation is not attributable."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        rows = [r.split(",") for r in out.strip().splitlines() if "," in r]
        other = [int(m) for p, m in rows if int(p) not in pids]
        return len(other), sum(other)
    except Exception:
        return None, None


def run_monitored(cmd, device, progress_file=None, stall_minutes=0, interval=2.0):
    """Run a worker in its own session and sample what the rest of the machine does meanwhile.

    If `progress_file` has not grown for `stall_minutes`, the worker is taken to be hung and is killed.
    """
    import signal
    rec = {"load_start": os.getloadavg()[0], "t_start": time.time()}
    proc = subprocess.Popen(cmd, start_new_session=True)
    last_size, last_change = -1, time.time()
    linux = os.path.exists("/proc/stat")
    cpu, gpu_n, gpu_mib = [], [], []
    if linux:
        b0, (o0, _), t0 = _busy_jiffies(), _session_jiffies(proc.pid), time.time()
    while proc.poll() is None:
        try:
            time.sleep(interval)
        except KeyboardInterrupt:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait()
            raise
        if progress_file and stall_minutes:
            size = os.path.getsize(progress_file) if os.path.exists(progress_file) else 0
            if size != last_size:
                last_size, last_change = size, time.time()
            elif time.time() - last_change > stall_minutes * 60:
                log(f"no progress for {stall_minutes:.0f} min: stopping the worker")
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                rec["stalled"] = True
                break
        if not linux:
            continue
        b1, (o1, pids), t1 = _busy_jiffies(), _session_jiffies(proc.pid), time.time()
        if o1 >= o0:                                       # a child that exited takes its time with it
            cpu.append(max(0.0, ((b1 - b0) - (o1 - o0)) / HZ / (t1 - t0)))
        b0, o0, t0 = b1, o1, t1
        if device == "cuda":
            k, mib = _gpu_others(pids | {proc.pid, os.getpid()})
            if k is not None:
                gpu_n.append(k)
                gpu_mib.append(mib)
    rec.update(exit_code=proc.returncode, load_end=os.getloadavg()[0], seconds=time.time() - rec.pop("t_start"), samples=len(cpu),
               other_cpu_cores_mean=float(np.mean(cpu)) if cpu else None,
               other_cpu_cores_p95=float(np.percentile(cpu, 95)) if cpu else None,
               other_gpu_processes_max=max(gpu_n) if gpu_n else None,
               other_gpu_mib_max=max(gpu_mib) if gpu_mib else None)
    return rec


# ---------------------------------------------------------------------------------------------- driver

GPU_NEED_GB = {"ts15": 9.5, "ts3": 5.5, "dc3": 2.5, "dc15": 3.0}


def gpu_free_gb_smi():
    """Free GPU memory without touching CUDA in this process (so we do not show up as a GPU user)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.splitlines()[0].split(",")
        return int(out[0]) / 1024, int(out[1]) / 1024
    except Exception:
        return None, None


def wait_gpu(need_gb, minutes):
    t0, told = time.time(), False
    while True:
        free, total = gpu_free_gb_smi()
        if free is None or free >= min(need_gb, 0.8 * total):
            return True
        if time.time() - t0 > minutes * 60:
            return False
        if not told:
            log(f"the GPU has {free:.1f} GB free, {need_gb:.1f} GB needed: another job is using it; "
                f"waiting up to {minutes:.0f} min")
            told = True
        time.sleep(30)


def launch(a, model, device, todo, log_file, save_dir=None, monitor_file=None):
    """Run a worker over `todo`.  If it dies or hangs, record the examination it was on and carry on."""
    out, crashes, launch_id = a.out, 0, time.time()
    lst = out / f".cases_{model}_{device}.json"
    base = [sys.executable, __file__, str(a.input), str(out), "--worker", "--model", model, "--device", device,
            "--cases", str(lst), "--out-file", str(log_file), "--weights-3mm", str(a.weights_3mm),
            "--weights-15mm", str(a.weights_15mm)]
    base += ["--threads", str(a.threads)] if a.threads else []
    base += ["--save-dir", str(save_dir)] if save_dir else []
    while todo:
        if device == "cuda" and not wait_gpu(GPU_NEED_GB[model], a.gpu_wait):
            log(f"the GPU did not free up within {a.gpu_wait:.0f} min; skipping {NAMES[model]} on the GPU for now "
                f"(run the same command later to fill it in)")
            break
        # On the CPU every examination gets a fresh process: TotalSegmentator can hang when it starts helper
        # processes from a process that has already run a model on the CPU.
        chunk = todo[:1] if device == "cpu" else todo
        # once some examinations are done, a hang is recognised sooner: 8 times the slowest so far, at least 10 min
        times = [r["time"] for r in read_jsonl(log_file) if "time" in r]
        stall = min(a.stall_minutes, max(10.0, 8 * max(times) / 60)) if times and a.stall_minutes else a.stall_minutes
        write_json(lst, chunk)
        mon = run_monitored(base, device, log_file, stall)
        done = {r["id"] for r in read_jsonl(log_file)}
        mon.update(launch=launch_id, ok=all(c[0] in done for c in chunk))
        if monitor_file:
            with open(monitor_file, "a") as f:
                f.write(json.dumps(mon) + "\n")
        left = [c for c in todo if c[0] not in done]
        if not left:
            break
        if all(c[0] in done for c in chunk):
            todo = left
            continue
        crashes += 1                                     # the worker ended before finishing its list
        why = ("hung: no progress for %.0f min" % stall if mon.get("stalled")
               else f"worker ended unexpectedly (exit code {mon.get('exit_code')}; a negative code is a signal, "
                    f"-9 usually means the system killed it for using too much memory)")
        log(f"{NAMES[model]} on {device}, {left[0][0]}: {why}")
        with open(log_file, "a") as f:
            f.write(json.dumps({"id": left[0][0], "model": model, "device": device, "error": why}) + "\n")
        todo = left[1:]
        if crashes >= a.max_crashes and todo:
            log(f"{crashes} crashes for {NAMES[model]} on {device}: leaving its remaining {len(todo)} examinations")
            with open(log_file, "a") as f:
                for cid, _ in todo:
                    f.write(json.dumps({"id": cid, "model": model, "device": device,
                                        "error": f"not run: {crashes} earlier crashes of this model"}) + "\n")
            break
    lst.unlink(missing_ok=True)


def drive(a):
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    cache = a.cache or out
    found, notes = prepare_cases(a.input, cache, a.limit, a.min_slices, a.all_series, a.rescan)
    for n in notes:
        log("note:", n)
    log(f"{len(found)} examinations: {sum(c['kind'] == 'nifti' for c in found)} NIfTI, "
        f"{sum(c['kind'] == 'dicom' for c in found)} DICOM series")
    if not found:
        die(f"no NIfTI files or DICOM CT series found in {a.input}")
    if a.dry_run:
        for c in found:
            print(f"  {c['id']}  {c['kind']:5s}  {c['source']}")
        for device in a.devices:
            for model in a.models:
                k = min(len(found), a.ts15_cpu_limit) if (device, model) == ("cpu", "ts15") else len(found)
                print(f"  would run {NAMES[model]} on {device}: {k} examinations")
        return False
    if free_gb(out) < 2:
        die(f"less than 2 GB of disk space left in {out}")
    cases, skipped = [], read_json(out / "skipped.json", {})
    for c in found:
        try:
            nii, _, warn = to_nifti(c, cache)
            for w in warn:
                log(f"  {c['id']}: warning: {w}")
            cases.append((c["id"], str(nii)))
        except Exception as e:
            skipped[c["id"]] = f"{type(e).__name__}: {e}"[:300]
            log(f"skipping {c['id']}: {skipped[c['id']]}")
    write_json(out / "skipped.json", skipped)
    if not cases:
        die("none of the examinations could be read")

    hw = hardware(a.devices)
    write_json(out / "hardware.json", hw)
    load = (hw.get("load_average") or [0])[0]
    if load > 1.0:
        log(f"WARNING: load average is {load:.1f}; the CPU is not idle and CPU timings will be inflated")
    if hw.get("gpu_used_mib_at_start", 0) > 500 or hw.get("gpu_utilization_at_start", 0) > 5:
        log(f"WARNING: the GPU is in use ({hw.get('gpu_used_mib_at_start')} MiB, "
            f"{hw.get('gpu_utilization_at_start')}%); GPU timings will be inflated")

    for device in a.devices:
        for model in a.models:
            todo = cases
            if device == "cpu" and model == "ts15":
                todo = cases[:a.ts15_cpu_limit]           # hours otherwise
            logf = out / f"{model}_{device}.jsonl"
            done = {r["id"] for r in read_jsonl(logf)}
            todo = [c for c in todo if c[0] not in done]
            if not todo:
                continue
            log(f"== {NAMES[model]} on {device}: {len(todo)} examinations")
            launch(a, model, device, todo, logf, out / "preds" / f"{model}_{device}",
                   out / f"clean-{model}-{device}.jsonl")
    # second pass over a few examinations: do the times repeat?
    for device in a.devices:
        for model in a.models:
            rlog = out / f"repeat-{model}-{device}.jsonl"
            if not a.repeat or rlog.exists() or (device == "cpu" and model == "ts15"):
                continue
            ok = {r["id"] for r in read_jsonl(out / f"{model}_{device}.jsonl") if "time" in r}
            pool = [c for c in cases if c[0] in ok]
            todo = pool[1:1 + a.repeat] or pool[:1]       # not the first examination: it carries the warm-up
            if not todo:
                continue
            log(f"== repeat: {NAMES[model]} on {device}: {len(todo)} examinations")
            launch(a, model, device, todo, rlog)
    return True


def report(a):
    out = a.out
    hw = read_json(out / "hardware.json", {})
    runs = {}
    for logf in sorted(out.glob("*_*.jsonl")):
        recs = read_jsonl(logf)
        if recs:
            runs[(recs[0]["model"], recs[0]["device"])] = recs
    lines = []

    def say(*x):
        lines.append(" ".join(str(v) for v in x))

    # agreement with TotalSegmentator 1.5 mm (no ground truth is involved)
    agree_file = out / "agreement.json"
    agree = read_json(agree_file, {})
    ref_key = next((k for k in ("ts15_cuda", "ts15_cpu") if (out / "preds" / k).is_dir()), None)
    if ref_key:
        from seglite_ct.metrics import dice_per_class
        for (model, device), recs in runs.items():
            key = f"{model}_{device}"
            if key == ref_key:
                continue
            for r in recs:
                pf, rf = out / "preds" / key / f"{r['id']}.npz", out / "preds" / ref_key / f"{r['id']}.npz"
                if f"{key}/{r['id']}" in agree or not (pf.exists() and rf.exists()):
                    continue
                try:
                    d = dice_per_class(np.load(pf)["lab"], np.load(rf)["lab"])[1:].numpy()
                except Exception:
                    continue                             # a damaged or mismatched file: leave it out
                agree[f"{key}/{r['id']}"] = [None if np.isnan(v) else float(v) for v in d]
        write_json(agree_file, agree)

    def dice_vs_ts(model, device):
        rows = [v for k, v in agree.items() if k.startswith(f"{model}_{device}/")]
        if not rows:
            return "reference" if f"{model}_{device}" == ref_key else "-"
        m = np.array(rows, dtype=float)
        with np.errstate(all="ignore"):
            import warnings
            warnings.simplefilter("ignore")
            return f"{np.nanmean(np.nanmean(m, 0)):.3f} (n={len(rows)})"

    say("System")
    rows = [("CPU", f"{hw.get('cpu')}; {hw.get('physical_cores')} cores, {hw.get('logical_cpus')} threads; "
                    f"PyTorch uses {hw.get('torch_threads')} threads"),
            ("Memory", f"{hw.get('ram_gb')} GB"),
            ("GPU", f"{hw.get('gpu')} ({hw.get('gpu_memory_gb')} GB) x {hw.get('gpu_count')}; driver "
                    f"{hw.get('gpu_driver')}, CUDA {hw.get('cuda')}, cuDNN {hw.get('cudnn')}" if hw.get("gpu")
             else "none used"),
            ("Operating system", f"{hw.get('os') or ''} ({hw.get('platform')})"),
            ("Software", f"Python {hw.get('python')}, PyTorch {hw.get('torch')}, NumPy {hw.get('numpy')}, "
                         f"TotalSegmentator {hw.get('totalsegmentator')}"),
            ("At start", f"load average {(hw.get('load_average') or [float('nan')])[0]:.1f}"
                         + (f"; GPU {hw.get('gpu_used_mib_at_start')} MiB in use, "
                            f"{hw.get('gpu_utilization_at_start')}% utilisation"
                            if hw.get("gpu_used_mib_at_start") is not None else ""))]
    for k, v in rows:
        say(f"  {k:18s}{v}")
    say("\nTime per examination in seconds (median and mean exclude the first examination); memory in GB")
    say(f"{'Model':26s}{'Device':6s}{'n':>4s}{'failed':>7s}{'median':>9s}{'mean':>9s}{'IQR':>16s}{'max':>8s}"
        f"{'first':>8s}{'GPU mem max':>13s}{'RAM peak':>10s}{'threads':>9s}   Dice vs TotalSegmentator 1.5 mm")
    for device in ("cuda", "cpu"):
        for model in MODELS:
            recs = runs.get((model, device))
            if not recs:
                continue
            ok = [r for r in recs if "time" in r]
            if not ok:
                say(f"{NAMES[model]:26s}{device:6s}{0:4d}{len(recs):7d}")
                continue
            t = np.array([r["time"] for r in ok])
            tt = t[1:] if len(t) > 1 else t
            q1, q3 = np.percentile(tt, [25, 75])
            g = [r["gpu_mem_gb"] for r in ok if r.get("gpu_mem_gb") is not None]
            say(f"{NAMES[model]:26s}{device:6s}{len(ok):4d}{len(recs) - len(ok):7d}{np.median(tt):9.2f}{tt.mean():9.2f}"
                f"{f'{q1:.2f}-{q3:.2f}':>16s}{t.max():8.1f}{t[0]:8.1f}"
                f"{(f'{max(g):.2f}' if g else '-'):>13s}{max(r['peak_rss_gb'] for r in ok):10.2f}"
                f"{ok[0].get('threads', ''):>9}   {dice_vs_ts(model, device)}")
    vox = sorted({r["id"]: r["voxels"] for recs in runs.values() for r in recs if "voxels" in r}.values())
    if vox:
        say(f"\nExaminations: {len(vox)}; voxels (millions) median {np.median(vox) / 1e6:.1f}, "
            f"range {vox[0] / 1e6:.1f}-{vox[-1] / 1e6:.1f}")
    if {d for _, d in runs} == {"cuda", "cpu"}:
        say("\nGPU and CPU outputs of the same model")
    for model in MODELS:
        g = {r["id"]: r for r in runs.get((model, "cuda"), []) if "sha1" in r}
        c = {r["id"]: r for r in runs.get((model, "cpu"), []) if "sha1" in r}
        both = sorted(set(g) & set(c))
        if not both:
            continue
        same = sum(g[i]["sha1"] == c[i]["sha1"] for i in both)
        rel = []
        for i in both:
            a_, b_ = np.array(g[i]["counts"][1:], float), np.array(c[i]["counts"][1:], float)
            k = a_ > 0
            if k.any():
                rel.append(np.abs(b_[k] - a_[k]) / a_[k])
        rel = np.concatenate(rel) if rel else np.zeros(1)
        say(f"  {NAMES[model]:26s}identical label maps in {same} of {len(both)}; structure volumes differ by "
            f"median {100 * np.median(rel):.3f}%, 99th percentile {100 * np.percentile(rel, 99):.2f}%")
    # ---- was it a clean benchmark?
    ncpu = hw.get("logical_cpus") or 1
    say("\nWas it a clean benchmark?  (other CPU = cores used by everything except the benchmark while it ran;"
        "\n repeat = time of a second pass over the same examinations divided by the first)")
    say(f"{'Model':26s}{'Device':6s}{'other CPU mean / p95':>22s}{'other GPU procs / MiB':>23s}{'load start-end':>16s}"
        f"{'repeat':>8s}   Verdict")
    verdicts, clean_json = [], {}
    for device in ("cuda", "cpu"):
        for model in MODELS:
            recs = runs.get((model, device))
            cf = out / f"clean-{model}-{device}.jsonl"
            if not recs or not cf.exists():
                continue
            segs = read_jsonl(cf)
            if not segs:
                continue
            have = [s_ for s_ in segs if s_["other_cpu_cores_mean"] is not None]
            cpu_mean = (sum(s_["other_cpu_cores_mean"] * s_["samples"] for s_ in have) / max(1, sum(s_["samples"] for s_ in have))
                        if have else None)
            cpu_p95 = max((s_["other_cpu_cores_p95"] for s_ in have), default=None)
            gn = max((s_["other_gpu_processes_max"] for s_ in segs if s_["other_gpu_processes_max"] is not None), default=None)
            gm = max((s_["other_gpu_mib_max"] for s_ in segs if s_["other_gpu_mib_max"] is not None), default=None)
            first = {r["id"]: r["time"] for r in recs if "time" in r}
            rf = out / f"repeat-{model}-{device}.jsonl"
            ratios = []
            if rf.exists():
                for r in read_jsonl(rf):
                    if "time" in r and r["id"] in first:
                        ratios.append(r["time"] / first[r["id"]])
            ratio = float(np.median(ratios)) if ratios else None
            why = []
            if cpu_mean is None:
                why.append("other CPU use not measured")
            elif cpu_mean > max(1.0, 0.05 * ncpu):
                why.append(f"other processes used {cpu_mean:.1f} cores on average")
            elif cpu_p95 is not None and cpu_p95 > max(2.0, 0.15 * ncpu):
                why.append(f"bursts of other CPU use (95th percentile {cpu_p95:.1f} cores)")
            if device == "cuda" and gn:
                why.append(f"{gn} other process(es) on the GPU holding up to {gm} MiB")
            if ratio is not None and not 0.9 <= ratio <= 1.1:
                why.append(f"times did not repeat (second pass {ratio:.2f} x the first)")
            if any(s_.get("stalled") for s_ in segs):
                why.append("a worker hung and was stopped")
            if any(r.get("retried_after_oom") for r in recs):
                why.append("GPU out of memory occurred and was retried")
            breaks = len({s_.get("launch") for s_ in segs}) - 1 + sum(not s_.get("ok", True) for s_ in segs)
            if breaks:
                why.append(f"run was interrupted, crashed or resumed {breaks} time(s)")
            failed = sum("error" in r for r in recs)
            if failed:
                why.append(f"{failed} examination(s) failed")
            verdict = "CLEAN" if not why else "CHECK: " + "; ".join(why)
            verdicts.append(not why)
            clean_json[f"{model}_{device}"] = {"other_cpu_cores_mean": cpu_mean, "other_cpu_cores_p95": cpu_p95,
                                              "other_gpu_processes_max": gn, "other_gpu_mib_max": gm,
                                              "repeat_ratio": ratio, "segments": segs, "verdict": verdict}
            say(f"{NAMES[model]:26s}{device:6s}"
                f"{(f'{cpu_mean:.2f} / {cpu_p95:.2f}' if cpu_mean is not None else '-'):>22s}"
                f"{(f'{gn} / {gm}' if gn is not None else '-'):>23s}"
                f"{segs[0]['load_start']:8.1f}-{segs[-1]['load_end']:<7.1f}"
                f"{(f'{ratio:.2f}' if ratio is not None else '-'):>8s}   {verdict}")
    if verdicts:
        say(f"\nOverall: {'CLEAN: every run met the criteria' if all(verdicts) else f'{sum(verdicts)} of {len(verdicts)} runs clean; see the CHECK lines'}."
            f"  Criteria: other CPU use below {max(1.0, 0.05 * ncpu):.1f} cores on average, no other process on the GPU,"
            " repeat within 10%, no interruption, no failure.  Not detectable here: thermal throttling and"
            " contention for disk or memory bandwidth.")
    for (model, device), recs in runs.items():
        for r in recs:
            if "error" in r:
                say(f"  FAILED {NAMES[model]} {device} {r['id']}: {r['error']}")
    skipped = read_json(out / "skipped.json", {})
    for cid, why in skipped.items():
        say(f"  SKIPPED {cid}: {why}")
    (out / "benchmark.txt").write_text("\n".join(lines) + "\n")
    write_json(out / "benchmark.json", ({
        "hardware": hw, "runs": {f"{m}_{d}": recs for (m, d), recs in runs.items()},
        "cleanliness": clean_json, "dice_vs_totalsegmentator_1p5mm": agree, "reference": ref_key,
        "skipped": skipped}))
    print("\n".join(lines))
    print(f"\nSend back: {out / 'benchmark.json'} and {out / 'benchmark.txt'}")


def parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("input", type=Path, help="directory (searched at any depth) or a text file listing paths")
    ap.add_argument("out", type=Path, help="output directory (created)")
    g = ap.add_argument_group("what to run")
    g.add_argument("--devices", nargs="+", default=["auto"], choices=["auto", "cuda", "cpu"],
                   help="auto = the GPU if there is one, then the CPU")
    g.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    g.add_argument("--limit", type=int, help="only the first N examinations")
    g.add_argument("--ts15-cpu-limit", type=int, default=10,
                   help="examinations for TotalSegmentator 1.5 mm on the CPU (it takes many minutes each)")
    g.add_argument("--threads", type=int, help="CPU threads for PyTorch (default: its own choice)")
    g.add_argument("--repeat", type=int, default=3,
                   help="examinations run a second time per model and device, to check that times repeat (0 = off)")
    g.add_argument("--dry-run", action="store_true", help="list what would be run and stop")
    g.add_argument("--report-only", action="store_true", help="rebuild the report from finished work")
    g.add_argument("--weights-3mm", type=Path, default=REPO / "weights" / "seglite_ct_3mm.pt")
    g.add_argument("--weights-15mm", type=Path, default=REPO / "weights" / "seglite_ct_1p5mm_adapter.pt")
    g = ap.add_argument_group("finding examinations")
    g.add_argument("--cache", type=Path, help="directory for the examination list and converted files "
                                              "(default: the output directory)")
    g.add_argument("--min-slices", type=int, default=20, help="ignore DICOM series with fewer slices")
    g.add_argument("--all-series", action="store_true", help="keep every CT series of a study, not just one")
    g.add_argument("--rescan", action="store_true", help="search the input again instead of using the saved list")
    g = ap.add_argument_group("resilience")
    g.add_argument("--stall-minutes", type=float, default=60,
                   help="stop a worker that has finished no examination for this long (0 = never)")
    g.add_argument("--max-crashes", type=int, default=3, help="crashes of one model on one device before giving up on it")
    g.add_argument("--gpu-wait", type=float, default=120, help="minutes to wait for a busy GPU")
    for name in ("--worker",):
        ap.add_argument(name, action="store_true", help=argparse.SUPPRESS)
    for name in ("--model", "--device", "--cases", "--out-file", "--save-dir"):
        ap.add_argument(name, help=argparse.SUPPRESS)
    return ap


def main():
    a = parser().parse_args()
    if a.worker:
        a.out = a.out_file
        return worker(a)
    terminate_as_interrupt()
    if not a.report_only:
        for w in (a.weights_3mm, a.weights_15mm):
            if not w.exists():
                die(f"weights file not found: {w}")
        import torch
        has_gpu = torch.cuda.is_available()
        if "auto" in a.devices:
            a.devices = (["cuda"] if has_gpu else []) + ["cpu"]
        elif "cuda" in a.devices and not has_gpu:
            log("PyTorch sees no GPU: running on the CPU only")
            a.devices = [d for d in a.devices if d != "cuda"] or ["cpu"]
        a.devices = list(dict.fromkeys(a.devices))
        try:
            with Lock(a.out, ".benchmark.lock"):
                ran = drive(a)
        except KeyboardInterrupt:
            log("stopped on request; run the same command to continue where it left off")
            sys.exit(130)
        if not ran:
            return
    report(a)


if __name__ == "__main__":
    main()
