#!/usr/bin/env python3
"""Put a set of examinations where the benchmark page (bench.html) can load them from this site.

    python3 web/make_bench_list.py --ct '/data/Totalsegmentator/s*/ct.nii.gz' \
        --ref '/out/python/{name}.nii.gz' --names test_ids.txt --limit 10

Writes web/benchdata/list.json and, next to it, one link per file (use --copy for copies):

    {"cases": [{"name": "s0013", "ct": "s0013.nii.gz", "ref": "s0013_ref.nii.gz"}, ...]}

Then open  bench.html?list=benchdata/list.json  on the device.

--ct     glob of CT volumes. An examination is named after its folder when the file is called
         ct.nii.gz (the TotalSegmentator layout), otherwise after the file.
--ref    where the Python label map of an examination is, with {name} for its name. Optional;
         examinations without one are still timed. Give --ref-nearest as well if the nearest-
         neighbour output is benchmarked too.
--names  text file with one examination name per line: only these, in this order.

benchdata/ is for the benchmark only: do not deploy it.
"""
import argparse
import glob
import json
import os
import shutil
import sys
from pathlib import Path


def case_name(path):
    p = Path(path)
    base = p.name[:-7] if p.name.endswith(".nii.gz") else p.stem
    return p.parent.name if base == "ct" else base


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ct", required=True)
    ap.add_argument("--ref")
    ap.add_argument("--ref-nearest")
    ap.add_argument("--names")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "benchdata"))
    ap.add_argument("--copy", action="store_true", help="copy the files instead of linking to them")
    args = ap.parse_args()

    found = {}
    for path in sorted(glob.glob(args.ct)):
        found.setdefault(case_name(path), path)
    if not found:
        sys.exit(f"No file matches {args.ct}")
    names = list(found)
    if args.names:
        names = [n.strip() for n in Path(args.names).read_text().split() if n.strip()]
        missing = [n for n in names if n not in found]
        if missing:
            sys.exit(f"{len(missing)} name(s) in {args.names} have no CT, e.g. {missing[0]}")
    names = names[:args.limit] if args.limit else names

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def place(src, name):
        ext = ".nii.gz" if str(src).endswith(".gz") else ".nii"
        dst = out / (name + ext)
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        if args.copy:
            shutil.copyfile(src, dst)
        else:
            os.symlink(os.path.abspath(src), dst)
        return dst.name

    cases, with_ref = [], 0
    for n in names:
        case = {"name": n, "ct": place(found[n], n)}
        refs = {}
        for key, pattern in (("refined", args.ref), ("nearest", args.ref_nearest)):
            if pattern and os.path.exists(pattern.format(name=n)):
                refs[key] = place(pattern.format(name=n), f"{n}_{'ref' if key == 'refined' else 'ref_nearest'}")
        if refs:
            case["ref"] = refs["refined"] if list(refs) == ["refined"] else refs
            with_ref += 1
        cases.append(case)
    (out / "list.json").write_text(json.dumps({"cases": cases}, indent=1) + "\n")
    print(f"{len(cases)} examination(s), {with_ref} with a Python label map, in {out}")
    print("Open  bench.html?list=" + os.path.relpath(out / "list.json", Path(__file__).resolve().parent))


if __name__ == "__main__":
    main()
