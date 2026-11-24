#!/usr/bin/env python3
"""Write the manifest of the standard benchmark set that bench.html runs.

    python3 web/make_bench_manifest.py                 # web/testdata/bench10/
    python3 web/make_bench_manifest.py DIR --version 2

DIR holds images/<name>.nii.gz (the CT volumes) and python_labels/<name>.nii.gz (the Python
pipeline's label map for each, uint8, on the same grid). The manifest lists, in name order,
each scan's file size and SHA-256 (so that a truncated download is caught) and, for its label
map, the file's size and SHA-256, the SHA-256 of the label array itself (x fastest, the same
quantity the page computes for its own result) and the voxel count of every structure.

`digest` is a SHA-256 over the names and file checksums of the whole set; together with `id`
and `version` it is copied into every result file, so that runs on different devices can be
confirmed to have used the same set. Only the Python standard library is needed.
"""
import argparse
import gzip
import hashlib
import json
import struct
from pathlib import Path

SUBSETS = {"first3": 3}          # name -> the first N of the set


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def nifti(path):
    """(dims, datatype code, raw voxel bytes) of a little-endian NIfTI-1 file."""
    raw = gzip.decompress(path.read_bytes()) if path.name.endswith(".gz") else path.read_bytes()
    if struct.unpack_from("<i", raw, 0)[0] != 348:
        raise SystemExit(f"{path}: not a little-endian NIfTI-1 file")
    dim = struct.unpack_from("<8h", raw, 40)
    datatype, bitpix = struct.unpack_from("<2h", raw, 70)
    offset = int(struct.unpack_from("<f", raw, 108)[0])
    dims = list(dim[1:4])
    n = dims[0] * dims[1] * dims[2] * bitpix // 8
    return dims, datatype, raw[offset:offset + n]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", nargs="?", default=str(Path(__file__).resolve().parent / "testdata" / "bench10"))
    ap.add_argument("--id", default="totalseg-test-first10")
    ap.add_argument("--version", default="1")
    ap.add_argument("--mode", default="refined", help="output detail the Python label maps correspond to")
    args = ap.parse_args()
    root = Path(args.dir)
    images = sorted((root / "images").glob("*.nii.gz"))
    if not images:
        raise SystemExit(f"No scans in {root / 'images'}")

    scans, digest = [], hashlib.sha256()
    for img in images:
        name = img.name[:-7]
        data = img.read_bytes()
        dims, _, _ = nifti(img)
        scan = {"name": name, "file": f"images/{img.name}", "bytes": len(data), "sha256": sha256(data),
                "dims": dims, "voxels": dims[0] * dims[1] * dims[2]}
        digest.update(f"{name} {scan['sha256']}".encode())
        lab = root / "python_labels" / img.name
        if lab.exists():
            ldata = lab.read_bytes()
            ldims, dtype, voxels = nifti(lab)
            if dtype != 2 or ldims != dims:
                raise SystemExit(f"{lab}: expected a uint8 label map of {dims}, found datatype {dtype}, {ldims}")
            counts = {str(l): voxels.count(bytes([l])) for l in range(1, 256)}
            scan["reference"] = {"file": f"python_labels/{lab.name}", "bytes": len(ldata), "sha256": sha256(ldata),
                                 "label_sha256": sha256(voxels), "counts": {k: v for k, v in counts.items() if v}}
            digest.update(f" {scan['reference']['label_sha256']}".encode())
        digest.update(b"\n")
        scans.append(scan)
        print(f"{name}: {scan['bytes'] / 1e6:.1f} MB, {dims[0]}x{dims[1]}x{dims[2]}"
              + (f", {len(scan['reference']['counts'])} structures in the Python label map" if "reference" in scan else ", no label map"))

    manifest = {
        "format": "seglite-ct-benchset/1", "id": args.id, "version": str(args.version), "digest": digest.hexdigest(),
        "mode": args.mode,
        "description": "First 10 examinations of the TotalSegmentator test split in ID order, with the Python pipeline's label maps.",
        "source": "TotalSegmentator CT dataset v2.0.1, https://doi.org/10.5281/zenodo.10047292, CC BY 4.0 (Wasserthal et al., Radiology: AI 2023, https://doi.org/10.1148/ryai.230024)",
        "subsets": {"all": len(scans), **{k: min(n, len(scans)) for k, n in SUBSETS.items()}},
        "bytes": sum(s["bytes"] for s in scans), "scans": scans,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"{len(scans)} scans, {manifest['bytes'] / 1e6:.0f} MB, set {args.id} v{args.version}, digest {manifest['digest'][:16]}...")
    print(f"Wrote {root / 'manifest.json'}")


if __name__ == "__main__":
    main()
