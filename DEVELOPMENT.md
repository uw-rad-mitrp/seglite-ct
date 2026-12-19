# SegLite in the browser: development notes

The short description is in [README.md](README.md). This file is the dated record of how the site
works and what was checked.

## One site for both models: SegLite (2026-12-18)

With two models in it the site is named **SegLite**; the models keep their names, SegLite-CT and
SegLite-MR (as do the Python packages `seglite_ct` and `seglite_mr`). Older notes below that call
the site SegLite-CT predate this.

- Changed: page titles, the heading and introduction, the description and `og:` texts,
  `manifest.webmanifest`, the logo's alternative text, the README, and the console prefix.
- `img/logo.webp`, `img/logo-dark.webp` and `img/social.png` are the earlier artwork with the
  "-CT" cut off (the social image re-centred); the mark and the icons are unchanged. They are a
  stand-in until artwork for the new name is supplied.
- Kept on purpose: what a result says made it. DICOM manufacturer, algorithm name and structure
  set label are the model's name. For DICOM input the label map's NIfTI description is
  `SegLite-CT (browser)` or, new, `SegLite-MR (browser)`; for NIfTI input the source header is
  copied as before. CT label maps stay byte-identical. Download names keep
  `seglite-ct` / `seglite-mr`. Also kept: the browser storage keys (`seglite-ct-run`,
  `seglite-ct-isolate`, `seglite-ct-bench-v1`), the benchmark's file formats and names, and the
  name of the local certificate authority made by `serve.py`, so nothing saved or installed
  earlier stops working.
- **The address (2026-12-18).** The repository was renamed from `uw-rad-mitrp/seglite-ct` to
  `uw-rad-mitrp/seglite` and this work was published to `main`, so the site is at
  `https://uw-rad-mitrp.github.io/seglite/`; `og:url`, `og:image` and the README point there. The
  old Pages address `.../seglite-ct/` now answers 404 (GitHub Pages does not redirect after a
  rename; git and github.com links to the old repository name do redirect). Checked on the live
  site in headless Chromium: s0015 (MR, refined) gives the same bytes as the local run, with no
  console messages and requests to the site's own origin only.
- Checked in headless Chromium after the change: s0013 (CT, refined) gives the same bytes as
  before, s0015 (MR, refined, NIfTI) the same labels as on 2026-12-17, and both pages load with the
  cropped logo and no console errors. The MR description for DICOM input was not run again.

## MR: SegLite-MR in the same page (2026-12-17)

The page now carries a second model, SegLite-MR (50 structures of TotalSegmentator's `total_mr`
task, same network design, `seglite_mr_3mm.pt` at iteration 6000). "Scan type" at the top of
step 1 chooses CT (the default) or MR; `?modality=mr` in the address starts with MR. Everything
below about CT still holds, and the CT path gives the same bytes as before (see the checks).

How it is put together:

- `model_mr/` is a copy of `models/seglite_mr_onnx/`, written by
  `python scripts/export_onnx.py weights/seglite_mr_3mm.pt models/seglite_mr_onnx --mr`. Same
  seven graphs and the same `meta.json` layout as `model/`, with `modality: "mr"`, `percentiles`,
  `unit_mean`, `unit_std` and `air` in place of the `hu_*` keys, and an empty clean-up list.
- The worker is started for one model (`worker.js?model=mr` reads `model_mr/`). Changing the scan
  type ends the worker, starts one for the other model and clears the scan, which has to be
  chosen again (what counts as a usable DICOM series differs). Only one model is in memory.
- What differs follows `meta.modality` (absent in the CT file, read as `ct`), mirroring
  `seglite_mr/infer.py` and `seglite_mr/preprocess.py`:
  - **Intensities.** `pipeline.js::unitRange` finds the 0.5th and 99.5th percentiles of the scan
    on its own grid as `to_unit` does: every k-th voxel with k = floor(N / 2,000,000), counted in
    the order of an (X,Y,Z) array with z fastest (the page stores x fastest, so the indices are
    converted), non-finite values left out, and the linear interpolation of `torch.quantile` in
    float32. `toUnit` then makes a float32 copy scaled to [0, 1] (NaN counts as the lower
    percentile); that copy is resampled to 3 mm and freed. `buildInput` applies
    `(u - 0.25) / 0.25` and pads with `meta.air` (-1). The copy costs four bytes per voxel of
    the scan for the length of the resampling.
  - **No body box.** `bodyBox` is not called for MR; the network is given the whole volume.
  - **No clean-up.** The list is empty, so "Remove stray islands" is hidden.
  - **Warnings.** The "does not look like CT in Hounsfield units" warning is CT only. With MR
    chosen, a volume whose values look like CT (minimum below -200, maximum above 200 and a
    0.5th percentile of -900 or less) gets a note to choose CT instead.
- **DICOM input.** `dicom.js` accepts Modality MR and the MR Image, Enhanced MR Image and Legacy
  Converted Enhanced MR Image storage classes when the MR model is chosen, and refuses CT there
  (and MR under CT, as before). RescaleSlope / RescaleIntercept are applied when present.
- **Viewer.** MR has no fixed windows: "Standard" is the scan's percentile range, "Brighter" its
  lower half, "Darker" 1.6 times it. The hover read-out says `intensity <value>`, not HU. A scan
  stored as whole numbers within 16 bits is shown as it is; otherwise the picture is the
  percentile range in 10,000 steps and the read-out converts back (4 significant digits).
- **Table and CSV.** No mean / SD for MR (the values have no unit and are not comparable between
  scans): the two columns are hidden and the CSV has `label_id,structure,volume_mL,voxels` only.
  Downloads are named `..._seglite-mr...`.
- **DICOM output.** Offered for MR DICOM input as for CT, with "SegLite-MR" as manufacturer,
  algorithm name and structure set label. 46 of the 50 structures have a code in
  TotalSegmentator's SNOMED table, already in `codes.js`. `lung_left` and `lung_right` were added
  by hand (39607008 Lung, with the laterality modifier). `vertebrae` and `intervertebral_discs`
  have no entry and are written with the existing fallback: a private `99TOTALSEG` code carrying
  the name. The page says so under "About".

**Credit for the MRI dataset (2026-12-18).** SegLite-MR was trained on the TotalSegmentator MRI
dataset v3.0.0 (Wasserthal and Akinci D'Antonoli, University Hospital Basel;
<https://doi.org/10.5281/zenodo.22688334>, all versions 10.5281/zenodo.11367004). Its Zenodo
record, read on 2026-12-18, gives the licence as CC BY 4.0, states no further restriction, and
asks that the paper be cited, linking <https://arxiv.org/abs/2405.19492>. The front page, its
footer and the README carry that credit. The record lists no journal DOI, so the arXiv link is
used; no MRI scan is distributed with the site.

### MR checks (2026-12-17)

Headless Chromium (Playwright build 1243), WebAssembly with 4 threads, 4-core Linux machine, page
served by `serve.py`. Reference: `python -m seglite_mr.infer` on CPU in float32 (with `--nearest`
for the nearest rows). Scans: `s0015` (256x256x140, 1.4 mm, abdomen; sampling step 4) and `s0027`
(512x30x512, 0.45 x 6 x 0.45 mm, head; step 3) of the TotalSegmentator MRI dataset v3.0.0.
Compared on the scan's own grid, from the label map the page downloads:

| Scan, input, mode | Voxels differing | Min / mean Dice over structures present |
|---|---|---|
| s0015, NIfTI, refined | 908 of 9.18 M (0.0099%) | 0.9841 / 0.99904 (31 structures) |
| s0015, NIfTI, nearest | 1,142 of 9.18 M (0.0124%) | 0.9739 / 0.99878 |
| s0015, DICOM MR series (140 files, LPS), refined | 908 of 9.18 M | as NIfTI |
| s0027, NIfTI, refined | 519 of 7.86 M (0.0066%) | 0.9953 / 0.99751 (3 structures) |
| s0027, NIfTI, nearest | 631 of 7.86 M (0.0080%) | 0.9997 / 0.99991 |

For comparison the CT path was validated at 0.005% to 0.009% of voxels (see Measurements). s0015
is a little above that range; its lowest Dice is label 28 (left iliac vein), 62 voxels in the
reference, where one voxel differs. How much of the difference comes from the ONNX graphs and
how much from the JavaScript resampling was not separated for MR.

- The percentiles from `unitRange` equal Python's exactly on both scans (0 and 542; 0 and 1498).
- Low-memory mode gives the same bytes as fast mode (s0015 and s0027, refined).
- **CT unchanged.** s0013 (refined, nearest, refined in low memory) run on the code before and
  after this change: label maps and CSV files are byte-identical, and s0013 refined still differs
  from the Python label map in 684 voxels. After switching CT to MR and back in one page, s0013
  gives the same bytes again.
- In one page: an MR DICOM series under CT is refused ("modality is MR, not CT"); after choosing
  MR it loads and runs; a CT NIfTI under MR gets the "looks like CT" note; back under CT the HU
  columns and "Remove stray islands" return. No console errors and no request to another origin.
- The DICOM series was made from s0015 with pydicom (classic MR Image Storage, one file per
  slice). The DICOM Segmentation from it reads back with pydicom: 31 segments, 1,903 frames, as
  many voxels set as the label map has labelled, source class MR Image Storage, SCT codes for
  spleen and left lung, private codes for the two structures named above. The RT Structure Set
  has 31 ROIs and 2,731 contours.

Not checked: real scanner MR DICOM (including enhanced multi-frame MR and series with rescale
values), MR stored as real numbers (the scaled picture and read-out), WebGPU, any phone, tablet,
Safari or Firefox, the DICOM outputs in a viewer or planning system, and the benchmark page,
which still runs CT only.

## Branding, standards and static hosting (2026-11-24)

Later the same day the benchmark page's "Compute on" default changed from "CPU (WebAssembly)" to
"Automatic", the same as the app. Older notes below that describe the benchmark's default as CPU
predate this; results files record the backend asked for and the one used.

- **Logos.** `img/logo.webp` (wordmark) and `img/mark.webp` come from the supplied artwork;
  `-dark` variants recolour the ink and slate for dark backgrounds and are chosen with
  `<picture>` / `prefers-color-scheme`. Icons (`favicon.ico`, `img/icon-*.png`,
  `img/apple-touch-icon.png`), `manifest.webmanifest` and `img/social.png` are made from the mark.
- **Style.** `css/app.css` takes its colours from the logo (ink `#012d33`, orange `#fc4000`, slate
  `#5c6a78`), in light and dark through `light-dark()`. System fonts only; nothing is fetched from
  another origin and the content-security policy is unchanged.
- **Hosts that cannot send headers (GitHub Pages).** WebAssembly threads need a cross-origin
  isolated page. Where the two headers are not sent, `js/isolate.js` registers `sw.js`, which adds
  them to this site's own responses, and reloads the page once. It caches nothing. Where the
  headers are sent (`serve.py`, `_headers`) it is not registered. Checked in headless Chromium 153
  on `python3 -m http.server`: isolated after one reload, 4 threads, the app on s0013 and the first
  3 benchmark scans gave the usual label maps. Not checked in Safari or Firefox; without a service
  worker (a private window in Firefox) the app runs on one thread.
- `.nojekyll` makes GitHub Pages serve `_headers` and the other files as they are.

The tool and the pages are named **SegLite-CT** (2026-11-24; before that, totalseg-small). The name
is in the page titles and headings, the names of downloaded files (`<scan>_seglite-ct.nii.gz`,
`seglite-ct-bench_….json`), the manufacturer and description fields of the DICOM and NIfTI files
written, the results-file format (`seglite-ct-bench/1`, the same content as
`totalseg-small-bench/1` before it), the manifest format (`seglite-ct-benchset/1`; the old one is
still read) and the browser storage keys (a benchmark interrupted before the rename is not offered
for resuming). The Python package is `seglite_ct`. Still under the old name: the validation zips in
`testdata/`, the benchmark set id `totalseg-test-first10` (TotalSegmentator's test split), and the
dated history below wherever it quotes file names of the time.

A static web page that segments a CT volume with the compact network, entirely on the user's
machine. Files are read with the browser's file API and processed in a Web Worker; nothing is
uploaded. **Research use only. Not a medical device.**

## Run

```bash
python3 web/serve.py
```

Then open <http://127.0.0.1:8377/>. For another device on the network (a phone, a tablet) use
`python3 web/serve.py --lan`: see [Running on a phone or tablet](#running-on-a-phone-or-tablet). Any static host works. For full speed the host should send
the headers in [`_headers`](_headers) (also sent by `serve.py`):

- `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` make the
  page cross-origin isolated, which WebAssembly needs for threads. Without them (e.g. GitHub Pages)
  the app still works but runs on one thread.
- `Content-Security-Policy` restricts the page to its own origin. `index.html` repeats it in a
  `<meta>` tag, so the "cannot talk to any other server" guarantee holds on any host.

## Model files

`model/` holds three ONNX graphs and `meta.json`, written by
[`scripts/export_onnx.py`](../scripts/export_onnx.py):

```bash
python scripts/export_onnx.py weights/seglite_ct_3mm.pt web/model --verify ct1.nii.gz ct2.nii.gz
```

The network is split so that JavaScript can do what `seglite_ct/infer.py` does and keep only
slabs of the big tensors in memory: `trunk.onnx` (everything up to the head), `head.onnx` (the
full-resolution 3x3x3 convolution, run slab by slab with the instance-norm statistics accumulated
across slabs) and `classify.onnx` (the linear classifier + argmax, used for the 3 mm label map and
for the boundary voxels on the native grid). The low-memory mode also runs the trunk in pieces
(`stem.onnx`, `norm1.onnx`, `down.onnx`, `rest.onnx`, made from `trunk.onnx` by
`web/split_trunk.py`, which the export script runs): see "Memory: the two modes" below. `--verify` compares the graphs with PyTorch on real
scans. `meta.json` also carries the classifier weights and the clean-up class list; the list is the
package's own (`postprocess.default_classes()`, empty while `postprocess_classes.json` does not
exist) unless `--postprocess-classes results/postprocess_val_v2.json` is given, as it was for the
files currently in `model/` (7 structures: left adrenal gland, vertebrae T11 and C6, four ribs).

## What the page does

1. **Read.** One NIfTI file, or one DICOM CT series (folder or multiple files; classic or enhanced
   multi-frame; uncompressed or compressed), parsed in the worker.
2. **Preprocess**, as `seglite_ct/preprocess.py`: reorient to RAS, cut down to the bounding
   box of the body (see "Body box" below), Gaussian-smoothed trilinear resampling to 3 mm, clip to
   [-1024, 1500] HU, normalise, centre small scans in air.
3. **Network** with onnxruntime-web on WebAssembly (threads + SIMD) or WebGPU.
4. **Labels on the scan's own grid**: nearest neighbour, or (default) copy where the 3 mm
   neighbourhood is uniform and classify trilinearly interpolated features at boundary voxels.
   Optional **clean-up** ("Remove stray islands", off by default as in Python): as
   `postprocess.remove_islands`, keep the largest 26-connected component of selected structures on
   the 3 mm grid, give the other voxels their next-best label, and restrict refined boundary voxels
   to the labels of their 8 neighbours. The structures come from `meta.json`; the option is hidden
   when the list is empty.
5. **Review and export**: tri-planar viewer, table of volume and mean / standard deviation of HU per
   structure (SD is the population SD, divisor N, over the scan's unclipped values on its own grid),
   label map as `.nii.gz` on the input grid, the table as CSV (all 117 structures; mean and SD are
   empty for structures not found). For DICOM input also a **DICOM Segmentation** object and an
   **RT Structure Set**, see "DICOM output" below.

### Body box (2026-11-23)

The network normalises its features with statistics over everything it is given, so a scan with a
wide reconstruction field of view (mostly air) shifts them. The Python pipeline therefore runs on
the bounding box of the body (`preprocess.body_box`, `run_in_body_box`), and the page does the same
(`bodyBox` and `pasteBox` in `js/geometry.js`), in both memory modes and with clean-up:

- On the scan in RAS orientation on its own grid, every 2nd voxel along each axis is looked at and
  those above -500 HU are marked. Per axis, with `i0` and `i1` the first and last marked index of
  that coarse grid, the box is `[max(0, 2*i0 - m), min(n, 2*(i1 + 1) + m))` with
  `m = ceil(20 mm / spacing) + 2` voxels.
- If nothing is marked, or the box is the whole volume, nothing changes. Otherwise resampling, the
  network and the labelling work on the box alone (same spacing), and its labels are written into a
  label map of the whole grid that is zero elsewhere.
- The box is found when the scan is loaded, so the "Network grid" line, the size limit and the
  benchmark's `grid` / `padded` describe the box. The resampler reads the box straight out of the
  stored scan; no cropped copy is made.
- Results files written with the crop carry `"body_crop": true` at the top level; files without the
  field are from before it. A run interrupted before the change is not resumed into one after it.

Checks (headless Chromium 153, Linux, WebAssembly, 4 threads):

- The box equals Python's for all 10 scans of the benchmark set. Four are not cut (s0013, s0235,
  s0236, s0291) and their label-map SHA-256 is unchanged; six lose rows along the
  anterior-posterior axis only (for example s0029 300 to 260, s0244 288 to 264 starting at row 8).
- Resampling the box in place gives the same numbers, bit for bit, as resampling a cut-out copy
  (node, the six cut scans).
- The benchmark set's Python label maps were regenerated with the current Python code (set
  version 2). They were made on a CPU (fp32); those of version 1 were made on a GPU. In Python the
  two versions differ from each other in 442,885 voxels, of which the crop accounts for 440,238
  (CPU with against CPU without, all in the six cut scans, 0.1% to 1.0% of each) and CPU against
  GPU for 7,012.
- Browser against the regenerated Python label maps: 12,118 of 206,502,122 voxels differ
  (0.0059%); mean Dice per scan 0.9985 to 0.9998; lowest single-structure Dice 0.923 (the 7-voxel
  `rib_left_6` of s0235, as before). Fast and low memory gave the same SHA-256 for all 10.

  | scan | grid at 3 mm | voxels differing | of |
  |---|---|---|---|
  | s0013 | 116 x 88 x 150 | 684 | 12,167,925 |
  | s0029 | 150 x 130 x 211 (was 150 x 150 x 211) | 3,027 | 37,980,000 |
  | s0038 | 120 x 111 x 166 (was 120 x 120 x 166) | 709 | 19,180,800 |
  | s0040 | 146 x 125 x 210 (was 146 x 146 x 210) | 3,291 | 35,650,701 |
  | s0119 | 146 x 125 x 172 (was 146 x 146 x 172) | 1,347 | 29,446,207 |
  | s0230 | 110 x 106 x 108 (was 110 x 110 x 108) | 544 | 10,598,497 |
  | s0235 | 101 x 82 x 122 | 673 | 8,066,870 |
  | s0236 | 126 x 99 x 154 | 812 | 15,367,968 |
  | s0244 | 144 x 132 x 144 (was 144 x 144 x 144) | 676 | 23,804,928 |
  | s0291 | 126 x 113 x 126 | 355 | 14,238,226 |

- The app on s0029: same label map as the benchmark (3,027 voxels from Python), nothing labelled
  outside the box, and the scan details read "150 × 130 × 211 at 3 mm (the body only: 300 × 260 ×
  422 of the scan's voxels)".
- Earlier sections of this file quote "14,604 of 206,502,122" and per-scan SHA-256 "as before";
  those are for version 1 of the set and the pipeline without the crop.
- Not redone: the validation zips in `testdata/` still hold label maps made without the crop
  (s0013 is unaffected; s0029 is cut), and a wide-field-of-view scan, the case the crop is for, was
  not among those tested here.

## Supported input

- NIfTI-1 and NIfTI-2, single file, optionally gzipped; integer or float data; any orientation.
  4D files use the first volume.
- DICOM CT, as a folder or a selection of files. Files that are not part of the chosen series
  (other series, localizers, dose reports, DICOMDIR, non-DICOM files) are set aside and listed.
  - **Objects:** CT Image Storage (one file per slice), Enhanced CT and Legacy Converted Enhanced
    CT (multi-frame; geometry and rescale are read from the shared and per-frame functional groups).
  - **Encodings:** Implicit / Explicit VR Little Endian, Explicit VR Big Endian, Deflated Explicit
    VR Little Endian, Encapsulated Uncompressed; defined- or undefined-length sequences.
  - **Compression:** RLE Lossless, JPEG Lossless (both transfer syntaxes), JPEG Baseline / Extended
    (8 and 12 bit), JPEG-LS (lossless and near-lossless), JPEG 2000 (lossless and lossy), HTJ2K
    (all three). JPEG Lossless, sequential JPEG and RLE are decoded by code in `js/codecs.js`;
    JPEG-LS, JPEG 2000 and HTJ2K by CharLS, OpenJPEG and OpenJPH compiled to WebAssembly
    (`vendor/codecs/`, about 0.2 to 0.35 MB each), fetched from the page's own origin the first
    time a file needs one. That is the only thing the page loads after "Ready"; with the network
    disconnected, uncompressed, RLE and JPEG series still open and the others report that the
    decoder could not be loaded.
  - Slices are sorted by position along the slice normal; rescale slope/intercept (per frame for
    multi-frame), signed/unsigned and BitsStored are applied. A series stored with lossy
    compression is segmented and a note says so.

Refused with a message:

- DICOM stored as video, JPEG XL, JPIP or multi-component JPEG 2000; progressive or colour JPEG;
  pixel data that is not 16-bit greyscale.
- Non-CT modalities, secondary captures, and series with missing slices, non-uniform slice
  spacing, several images at one position (multiple phases in one folder), mixed image sizes or
  orientations, or gantry tilt.
- Two-file NIfTI/Analyze (`.hdr` + `.img`).
- Scans above 9 million voxels at 3 mm after padding (the Python tool tiles those; the page does not).

## DICOM output

Offered when the scan was loaded from DICOM; both are built in the worker when the button is pressed
(1 to 2 s for the 301-slice test series) and both reference the source images, so a viewer, PACS or
planning system files them with the CT.

- **DICOM Segmentation** (`1.2.840.10008.5.1.4.1.1.66.4`, BINARY, Explicit VR Little Endian). One
  segment per structure found, numbered 1..N in label order, `SegmentLabel` = the TotalSegmentator
  name, with the SNOMED CT category / type / laterality codes of TotalSegmentator's own mapping
  (`js/codes.js`, generated from its `totalsegmentator_snomed_mapping.csv`) and the viewer's colour.
  One 1-bit frame per structure and slice on which it occurs, each referencing its source image
  (and frame number for multi-frame sources). Binary segmentations cannot be compressed, so the
  file is `frames x rows x columns / 8` bytes: 29 MB for the 231 x 175 x 301 test scan, a few
  hundred MB for a 512 x 512 scan with many slices. Above 1.6 GB the page refuses and points to
  the other formats.
- **RT Structure Set** (`1.2.840.10008.5.1.4.1.1.481.3`, Implicit VR Little Endian because contour
  data can exceed the 64 KB limit of explicit VR). One ROI per structure, `ROINumber` = the
  TotalSegmentator label, `ROIName` = its name, type ORGAN, UNAPPROVED. Contours are closed
  planar polygons on the source slices, traced by marching squares on each binary mask: vertices lie
  halfway between a structure's pixels and their neighbours outside it, so a pixel centre is
  inside the contours exactly when the pixel has that label, and adjacent structures share
  boundaries without gaps or overlap. Holes are separate contours (even-odd rule), not keyholes.
  Coordinates are written to 0.001 mm.

**Identifiers.** To belong to the same patient and study, both files contain, copied byte for
byte from the first slice: patient name, ID, issuer, birth date and sex; study date, time, ID,
description, accession number and referring physician; the character set; plus the study, series,
frame-of-reference and SOP instance UIDs. These are not decoded, displayed or sent anywhere; they
exist only in the two files the user downloads. The NIfTI and CSV downloads contain none of them.
New series and instance UIDs are random (`2.25.` + a 128-bit number).

### DICOM checks (2026-11-13)

Input, 40-slice excerpts of the s0013 test series re-encoded with GDCM 3.2, imagecodecs and
pydicom, read by the page's reader and compared voxel by voxel with pydicom's own decoders
(pylibjpeg-libjpeg, pylibjpeg-openjpeg, pyjpegls):

| Variant | Result |
|---|---|
| JPEG Lossless `.57` and `.70`, JPEG-LS `.80`, JPEG 2000 `.90`, HTJ2K `.201`, Encapsulated Uncompressed `.98` | identical |
| The same four codecs on data with negative stored values (signed, intercept 0) | identical |
| JPEG-LS near-lossless `.81`, JPEG 2000 lossy `.91` | identical to the reference decoder; flagged as lossy |
| JPEG Extended 12-bit `.51` | within 1 HU of libjpeg (5% of voxels; rounding in the inverse DCT); flagged as lossy |
| Legacy Converted Enhanced CT, 40 frames (highdicom): explicit, implicit, undefined-length sequences, RLE, JPEG-LS, JPEG 2000 | identical |

In headless Chromium under the page's Content-Security-Policy, the JPEG Lossless, JPEG-LS, JPEG 2000,
HTJ2K and multi-frame series gave label maps identical to the uncompressed series, with no console
errors and no request outside the page's origin.

Output, from the browser's downloads for the full s0013 DICOM series (301 slices, oblique
orientation) and for the multi-frame JPEG 2000 series:

- Segmentation: read by highdicom 0.29 (`segread`, `get_volume`) and pydicom 3.0; rebuilding the
  label volume from the frames, using each frame's source-image reference, gives **0 of 12,167,925
  voxels** different from the NIfTI label map, with no overlap between segments.
- RT Structure Set: read by pydicom and rt-utils; rasterising the contours with an even-odd
  point-in-polygon test at pixel centres gives **0 of 12,167,925 voxels** different; contour points
  lie within 0.0002 mm of their slice plane. `dicom-validator` (DICOM 2026d) reports no errors.
- For the Segmentation, `dicom-validator` lists the functional-group sequences as "unexpected"; it
  reports the same for a Segmentation written by highdicom, so this is the validator not knowing
  those macros, not a difference in the file.
- Size and time at clinical resolution (Node, same code, labels enlarged to 512 x 512 x 400):
  Segmentation 234 MB in 2.4 s, RT Structure Set 22 MB (1.06 million points) in 5.1 s.

Not checked: loading either file in 3D Slicer, OHIF, a PACS or a treatment planning system; real
scanner or PACS exports (all test files derive from one TotalSegmentator scan); Enhanced CT written
by a scanner rather than converted.

## WebGPU

onnxruntime-web 1.31 runs 3D convolution (including dilation), InstanceNormalization and trilinear
Resize on WebGPU; its operator table still says "conv3d is not supported", which is out of date.
The 3D convolution is a simple per-output-element shader, and a GPU job that runs for more than
roughly ten seconds is dropped by the browser without an error, returning zeros. The page therefore:

- in **Automatic** mode uses WebGPU only if a hardware adapter exists, a test convolution gives the
  same numbers as WebAssembly, and it is at least twice as fast there;
- checks the trunk outputs against the statistics their instance norms guarantee, and falls back to
  WebAssembly (Automatic) or reports an error (WebGPU forced) if they do not hold;
- keeps time while WebGPU is being tried (2026-11-17). A WebGPU call that never comes back raises
  no error and cannot be interrupted inside the processing thread, so the page watches the
  thread's progress messages (`js/gpuwatch.js`): 30 s for the self-test ("Checking whether the
  GPU can be used" on the page), and 90 s without any progress while the network runs on WebGPU
  (`?gpuwait=<seconds>` changes both). When the time is up the processing thread is replaced, and
  the new one is started with WebGPU ruled out, because a thread with a WebGPU call still pending
  cannot be relied on. In Automatic the scan then runs on WebAssembly with the note "WebGPU did
  not respond within N s in the self-test (or: while running the network); WebAssembly was used
  instead", and WebGPU is not tried again: for the rest of a benchmark run (also after a reload),
  in the app until the page is reloaded. With WebGPU chosen outright the app reports "WebGPU did
  not respond within N s ..." and is ready again; the benchmark records that error for the scan
  and ends the run there, since every further scan would wait as long. The benchmark file has
  `webgpu_timeouts` (scan, `phase`: `self-test` or `run`, seconds, backend asked for, time lost),
  `webgpu_ruled_out` (the note) and `summary.webgpu_timed_out`; a WebGPU error such as a shader
  that does not compile is not in these, it is in `backend_note` as before.

Checks of the time limits (headless Chromium 153, which has no WebGPU adapter: the processing
thread's script was altered on its way to the browser so that an adapter appeared to exist and
every WebGPU call never returned; the files here have no such switch):

- Self-test never returns, Automatic. Benchmark (first 3, default 30 s): after 31.4 s the worker
  was replaced, all three scans ran on WebAssembly with the note "WebGPU did not respond within
  30 s in the self-test; WebAssembly was used instead", WebGPU was not tried again for scans 2
  and 3, label maps as always; `webgpu_timeouts` has one entry (s0013, `self-test`, 30 s). App
  (`?gpuwait=8`): the scan ran on WebAssembly by itself and the result line carries the note.
- Self-test passes, the network on WebGPU never returns, Automatic (`?gpuwait=8`). Benchmark:
  one entry (s0013, `run`), then 3 of 3 on WebAssembly with the note, label maps as always. App:
  the same, by itself.
- WebGPU chosen outright, the network never returns (`?gpuwait=8`). Benchmark: s0013 recorded
  with "WebGPU did not respond within 8 s while running the network on this device. Choose
  "Automatic" or "CPU (WebAssembly)" instead.", the run ended there with "The remaining
  examinations were not run", `ended_early` set. App: the same error, and four seconds later the
  page was at "Ready to segment" with the Run button enabled.

After these changes the default run of all 10 scans (http://127.0.0.1, nothing chosen) gave 10 of
10 label-map SHA-256 as before and 14,604 of 206,502,122 voxels differing from the Python label
maps; median of scans 2 to 10 18.4 s.

Not checked: any real WebGPU that stalls (Chrome on macOS in particular, where this was asked
for), whether 30 s and 90 s are the right limits on real hardware (a slow first shader
compilation that takes longer is given up on, and the run is then on WebAssembly), and a WebGPU
call that blocks the page's own thread rather than the processing thread.

### A model that never finishes loading (2026-11-17)

Reported from Chrome 155 on a MacBook Air M4 (macOS 27, 10 logical cores) with `serve.py --lan`:
the benchmark stayed at "loading the model", nothing in the console, while Safari and Firefox on
the same laptop ran all 10 scans in Fast. The results file from that Chrome run
(`results/devices/...MacBook_Air_M4_2025_Chrome_wasm_2026-11-17-15-23-01.json`) settles what it
was. The Fast attempt began at 15:23:01 UTC and was given up after 180 s with no worker start
recorded; the restart in low memory was ready in 4.0 s and completed 10 of 10. The fix described
next was saved here at 15:25:46 UTC, between the two: the first worker was the old script, the
second, fetched afresh at 15:26, was the new one. And the second worker's list of fetched files
has the runtime's `.mjs` twice, once straight after `meta.json`: that first fetch is made only by
the fix, and only when the browser has refused to start a worker from a worker. So Chrome on the
Mac did refuse it, which is what Chromium does when the certificate's warning was clicked
through, and low memory "worked" because it happened to be the first worker with the fix, not
because of anything in the fast path. Fast should now start in that Chrome; this has not been
confirmed on the machine. What was found here, in headless Chromium 153 on Linux:

- **The cause that reproduces the report exactly.** The runtime's threads are workers that the
  processing thread starts from the runtime's own script. When the site's certificate is not
  trusted and the warning was clicked through, Chromium loads the page, the processing thread and
  the model files, but refuses the script of a worker started by a worker: an error event on that
  worker and nothing in the console. The runtime then waits for its threads for ever. The
  benchmark's default backend is "CPU (WebAssembly)", so the WebGPU self-test is not on this path
  at all. Now the processing thread first starts a two-line worker (`js/ping.js`); if that is
  refused, it starts the runtime's threads from a copy of the runtime's script held in memory (a
  `blob:` URL, which the Content-Security-Policy already allowed for workers). Checked: with the
  certificate untrusted and the warning bypassed, the model was ready and the first scan was
  resampling 2 s after the start, where before it never got there, and the first-3 set ran
  through that way with the same label maps as always (5,732 of 69,328,725 voxels differ from
  Python). The benchmark file says which way the threads were started (`runtime.thread_workers`
  and `worker_starts[].thread_workers`). Whether this is what happened
  in Chrome on the Mac is not known; installing the authority (below) avoids the question.
- **Otherwise between "loading the model" and the first progress:** the fetches of `meta.json`
  and the model files have no time limit of their own, but a stalled fetch shows as pending in
  the Network panel; the SHA-256 step and session creation did not stall in any run here.
- **What the page now shows and records while the model loads** (`js/startwatch.js`). The
  processing thread announces each step before it starts: fetching the description, checking
  that worker threads can start, then for each graph fetching it and preparing it (the first
  "preparing" also starts the runtime and its threads). The status line shows the step and, from
  2 s on, how long it has taken ("loading the model: preparing trunk.onnx, 12 s so far"). A step
  that takes more than 45 s is given up on (`?startwait=<seconds>` changes it; the limit is per
  step, not for the whole start-up, because the steps include a 29 MB and a 17 MB download that
  are slow on a slow connection but do finish; before, the benchmark waited 180 s in all and the
  app only put up a hint after 60 s). The error names the step. In the benchmark the record of
  the scan has `startup_stalled` (the step, its seconds, and every step before it with its
  time), which is also copied into `abandoned_attempt` when Automatic memory use then restarts in
  low memory; a start that succeeds has its steps and their times in `worker_starts[].steps`.
  In the app, with Automatic memory use and no scan under way, a stalled start is tried once
  more with the low-memory graphs, and the page says so. Checked with a `trunk.onnx` session
  that never finishes preparing (injected): benchmark (`?startwait=10`) gave up after 11 s with
  "the step "preparing trunk.onnx" did not finish within 10 s", restarted in low memory and
  completed 3 of 3 with the usual label maps; app with Fast only showed the same error.
- **Speed in that Chrome run.** The low-memory run took 6.9 s for the network on s0013 against
  2.5 s in Firefox and Safari in Fast on the same laptop. Low memory accounts for about a factor
  of 1.5 here (9.3 s against 13.9 s on the Linux test machine); the rest, close to 2, is
  unexplained. s0038 (53 s) ran while the page was hidden and does not count. The laptop was on
  battery. Chrome uses 8 threads of 10 logical cores, 4 of which are performance cores; whether
  that is the reason can be tested with the "CPU threads" setting (`?threads=4`), and has not
  been. The benchmark's own questions to the browser about the device (WebGPU
  adapter, battery, client hints) are limited to 5 s each; they were not before, and a WebGPU
  adapter request that never answered would have left "This device" empty and the Run button
  disabled.
- In Automatic (the app's default backend, not the benchmark's) the WebGPU self-test had no time
  limit; that is the first item of the list above.

## Measurements (2026-11-12)

Model: the final weights `totalseg_small_3mm_v2.pt` (iteration 90,000, widths 16/32/96), exported
and re-measured on the afternoon of 2026-11-12.
Test machine: 4-core Intel Alder Lake-N laptop-class CPU with integrated UHD graphics, 14 GB RAM,
headless Chromium (Playwright build 1243) with 4 WebAssembly threads. Reference: the Python
pipeline (`segment_nifti`) on CPU in float32. Scans: `s0013` and `s0029` of the public
TotalSegmentator dataset (1.5 mm).

Agreement with Python, on the scan's own grid:

| Scan, input, mode | Voxels differing | Min / mean Dice over structures present |
|---|---|---|
| s0013 (231x175x301), NIfTI, refined | 684 of 12.2 M (0.006%) | 0.9988 / 0.99982 (68 structures) |
| s0013, DICOM series (301 files, LPS, shuffled names), refined | 684 of 12.2 M (0.006%) | 0.9988 / 0.99982 |
| s0013, NIfTI, nearest | 652 of 12.2 M (0.005%) | 0.9985 / 0.99988 |
| s0029 (300x300x422), NIfTI, refined | 3,379 of 38.0 M (0.009%) | 0.9944 / 0.99928 (107 structures) |
| s0029, NIfTI, nearest | 3,536 of 38.0 M (0.009%) | 0.9876 / 0.99925 |

The ONNX graphs alone differ from PyTorch in 9 of 1.5 M and 57 of 4.7 M voxels at 3 mm; the rest
comes from floating-point differences in the JavaScript resampling and upsampling, at voxels where
two classes are nearly tied. The output affine equals the input's (NIfTI) or the DICOM geometry
(to 4e-6 mm). The lowest Dice (0.9876, s0029 nearest) is a small structure (label 22, 1,288
voxels) where a few 3 mm voxels flip, each covering eight output voxels.

With the clean-up option on, against Python run with `postprocess=True` and the same 7 classes:
s0013 refined 678 of 12.2 M voxels differ (the clean-up itself changes 1,773), s0013 DICOM nearest
652, s0029 refined 3,398 of 38.0 M (clean-up changes 4,013, all from the neighbour restriction; no
island was found). On the validation split the clean-up moved mean Dice from 0.8486 to 0.8488
(`results/postprocess_val_v2.json`), which is why it is off by default.

Time and memory on WebAssembly (peak memory is the proportional set size of all browser processes;
the idle page with the model loaded is about 0.6 GB):

| Scan (3 mm grid after padding) | Mode | Total | Network | Upsampling | Peak memory |
|---|---|---|---|---|---|
| s0013 (116x112x152, 2.0 M voxels) | refined | 19 s | 12 s | 5 s | 1.5 GB |
| s0013 | nearest | 14 s | 13 s | 0.1 s | 1.4 GB |
| s0029 (152x152x212, 4.9 M voxels) | refined | 42 s | 30 s | 9 s | 2.6 GB |
| s0029 | nearest | 33 s | 29 s | 0.2 s | 2.6 GB |
| synthetic 200x200x220 (8.8 M voxels), earlier snapshot and code | refined | 97 s | 84 s | 3 s | 3.7 GB |

These times are lower than the morning's figures for the 30,000-iteration snapshot (32 s and 66 s
refined). The network has the same architecture, so the difference is the refinement change
described below plus a quieter machine; the two were not separated. No tiling was needed up to
the 9 M-voxel limit.

WebGPU on this machine (Intel UHD, Vulkan): small problems match WebAssembly (trunk at 64^3, head
slabs up to 48x112x128), but it is about 8 times slower than WebAssembly here, and the full-size
trunk (from 80^3 up) exceeds the browser's GPU time limit and returns zeros. Forced WebGPU is
caught by the self-check and reported; Automatic picks WebAssembly. **WebGPU has not been measured
on a discrete GPU**, so its speed and correctness at full size there are unknown.

Reported by a user on a Mac (chip, macOS and browser versions not recorded; 8 WebAssembly threads),
with the earlier 30,000-iteration snapshot, s0013 refined, Automatic mode. All three browsers ran on WebAssembly:

| Browser | Total |
|---|---|
| Firefox | 5.8 s |
| Safari | 8.1 - 8.7 s (network 3.5 s, boundary refinement 2.6 s) |
| Chrome | 9.0 s |

In Safari, WebGPU fails in the self-test: WebKit cannot compile onnxruntime-web's 3D convolution
shader to Metal ("Failed to create a WebGPU compute pipeline: Failed to compile the shader
source"). In Firefox, WebGPU gave the same
numbers as WebAssembly on the test convolution but took 100 ms against 12 ms, so Automatic used
WebAssembly (6.1 s total: network 3.2 s, boundary refinement 2.2 s). The larger s0029 took 11.2 s
in Firefox (network 7.0 s, boundary refinement 3.1 s; 107 structures). The same scan took 34.7 s
(network 24.4 s, boundary refinement 6.8 s) with the MacBook on battery in Low Power Mode, about
three times slower. Why Automatic did not pick
WebGPU in Chrome was not recorded. The Mac
outputs have not been compared with the Python reference.

## Memory: the two modes (2026-11-17)

The page has two ways of running the same network. They give the same label map, byte for byte.
"Memory use" has three settings, in the app and on the benchmark page:

- **Automatic** (the default on every device, phones included): Fast, and if that fails, low
  memory, by itself; see "Automatic and the fallback" below.
- **Fast only** (`?memory=fast`) and **Low memory only** (`?memory=low`): that mode and nothing
  else. A failure is reported as a failure.

The two modes:

- **Fast** runs `trunk.onnx` once on the whole 3 mm volume and keeps all head features, so every
  layer is computed once. This is what the page did originally, minus some copies.
- **Low memory** never holds anything the size of "channels x the padded grid" at full
  resolution. It took 25 to 35% longer on the test machine.
  With "Remove stray islands" on, the fast path is used whatever the mode, because clean-up needs
  the features of arbitrary voxels afterwards; the result says so. On WebGPU, low memory keeps
  `trunk.onnx` whole and only streams the head features.

Measured on the Linux test machine in headless Chromium 153, WebAssembly, 4 threads, standard
benchmark: proportional set size of the renderer process (page and worker), sampled every 60 ms
from `/proc` and matched to the stage times the benchmark records. s0029 (300 x 300 x 422 voxels;
152 x 152 x 212 = 4.9 M at 3 mm after padding) as the second scan of the set, highest value per
stage in MiB. "Original" is the code of 2026-11-14, on which an iPhone 16 Pro ended the page
during this scan.

| Stage | Original | Fast | Low memory |
|---|---|---|---|
| read and decompress | 902 | 811 | 616 |
| reorient, picture for the viewer | 1020 | (not in the benchmark) | (not in the benchmark) |
| resample to 3 mm | 971 | 949 | 682 |
| trunk | 1491 | 1505 | 714 (stem, normalisation, downsampling, rest) |
| head features | 2230 | | 745 (first pass: statistics only) |
| labelling and refinement | 2320 | 1876 | 880 (second pass) |
| copy to the scan grid, result | 1766 | 1153 | 718 |
| comparison with the Python label map | 1508 | 1150 | 827 |
| **peak** | **2320** | **1876** | **880** |
| runtime's WebAssembly memory afterwards | 662 | 662 | 345 |
| total time for the scan | 35 s | 34 s | 45 to 47 s |

Over all 10 scans: peak 2001 MiB in Fast (s0040) and 907 MiB in low memory; median of scans
2 to 10 18.5 s in Fast and 22.7 and 24.6 s (two runs) in low memory. The times were taken minutes apart on a
shared machine and are a comparison of the two modes, not benchmark results.

What low memory does differently, none of it in the arithmetic:

- **The trunk is run in pieces** (`splitTrunk` in `pipeline.js`; `stem.onnx`, `norm1.onnx`,
  `down.onnx`, `rest.onnx`, cut from `trunk.onnx` by `web/split_trunk.py` with the same nodes and
  weights). `trunk.onnx` needs about 135 bytes of WebAssembly memory per voxel of the padded grid,
  nearly all of it for the stem: 16 channels at full resolution before and after normalisation,
  and the page then holds a copy of its outputs. In pieces, the two full-resolution convolutions
  run slab by slab, and only the layers at half resolution and below see the whole volume.
- **The stem features are not stored.** The runtime's instance normalisation is
  `y = x * scale + shift` in float32 with one scale and one shift per channel. The page lets the
  runtime normalise each stem channel whole (four channels held at a time), recovers a scale and
  a shift that reproduce its output at every voxel (`fitAffine`), and from then on recomputes
  stem features from the input slab wherever they are needed. If no such pair is found the page
  runs `trunk.onnx` whole instead and says so in the result (`trunk: "whole"`).
- **The head features are not stored.** They are head_width (24) x the padded grid in float32,
  470 MB for s0029. The head convolution runs twice (`segmentStreaming`): once for the
  per-channel mean and variance that the normalisation needs, once more with labelling and
  boundary refinement following a few rows behind it, reading from a ring of the last
  `slab + 20` x-rows (about 105 MB for s0029). Slabs, 16-row labelling batches, refinement
  batches and the order of every sum are those of the fast path.

Both modes:

- **The scan is kept as 16-bit integers** when its values are whole numbers that fit (CT nearly
  always), instead of float32: 76 MB instead of 152 MB for s0029. A 16-bit NIfTI without scaling
  is not copied at all after decompression. In the benchmark the scan is dropped once it has been
  resampled (the benchmark reports no intensities), and no picture for the viewer is made (76 MB).
- **Decompression writes into one buffer** of the size the gzip trailer gives; the compressed
  bytes and a second decompressed copy are no longer held.
- **Large arrays are given back as soon as they are done with** (`release` in `pipeline.js`,
  through `ArrayBuffer.prototype.transfer`; Chromium returned 400 MB at once in a test, where a
  dropped reference stayed until the next large allocation). Browsers without that function fall
  back to the garbage collector.
- Each mode fetches only its own graphs at start-up (`rest.onnx` repeats most of the weights of
  `trunk.onnx`, 16 MB each). Switching mode in the app fetches the other set then, so that needs
  the network once.

Low memory is not the least that is possible. What is left for s0029 is roughly: the runtime's
WebAssembly memory (345 MiB, for the half-resolution layers of `rest.onnx` and for the head
convolution on a slab), the ring of features (105 MB), the slabs in flight (about 115 MB), the
label map on the scan grid (38 MB), the downloaded file (40 MB) and the page itself. The next
steps would be head slabs smaller than the labelling batches (perhaps 10% less) and cutting
`rest.onnx` further; neither was done.

Tried and dropped: running the trunk in a thread of its own that is ended after each scan. In
Chromium the memory of an ended worker came back only after 2.5 to 12 s, and the peak rose.
Turning off the runtime's memory arena changed nothing.

### Automatic and the fallback (2026-11-17)

"Fails" means either of two things: an error the page can catch (the runtime or the browser
refusing an allocation, the processing thread stopping), or the browser ending the page, which is
what a phone does when memory runs out and which leaves no error at all.

- **A benchmark is in one mode from the first scan to the last**, so that its figures are from a
  single mode. When a scan fails in Fast under Automatic, everything done so far is set aside and
  the run starts again from the first scan in low memory. The file's `examinations`, the table and
  the summary then hold the low-memory run only. What was done in Fast is kept in the file as
  `abandoned_attempt` and counts for nothing.
- **Benchmark page, caught error.** The worker is replaced and the run starts again in low
  memory at once. Errors that have nothing to do with the mode (a download that fails its
  checksum, a scan over the size limit) do not cause this: the scan is recorded as failed and the
  run goes on in Fast.
- **Benchmark page, page ended by the browser.** Progress is in local storage, including a time
  stamp refreshed about twice a second. When the page comes back (Safari reloads it; otherwise
  reopen it) and the run was in Fast, it says so and starts again from the first scan in low
  memory after the 5-second notice. A reload by hand in the middle of a scan looks the same from
  inside the page and is treated the same.
- A scan that fails in low memory, or in a mode chosen outright, is recorded as failed (or as
  ended by the browser) and the run goes on with the next scan in the same mode, as before.
- **App, caught error.** The processing thread is replaced, the scan is read again and the run
  starts again in low memory. The result line always names the mode that produced the result,
  and after a fallback also says that Fast failed, after how long and with what error. "Automatic" then stays in low memory until the page is reloaded. With "Remove stray
  islands" on there is no fallback, because both modes take the same path then.
- **App, page ended by the browser.** The page cannot keep a scan across a reload (the browser
  does not let it, and it would mean writing the scan to storage), so it cannot run it again by
  itself. What it keeps while a run is in progress is a note with the mode and the time and
  nothing else; if the note is still there when the page starts, the page says that it was
  closed during a run, "Automatic" uses low memory, and the scan has to be chosen again. Leaving
  the page in the ordinary way removes the note; a note older than 30 minutes is ignored.

The options, their names, the default, the explanation under them and the address parameter
(`?memory=auto|fast|low`) are the same on both pages.

In the benchmark results the mode is stated once, for the run: `memory_requested` (`auto`, `fast`
or `low`), `memory_mode` (`fast` or `low`: the mode every scan in `examinations` was run in) and
`fallback`, which is `null` unless Automatic got to low memory by a failure in Fast:

```
"fallback": { "from": "fast", "to": "low", "reason": "error" | "page_ended", "scan": "s0029",
              "during": "<stage reached>", "error": "...", "time_spent_ms": 43210, "time_spent_ms_is_lower_bound": false }
"abandoned_attempt": { "memory_mode": "fast", "started": "...", "failed_scan": "s0029", "failed_during": "...",
              "reason": "...", "error": "...", "time_spent_ms": 43210, "time_spent_ms_is_lower_bound": false,
              "completed_before_failure": 1, "worker_starts": [...], "examinations": [...] }
```

`abandoned_attempt.examinations` holds the Fast records in full, the failed scan last with its
error. `time_spent_ms` is the wall time of the Fast attempt from its first scan to the failure;
for a page that was ended it runs to the last time stamp written before the end, so it is a lower
bound (up to half a second short) and is marked as one. The summary repeats `memory_requested`,
`memory_mode`, `fell_back` (true or false) and `fallback`; its medians and counts are over
`examinations` only, hence over one mode. Each examination still has a `memory_mode` field (also
in the CSV); it is the same for all of them.

Checks of the fallback (headless Chromium 153, WebAssembly, 4 threads, first-3 set unless said;
"same label maps" means the SHA-256 of every completed scan equals the one from before the memory
work, and the same voxels differ from the Python label maps; the machine was shared, so the times
are rough):

- Default run, nothing chosen, all 10 scans: the whole run in Fast (`memory_requested: "auto"`,
  `memory_mode: "fast"`, `fallback: null`, no `abandoned_attempt`), 10 of 10 same label maps,
  14,604 of 206,502,122 voxels differ from the Python label maps; median of scans 2 to 10 18.9 s,
  peak of the page's process 1982 MiB (s0040; s0029 1878 MiB).
- Benchmark, caught error: the fast path was made to throw "Array buffer allocation failed" on
  its second scan (the script was altered on its way to the browser; the files here have no such
  switch). Automatic: s0029 failed in Fast; the run started again and did all three scans in low
  memory (3 of 3, same label maps, 5,732 of 69,328,725 voxels differ, as always for these three);
  `memory_mode: "low"`, `fallback.reason: "error"`, `fallback.scan: "s0029"`, 16.5 s spent on the
  Fast attempt, whose two records (s0013 completed, s0029 with the error) are in
  `abandoned_attempt` and in no figure. Fast only: s0029 recorded as failed with the error, no
  second attempt, s0038 in Fast, "2 of 3", `fallback: null`.
- Benchmark, page ended: the page's process was crashed while s0029 was in the network in Fast.
  Automatic: the reopened page said that the benchmark would start again from the first scan in
  low memory, did so after the 5-second notice, and completed 3 of 3 in low memory with the same
  label maps; `fallback.reason: "page_ended"`, at least 34.3 s spent on the Fast attempt. Fast
  only: s0029 recorded as ended by the browser, s0038 in Fast, "2 of 3", `fallback: null`.
- App, caught error (same injected error, s0029): Automatic ran it again in low memory by itself
  and said so in the result line ("low-memory mode ... Fast mode failed after 0.6 s"); label map
  and statistics CSV byte-identical to the reference output of 2026-11-12. Fast only: "The
  browser ran out of memory", no second attempt.
- App, page ended (process crashed during the network, s0013): the reopened page showed the
  notice, and the next run under Automatic was in low memory (`trunk: "split"`); with
  `?memory=fast` it showed the notice, said that Fast only was still chosen, and ran in Fast
  again. A plain reload left no notice.
- App default (s0013, nothing chosen): "fast mode" in the result line, label map and CSV
  byte-identical to the reference.

Checks of the two modes themselves:

- Standard benchmark, all 10 scans, in each mode: every label-map SHA-256 equals the one from
  before any of this, and the comparison with the Python label maps is unchanged scan for scan
  (14,604 of 206,502,122 voxels differ). In low memory all 10 used the pieces (`trunk: "split"`).
- The app in each mode (NIfTI refined and nearest for s0013 and s0029, DICOM refined for s0013):
  label maps and the statistics CSV byte-identical to the outputs of 2026-11-12. Clean-up on
  s0013 in each mode: identical to the previous code run side by side, and reported as the fast
  path when low memory was asked for.
- A page ended in the middle of s0029 (the renderer process was crashed, first-3 set, before the
  trunk was split): the reopened page continued by itself, recorded s0029 as ended by the browser
  with 38.0 M voxels and the stage, completed s0038, and reported "2 of 3". (That was before
  "Automatic" existed; it is what now happens with a mode chosen outright.)
- An iPhone 16 Pro was reported to run the standard benchmark all the way through with the
  streamed head features alone (before the trunk was split). No results file from it was checked
  here, and the split trunk has not been run on any phone.

Not checked: Safari and Firefox (including whether Safari returns memory on `transfer`, and
whether its WebAssembly arithmetic lets the scale and shift be recovered; if not, the result
says `trunk: "whole"`), WebGPU with either streamed path (the self-checks are kept, but this
machine's adapter cannot run the network), big-endian or 8-bit NIfTI input through the new reader
branches, a scan stored as float with non-integer values, switching mode in the app between two
runs, and the changed-set and "Do not continue" branches of the automatic continuation. For the
fallback: a real out-of-memory condition (the errors in the checks above were injected, and the
page was ended by crashing its process, not by an operating system short of memory), whether iOS
Safari keeps local storage across the reload it does after ending a page and reloads at all, and
any phone or tablet.

## Where the time goes, and running in the background

Profiled on the Linux test machine (s0013, refined, WebAssembly): about 85% of a run is inside
onnxruntime (the trunk about half of the total, the full-resolution head convolution and the
boundary classification most of the rest). A per-operator profile of the trunk with native
onnxruntime on CPU shows 87% convolution spread evenly over the layers and 9% instance norm, so
there is no single slow operator to remove. The JavaScript part of boundary refinement was
reorganised on 2026-11-12 (boundary voxels visited in the order the features are stored, one
channel at a time): roughly half the time for that part, about 3 s of a 37 s run measured back to
back while other jobs were using the machine. The output is bit-identical to the previous version,
and the agreement figures above were re-checked.

A run continues when the tab is in the background: all work is in a Web Worker, which browsers do
not throttle the way they throttle timers and rendering. While a run is in progress the page

- shows the progress in the tab title, and "Done" or "Failed" there if it finishes while hidden;
- holds a Web Lock, which asks the browser not to freeze or discard the tab;
- asks for confirmation before the tab is closed;
- offers **Cancel**, which stops the worker, starts a new one and reloads the same scan (about 2 s).

Checked in headless Chromium: cancel and re-run, lock held during a run and released after, a run
completing while another tab is in front, no console errors. Headless Chromium never reports a tab
as hidden, so the hidden-tab title and real background throttling have not been exercised.

## Benchmark mode

[`bench.html`](bench.html) (linked from the footer of the app) runs several examinations one after
another through the same worker and pipeline as the app and writes one results file. It is meant
for timing the page on a given device and for checking its output against the Python pipeline.

### Standard benchmark

Opening `bench.html` and pressing **Run standard benchmark** runs a fixed set, so that results from
different devices can be compared scan for scan. Nothing has to be chosen or copied to the device.

- **The set** (`totalseg-test-first10`, version 2; version 1 had the same scans with Python label
  maps made before the body box, see "Body box") is the first 10 examinations of the official
  TotalSegmentator test split in ID order: s0013 s0029 s0038 s0040 s0119 s0230 s0235 s0236 s0244
  s0291. They are 1.5 mm volumes of 8 to 38 million voxels (1.0 to 4.75 million at 3 mm, all
  under the page's 9-million limit), 243 MB as `.nii.gz` including 7 MB of Python label maps.
  **First 3** (s0013 s0029 s0038, 79 MB) is the option for slow or memory-limited devices; it is a
  prefix of the full set, and which one was run is recorded.
- **Where it lives.** `testdata/bench10/` holds `images/`, `python_labels/` (the Python pipeline's
  label map for each scan: 3 mm network, source grid, same weights as `model/`) and
  `manifest.json`. It is not part of the app: `index.html` never requests it, and a deployment
  that leaves `testdata/` out still works, with the benchmark page falling back to manual mode.
  `serve.py` serves it like any other file under `web/`.
- **Manifest.** `python3 web/make_bench_manifest.py` (standard library only) writes
  `manifest.json`: for every scan the file size and SHA-256, and for its Python label map the
  file size and SHA-256, the SHA-256 of the label array and the voxel count of each structure.
  `id`, `version` and `digest` (a SHA-256 over all names and checksums) identify the set and are
  copied into every results file as `benchmark_set`. Re-run the script, with a new `--version`,
  whenever the files change.
- **On the device.** Scans are fetched one at a time from the page's own origin, without the
  HTTP cache, checked against size and SHA-256 (a truncated download is recorded as that scan's
  error), handed to the worker and then released; at most one scan is held at a time.
  `fetch_ms` is download plus checksum and is not part of `total_ms`. The order is fixed, the
  output detail is "refined", clean-up is off. Memory use is "Automatic" unless chosen: Fast,
  and if a scan fails in Fast the whole run again in low memory (see "Automatic and the
  fallback"). A scan that fails otherwise is recorded, the worker is replaced and the run continues. The screen is kept awake where the
  Wake Lock API exists.
- **If the browser ends the page** in the middle of a scan (a phone does this when memory runs
  out, without any error the page could catch), reopening or reloading `bench.html` continues the
  run by itself after a 5-second notice that can be called off (at once with
  `?resume=1`). Under "Automatic", if the run was in Fast, it starts again from the first scan in low
  memory. Otherwise the run goes on with the next scan and the scan that was lost is recorded with `ended_by_browser: true`, its voxel count,
  the stage it had reached (`ended_during`) and the error "Page ended by the browser (probably
  memory)"; the summary and `summary.ended_by_browser` list it, and "Completed" reads for example
  "7 of 10". A reload by hand during a scan looks the same from inside the page and is recorded
  the same way. Safari may stop reloading a page by itself after it has ended it twice in a row;
  reload it by hand and the run goes on.
- **Restart the engine before every examination** (off by default, `?fresh=1`) starts a new worker
  for each scan. It is there as an experiment for devices that run out of memory. In desktop
  Chromium it raised the peak (2.5 GB instead of 1.5 GB over the 10 scans), because the browser
  takes seconds to give back the memory of a worker that was ended.
- **Agreement with Python** is computed two ways. The page fetches the Python label map of each
  scan (0.5 to 1.1 MB) and computes voxels that differ and Dice per structure, as in manual mode
  (`agreement`). Independently of that file, `reference_check` compares the result with the
  manifest alone: whether the label-array SHA-256 matches, and the voxel-count difference of
  every structure whose count differs. If `python_labels/` is not deployed, only the second is
  reported.
- **Results.** A summary box (device, set and digest, backend, completed and failed, first-scan
  time with and without model loading, median and range of the later scans, agreement) is laid
  out to be screenshotted and is also in the JSON as `summary`. "Download results" writes the
  JSON, "Copy results" puts it on the clipboard. The median leaves out the first scan and any
  scan that ran straight after a worker restart, since those also pay for loading the model.
- Address parameters: `bench.html?set=first3&backend=wasm&threads=6&memory=low&label=iPhone+16+Pro`
  (`memory` is `auto`, `fast` or `low`).

**Licence of the set.** The scans are from the TotalSegmentator CT dataset v2.0.1 (Wasserthal,
University Hospital Basel; <https://doi.org/10.5281/zenodo.10047292>), which its Zenodo record
states is under Creative Commons Attribution 4.0 International (checked 2026-11-14). That licence
permits redistribution with attribution, so the set may be placed on a public host provided the
attribution stays with it: the manifest's `source` field and the footer of `bench.html` carry
it, and the record asks that the paper be cited (Wasserthal et al., Radiology: Artificial
Intelligence 2023, <https://doi.org/10.1148/ryai.230024>). The record says nothing about how the
scans were de-identified; that rests on the dataset's publishers. The label maps in
`python_labels/` are this project's own output. Whether to publish 243 MB of CT on a public
host is still a choice: the validation zips in `testdata/` hold the same kind of data and are
not needed there.

**Standard benchmark checks (2026-11-14).** Headless Chromium 153 on the 4-core Linux test
machine, WebAssembly with 4 threads, over `serve.py --lan` (HTTPS at the network address, with
certificate errors ignored browser-wide):

- All 10 from one click: 10 of 10 completed; JSON and CSV written; "Copy results" reported
  "Copied"; no console errors, no request to another origin. First 3: 3 of 3 completed, with
  `benchmark_set.subset` "first3" and the same set digest. Per-scan agreement was the same in
  both runs.
- Agreement with the staged Python label maps over the 10 scans: 14,604 of 206,502,122 voxels
  differ (0.0071%); mean Dice per scan 0.9984 to 0.9998. Per scan the count of differing voxels
  runs from 638 (s0291) to 3,501 (s0029). The lowest single-structure Dice is 0.923, for a
  7-voxel `rib_left_6` in s0235 where one voxel differs.
- The label checksum matched for none of the 10, as expected: the browser and the Python
  pipeline are not bit-identical. `reference_check` reported 53 to 100 structures per scan with
  a different voxel count, 278 to 1,616 voxels in total per scan.
- For s0119 and s0235 the figures were recomputed in Python (nibabel/numpy) from the browser's
  label maps (re-run in manual mode with "Keep the label maps") and the files in
  `python_labels/`: voxels that differ (2,051 and 884), Dice of every structure, mean and minimum
  Dice, the browser checksum, the manifest's reference checksum and every per-structure count
  difference all equal what the page recorded.
- s0013 differs from these Python label maps in 886 voxels, against 684 for the label map used
  in the earlier checks. The staged ones were produced on a GPU and the earlier one on a CPU; that
  the two Python results differ from each other was not examined here.
- Times in these runs (first scan 38 s plus 2.8 s to load the model; later scans 37 to 101 s,
  median 72 s) were taken while other jobs used the machine and are not benchmark results.

Not checked: any phone or tablet, Safari, Firefox, WebGPU with the standard set, a failed or
truncated download, a scan that fails mid-set, continuing an interrupted standard run (the
reload test was done in manual mode before this change), and the page without `testdata/`.

### Manual mode

Under "Other examinations" on the same page. **Examinations** come from one of two places:

- *Choose NIfTI files*: every `.nii` / `.nii.gz` is one examination. A file named like an
  examination plus `_ref`, `_python`, `_seg`, `_refined` or `_nearest` (`s0013.nii.gz` and
  `s0013_ref.nii.gz`) is taken as the Python label map for it.
- *A list on this site*, for devices that do not have the files (a phone): a JSON file under the
  page's own origin, loaded with the field on the page or `bench.html?list=benchdata/list.json`.
  `make_bench_list.py` writes it, with links to the files next to it:

  ```bash
  python3 web/make_bench_list.py --ct '/data/Totalsegmentator/s*/ct.nii.gz' --ref '/out/python/{name}.nii.gz' --names test_ids.txt --limit 10
  ```

  The format is `{"cases": [{"name": "s0013", "ct": "s0013.nii.gz", "ref": "s0013_ref.nii.gz"}]}`,
  with paths relative to the list; `ref` is optional and may be `{"refined": ..., "nearest": ...}`.
  `web/benchdata/` is test data: do not deploy it.

**Settings** (backend, threads and device label are shared with the standard benchmark): backend
(WebAssembly, WebGPU, or Automatic as in the app), output detail, the number of WebAssembly threads
(default: as the app, the reported core count up to 8), "only the first N", a free-text device
label, and whether to keep the label maps for download as one `.tar`. The same settings can be
given in the address: `?backend=wasm&mode=refined&threads=4&limit=10&label=...&keep=1`.

**What is recorded** (JSON, plus a CSV with one row per examination):

- device: user agent (and the browser's high-entropy client hints where offered), reported core
  count and memory, screen, secure-context and cross-origin-isolation state, WebGPU adapter
  description and limits, battery state where offered; model file checksums and runtime version;
  `body_crop: true` when the network was run on the body box (absent in files from before it);
- per examination: file, size, voxels, 3 mm grid, backend asked for and used (with the reason when
  Automatic or a fallback decided), threads, and times in milliseconds:
  - `load_ms`: file handed to the page until the scan is parsed and ready,
  - `run_ms`: until the label map is back in the page; `timings_ms` splits it into model
    (backend choice and, on the first WebGPU run, compilation), resample, network, classify,
    upsample and finish,
  - `total_ms` = load + run, the "file selected to label map available" time. Drawing the three
    slices, which the app does next, is not included (a few milliseconds),
  - `startup_ms`, on the first examination after the worker starts (`first_after_start`): creating
    the worker, fetching the model and runtime and compiling the WebAssembly sessions.
    `total_with_startup_ms` adds it. `worker_starts[].fetched` lists what was fetched and whether
    it came from the HTTP cache (`transferred` 0), so a cold first load can be told from a warm one,
  - `fetch_ms`: download of the examination itself in list mode; not part of any total;
- memory: `wasm_heap_bytes`, the size of the runtime's WebAssembly memory after the run. That
  memory never shrinks, so this is the most the runtime has needed since the worker started; it
  does not include the page's own arrays (the scan, the feature slabs, the label map) or GPU
  memory. `memory_sampled_bytes` is the largest value of `performance.measureUserAgentSpecificMemory()`
  seen during the run, in browsers that offer it (Chromium when cross-origin isolated; not Safari
  or Firefox). The browser answers that call when it chooses, often only a few times per run, so
  it is a lower bound on the peak, not the peak. For a true peak use the operating system
  (Activity Monitor, `/proc`, Xcode Instruments for a phone);
- `stages`: when each stage of the examination ended and the size of the runtime's WebAssembly
  memory at that moment (`start`, `read`, `gunzip`, `reorient`, `preview`, `loaded`, `model`,
  `resample`, in low-memory mode `norm`, `down`, `trunk`, `stats`, `stream`, in Fast `trunk`,
  then `upsample`, `finish`, `check-start`, `compare`), for matching against a memory trace taken
  from outside;
- `memory_mode` (`fast` or `low`; the same for every examination of a run, see "Automatic and the
  fallback" for the run-level `memory_requested`, `memory_mode`, `fallback` and
  `abandoned_attempt`), and `trunk` (`split`
  when the trunk ran in pieces, `whole` otherwise); `settings.memory` holds what the run asked for;
- result: number of structures, voxel count per label, SHA-256 of the label map (source grid, x
  fastest), and, when a Python label map was given, `agreement`: voxels, voxels that differ and
  their fraction, and Dice per structure present in either map, with mean and minimum.

The checksum and the comparison run after the timed part. A failed examination is recorded with
its error, the worker is replaced, and the run goes on. Progress is saved in the browser's local
storage after every examination and at every stage: if the tab is closed or the browser ends it
(out of memory), the next visit shows what was recorded, marks the examination that was running as
ended by the browser (under "Automatic" in Fast, the run then starts again in low memory), and offers to continue (a standard run continues by itself, see above). With
`&resume=1` in the address and a list, it continues by itself after a reload.
Label maps kept for the `.tar` are in memory only and are lost in that case.

While it runs the page holds a screen wake lock where the browser allows it and records
(`page_hidden`) if the page was hidden during an examination; such a timing should be discarded.

## Running on a phone or tablet

A page gets WebAssembly threads, WebGPU and the checksum function used to verify the model files
only in a secure context, which for any address but `localhost` means `https://`. Opened as
`http://192.168.x.x:8377/` the app says so and stops. Two ways to get HTTPS:

**On the local network** (the examinations stay on your network):

```bash
python3 web/serve.py --lan
```

This listens on every interface, serves HTTPS and prints the address to open, for example
`https://192.168.x.x:8377/bench.html`. On first use it creates a private certificate authority and
a server certificate for this computer's addresses with the `openssl` command, in `web/.certs/`
(never served; do not deploy or share that folder). Until a device trusts that authority its
browser shows a certificate warning. On an iPhone or iPad:

1. In Safari open `https://<address>:8377/local-ca.crt`, tap through the warning (*Show Details*,
   *visit this website*), and allow the configuration profile to download.
2. Settings > General > VPN & Device Management: install the downloaded profile.
3. Settings > General > About > Certificate Trust Settings: turn on full trust for
   "SegLite-CT local CA" ("totalseg-small local CA" for a certificate made before 2026-11-24).
4. Open `https://<address>:8377/bench.html`. Under "This device" it must say *Secure context: yes*
   and *Cross-origin isolated: yes*. Then press **Run standard benchmark**.
5. Afterwards remove the profile again (Settings > General > VPN & Device Management).

Tapping through the warning without installing the authority used to be not enough in Chromium:
the page loaded but the model never finished loading. The page now works around that (see "A
model that never finishes loading"), but install the authority anyway: the browser treats a site
whose warning was clicked through as second-class in other ways too (no HTTP cache, for one).
On Android, install `local-ca.crt` under Settings > Security > Encryption & credentials > Install a
certificate > CA certificate. If the computer's address changes, restart `serve.py`; it issues a
new server certificate under the same authority, so nothing has to be reinstalled. A certificate
of your own (mkcert, `tailscale cert`) can be used with `--cert` and `--key`.

**On a static host** that sends the headers in [`_headers`](_headers) (Cloudflare Pages, Netlify):
no certificate steps, but the page is then public, and the examinations have to be on the device
(*Choose NIfTI files*) or published with it. Never publish `.certs/`. `testdata/bench10/` may be
published with its attribution (see [Standard benchmark](#standard-benchmark)); leave the
validation zips and `benchdata/` out.

### What to expect on an iPhone

Reported from an iPhone 16 Pro (Safari, `serve.py --lan`), not seen by the author of this page:
before the memory work below, the standard benchmark completed s0013 and the page was reset during
s0029; with the head features streamed (peak 1.5 GB here), the standard benchmark was reported to
run all the way through. The low-memory mode has since been taken further, and the default has become "Automatic" (Fast first); neither has been run on a phone. No results file
from the phone has been checked here. The rest of this list is what the code and the desktop
measurements imply and has not been run on an iPhone or iPad.

- **Memory is the likely limit.** On the Linux test machine the page's process peaks at about
  0.6 GB for a 2.0 M-voxel grid and 0.9 GB at 4.9 M in low-memory mode, and at 0.9 and 1.9 GB in
  Fast (see "Memory: the two modes"). How much a Safari tab may use on an
  iPhone 16 Pro (8 GB of RAM) is not known here. The 9 M-voxel limit was set from desktop
  measurements and will not protect a phone: expect failures well below it.
- **How it fails.** Under "Automatic" the first attempt is in Fast, which for s0029 peaks at
  1.9 GB here; the original code, on which an iPhone 16 Pro was reported not to get through
  s0029, peaked at 2.3 GB, and the version it was reported to get through at 1.5 GB. So Fast may
  or may not fit on that phone. If an allocation fails inside the runtime, the
  app and the benchmark run the scan again in low memory. If iOS ends the tab instead, Safari
  reloads the page: the benchmark then starts again from the first scan in low memory; the
  app says that it was closed during a run, switches "Automatic" to low memory and asks for the
  scan again. Expect that on a phone: a reload at the first large scan, and in the benchmark the
  scans before it done twice. To
  avoid it, choose "Low memory only" (`?memory=low`). With a mode chosen outright a failure is
  final: the app reports "The browser ran out of memory", or shows a fresh page if the tab was
  ended; the benchmark records the scan as failed or as ended by the browser.
- **Start-up.** onnxruntime-web declares a shared WebAssembly memory that may grow to 4 GB. If
  Safari on the phone refuses that, the page reports "The model could not be loaded" at start-up
  and nothing runs; there is no single-threaded fallback in that case.
- **Threads.** The app uses the core count the browser reports, up to 8. Safari may report fewer
  cores than the phone has; the "CPU threads" setting overrides it, so a run with the default and
  one with 6 shows whether that matters.
- **WebGPU.** Safari has WebGPU on by default from iOS 26; on iOS 18 it is behind a feature flag
  (Settings > Apps > Safari > Advanced > Feature Flags). In Safari on a Mac the runtime's 3D
  convolution shader did not compile (see Measurements), and the phone uses the same engine, so
  expect forced WebGPU to record an error for every examination and Automatic to use WebAssembly.
- **Staying in front.** iOS suspends a page that is not in front or whose screen is locked. The
  benchmark asks for a screen wake lock (Safari 16.4 or later); keep it in front and on a charger.
  Low Power Mode made a MacBook about three times slower; note the state in the device label,
  because Safari does not report it. A long run heats the phone, so later examinations may be
  slower than earlier ones for that reason alone.
- **Getting the results off.** Safari asks before each download and saves to the Files app.
  "Copy results" puts the JSON on the clipboard as an alternative.
- **Not reported by Safari:** device memory and `measureUserAgentSpecificMemory`; only
  `wasm_heap_bytes` will be filled in.

### Benchmark checks (2026-11-13)

Headless Chromium 153 on the 4-core Linux test machine, WebAssembly with 4 threads, the two local
test scans (s0013, s0029) with their Python label maps:

- List mode over `serve.py --lan` (HTTPS at the machine's network address, cross-origin isolated):
  both examinations completed, and JSON, CSV and `.tar` were written. No console errors and no
  request to another origin.
- The recorded agreement was recomputed in Python (nibabel/numpy) from the label maps in the
  `.tar` and the reference files: voxels that differ, mean and minimum Dice, voxel counts and the
  SHA-256 all match what the page wrote. s0013 refined: 684 of 12,167,925 voxels differ, mean Dice
  0.99982 over 68 structures (minimum 0.99884); s0029 refined: 3,379 of 37,980,000, mean Dice
  0.99928 over 107 (minimum 0.99438); s0013 nearest: 652; s0029 nearest: 3,536. The 684 and 652
  are the figures found earlier for the app.
- The label map from the benchmark is byte-identical to the one the app downloads for s0013.
- File selection: `s0013.nii.gz` with `s0013_nearest.nii.gz` and `s0013_refined.nii.gz` gives one
  examination, compared against the file matching the chosen output detail.
- Reloading the page during the first examination: the next load reports the interrupted run,
  records that examination as failed, and "Continue" runs the remaining one into the same file.
- `wasm_heap_bytes` was 0.30 GB for s0013 and 0.69 GB for s0029, while the whole browser peaked
  at 1.5 GB for s0013 (measured from outside, as in Measurements). So the runtime's memory is a
  minority of the peak; most of the rest is the page's own arrays.
  `memory_sampled_bytes` returned no sample for s0013 and one or two for s0029 (0.11 GB), which
  evidently does not cover the worker's memory. Neither field is the peak memory of the page;
  on a desktop, measure it from outside the browser.
- Times in these runs (40 to 42 s total for s0013, 59 to 84 s for s0029) were taken while other
  jobs used the machine and are not benchmark results.
- The certificate from `serve.py --lan` verifies with `curl --cacert web/.certs/ca.crt`, carries
  the machine's address as a subject alternative name, and `/.certs/` returns 404. In Chromium
  with the certificate *not* trusted but the warning bypassed, the page loaded and reported a
  secure, cross-origin-isolated context, but the runtime's thread workers were blocked and the
  model never finished loading. That is why the steps above install the authority; the app and
  the benchmark said so if the model was not ready after 60 s and 180 s (since replaced: see "A
  model that never finishes loading"). The browser run above
  ignored certificate errors browser-wide; a browser with the authority installed was not tried.

Not checked: any phone or tablet, Safari, Firefox, the profile installation steps on iOS, WebGPU
in benchmark mode (this machine's adapter fails the full-size network, as before), the message
shown on plain `http://` at a network address, the `&resume=1` automatic continuation, and the
reworded interrupted-run notice (changed after the reload test).

A defect found on the way: for a scan already in R-A-S orientation the worker kept no copy of the
label map after handing it to the page, so the benchmark's checksum saw an empty array. The same
would have produced empty DICOM-SEG / RT Structure Set files for a DICOM series in that
orientation (the DICOM checks above used other orientations). Fixed in `worker.js`.

## Third-party code

| Component | Version | Licence | Where |
|---|---|---|---|
| onnxruntime-web (Microsoft) | 1.31.1 | MIT | `vendor/ort/` (unmodified `ort.webgpu.min.mjs`, `ort-wasm-simd-threaded.asyncify.{mjs,wasm}`) |
| CharLS, via `@cornerstonejs/codec-charls` | 1.2.7 | BSD-3-Clause / MIT | `vendor/codecs/charls.{mjs,wasm}` |
| OpenJPEG, via `@cornerstonejs/codec-openjpeg` | 1.3.6 | BSD-2-Clause / MIT | `vendor/codecs/openjpeg.{mjs,wasm}` |
| OpenJPH, via `@cornerstonejs/codec-openjph` | 2.4.11 | BSD-2-Clause / MIT | `vendor/codecs/openjph.{mjs,wasm}` |

The codecs are the decode-only builds, unmodified except for one appended `export default` line
(see `vendor/codecs/README.md`). Everything else is written here: NIfTI, DICOM reading and writing,
JPEG Lossless / sequential JPEG / RLE decoding, contour tracing, gzip (the browser's
`CompressionStream`), resampling and the viewer. Label names, numbering and SNOMED CT codes follow
TotalSegmentator (Apache-2.0).

## Files

```
index.html  css/app.css
js/main.js      page logic            js/viewer.js    tri-planar viewer
js/worker.js    pipeline in a worker  js/pipeline.js  slab-wise head, classification, upsampling
js/gpuwatch.js  time limit for WebGPU js/ping.js      two-line worker: can a worker start a worker?
js/startwatch.js  step, elapsed time and time limit while the model loads
js/geometry.js  orientation, resampling
js/nifti.js     NIfTI reader/writer   js/dicom.js     DICOM series reader
js/codecs.js    pixel data decoders   js/dicomwrite.js  DICOM-SEG and RTSTRUCT writers
js/codes.js     SNOMED CT codes
model/          ONNX graphs + meta.json (SegLite-CT)
model_mr/       the same for SegLite-MR
vendor/ort/     onnxruntime-web       vendor/codecs/  JPEG-LS, JPEG 2000, HTJ2K decoders
bench.html  js/bench.js           benchmark mode
testdata/bench10/                 standard benchmark set (scans, Python label maps, manifest.json)
make_bench_manifest.py            writes that manifest
make_bench_list.py                list of examinations for manual mode (writes benchdata/)
split_trunk.py                    cuts model/trunk.onnx into the low-memory mode's graphs
serve.py  _headers
```
