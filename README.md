<p align="center"><img src="img/logo.webp" alt="SegLite-CT" width="520"></p>

<p align="center"><a href="https://uw-rad-mitrp.github.io/seglite-ct/"><b>Open SegLite-CT in your browser</b></a> · For MR: <a href="https://uw-rad-mitrp.github.io/seglite-mr/">SegLite-MR</a> (<a href="https://github.com/uw-rad-mitrp/seglite-mr">repository</a>)</p>

# SegLite-CT

Resource-efficient whole-body CT segmentation. SegLite-CT labels the 117 anatomical structures of
TotalSegmentator's `total` task with one compact dilated-convolution network (4.2 million parameters,
8 MB) that processes the whole examination in one pass. It runs on a GPU in under a second, on a
processor without a GPU in a few seconds, and in a web page on a laptop or a telephone.

**Research use only. Not a medical device.** Not for diagnosis, treatment decisions or any other
clinical use.

This repository holds the website (try it at <https://uw-rad-mitrp.github.io/seglite-ct/>), the Python
package with its trained weights, and the per-examination results on the public test partition.

- **Paper:** McMillan AB. *SegLite-CT: Resource-Efficient Whole-Body CT Segmentation.*
  [arXiv:2612.32524](https://arxiv.org/abs/2612.32524)
- **Weights on Hugging Face:** [mitrp/seglite-ct](https://huggingface.co/mitrp/seglite-ct)

## Results

On the 89 examinations of the test partition of the TotalSegmentator CT dataset, at native resolution
(mean over 117 structures; time is the median per examination on one GPU):

| | Parameters | Dice | Surface Dice (3 mm) | Time | Peak GPU memory |
|---|---|---|---|---|---|
| TotalSegmentator 3 mm | 49.1 M | 0.806 | 0.933 | 13.5 s | 5.0 GB |
| **SegLite-CT 3 mm** | 4.2 M | 0.812 | 0.902 | 0.55 s | 1.0 GB |
| **SegLite-CT 1.5 mm** | 4.26 M | 0.842 | 0.907 | 0.67 s | 1.9 GB |
| TotalSegmentator 1.5 mm | | 0.930 | 0.957 | 86 s | 9.0 GB |

Volume overlap is on par with the TotalSegmentator 3 mm model; boundary accuracy is lower, and both are
well below the TotalSegmentator 1.5 mm configuration, which remains the tool to use where boundary
accuracy matters. The per-examination numbers behind the table are in [results/](results/README.md).

## Python package

```bash
pip install git+https://github.com/uw-rad-mitrp/seglite-ct.git
```

or, from a clone, `pip install -e .`. The weights are in `weights/` of the repository and on
[Hugging Face](https://huggingface.co/mitrp/seglite-ct); `-w 3mm` or `-w 1.5mm` downloads them from
there, so no clone is needed:

```bash
seglite-ct -i ct.nii.gz -o seg.nii.gz -w 1.5mm
```

With a clone, give the file:

```bash
seglite-ct -i ct.nii.gz -o seg.nii.gz -w weights/seglite_ct_3mm.pt
```

```bash
seglite-ct -i ct.nii.gz -o seg.nii.gz -w weights/seglite_ct_1p5mm_adapter.pt
```

Of these two, the first runs the 3 mm network and the second adds the 1.5 mm stage. An output name ending in
`.nii.gz` gives one multilabel file; any other name gives a directory with one binary mask per
structure. Output is on the input's own voxel grid and orientation, and the label numbers
([seglite_ct/labels.py](seglite_ct/labels.py)) are those of TotalSegmentator's `total` task.
Options: `-d cpu` to run without a GPU, `--nearest` for the fastest, blockier upsampling.

From Python:

```python
from seglite_ct.infer import load_model, segment_nifti
model = load_model("3mm", device="cuda")        # "1.5mm", or a weights file
seg_img, timings = segment_nifti(model, "ct.nii.gz", "seg.nii.gz")
```

### How it works

```
stem   (full res, 16 ch)  -- one 3x3x3 conv ------------------------+
enc    (1/2 res,  32 ch)  -- one residual block -------------+      |
trunk  (1/4 res,  96 ch)  -- 8 residual blocks, dilation     |      |
                              1,2,3,5,8,5,2,1                |      |
up     (1/2 res,  32 ch)  -- 1x1 + upsample + skip ----------+      |
head   (full res, 24 ch)  -- 1x1 + upsample + skip -----------------+
classifier                -- 1x1x1 conv, 24 -> 118
```

- **Dilation instead of depth.** The wide layers sit at one quarter resolution, where dilations up to
  8 give a receptive field of more than a metre at 3 mm. Only two cheap convolutions run at full
  resolution ([model.py](seglite_ct/model.py)).
- **One pass, no sliding window.** The whole 3 mm volume goes through the network at once, on the
  bounding box of the body.
- **No 118-channel volume.** The classifier is a 1x1x1 convolution, so it commutes with trilinear
  interpolation: labels are copied where all neighbours agree, and features are interpolated and
  classified only next to a label boundary ([infer.py](seglite_ct/infer.py)).
- **1.5 mm stage.** A small stage (24,000 parameters) refines the 3 mm features at 1.5 mm
  ([fine.py](seglite_ct/fine.py)).

### Reproduce

`RAW` holds the TotalSegmentator CT dataset as `Images/<id>.nii.gz`, `Masks/<id>.nii.gz` (merged label
maps) and `meta.csv`.

```bash
python scripts/prepare_data.py RAW DATA3MM
```

```bash
python -m seglite_ct.train DATA3MM runs/w96 --widths 16 32 96 --iters 90000 --batch 2 --crop 128 112 144 --lr 1e-3 --cldice 0.3 --var-size 0.15 --fov-prob 0.15
```

```bash
python scripts/export_weights.py runs/w96/last.pt weights/seglite_ct_3mm.pt
```

```bash
python scripts/evaluate.py small RAW results/my_run.json --weights weights/seglite_ct_3mm.pt
```

The 1.5 mm stage is trained with `python -m seglite_ct.train_fine` on data prepared by
`scripts/prepare_data15.py`. Other scripts: `stats.py` and `compare.py` (paired tests and tables),
`benchmark.py` (time and memory), `energy.py` (GPU energy), `external_validation.py` (agreement with
TotalSegmentator on examinations without manual labels), `export_onnx.py` (the browser models) and
`dicom_cohort_info.py` (cohort description from DICOM headers).

## In the browser


The website runs the 3 mm network entirely in a web page. The scan is read and processed on the user's own device: **nothing is
uploaded**.

### What it does

- Reads one NIfTI file or one DICOM CT series (classic or enhanced; uncompressed, RLE, JPEG,
  JPEG Lossless, JPEG-LS, JPEG 2000, HTJ2K).
- Runs the network with ONNX Runtime Web on WebAssembly (threads and SIMD) or WebGPU.
- Shows the result in a tri-planar viewer with a table of volumes and Hounsfield statistics.
- Exports a NIfTI label map and a CSV table and, for DICOM input, a DICOM Segmentation object and
  an RT Structure Set.
- `bench.html` times a fixed set of 10 public examinations on the device and compares the label
  maps with the reference implementation.

### Run it

It is a static site: any web server will do.

```bash
python3 serve.py
```

then open <http://127.0.0.1:8377/>. `python3 serve.py --lan` serves HTTPS on the local network for
phones and tablets.

The site sends nothing to any other origin and its content-security policy forbids it. For
WebAssembly threads the page must be cross-origin isolated; `serve.py` and `_headers` send the
headers for that, and on hosts that cannot (GitHub Pages) a small service worker adds them.

### Layout

| | |
|---|---|
| `index.html`, `bench.html` | the app and the benchmark page |
| `js/`, `css/`, `img/` | page code, styles, logos and icons |
| `model/` | the network as ONNX files, with `meta.json` |
| `vendor/` | ONNX Runtime Web and the DICOM codecs, with their licences |
| `testdata/bench10/` | the benchmark set: 10 examinations of the TotalSegmentator test split with reference label maps |
| `serve.py` | local server with the right headers |
| [DEVELOPMENT.md](DEVELOPMENT.md) | how the website works and what was checked |
| `seglite_ct/`, `scripts/`, `weights/` | the Python package, its scripts and the trained weights |
| `results/` | per-examination results on the public test partition |

## Credits

Built on [ONNX Runtime Web](https://onnxruntime.ai/) (MIT). Compressed DICOM is decoded with CharLS,
OpenJPEG and OpenJPH through the Cornerstone codecs (MIT/BSD). Label definitions and the benchmark
examinations come from the TotalSegmentator CT dataset (Wasserthal et al., Radiology: Artificial
Intelligence 2023; dataset CC BY 4.0, doi:10.5281/zenodo.10047292). SegLite-CT is an independent
project and is not affiliated with TotalSegmentator.

## License

The code in this repository is released under the [Apache License 2.0](LICENSE). The files in
`vendor/` keep their own licences, which are included there. The examinations in
`testdata/bench10/` are from the TotalSegmentator CT dataset and remain under CC BY 4.0. The weights in
`weights/` and `model/` were trained on that dataset.
