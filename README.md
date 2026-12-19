<p align="center"><img src="img/logo.webp" alt="SegLite" width="400"></p>

# SegLite in the browser

CT and MR segmentation that runs entirely in a web page. SegLite-CT labels the 117 anatomical
structures of TotalSegmentator's `total` task in CT, and SegLite-MR the 50 structures of its
`total_mr` task in MR, each with one compact network (about 4 million parameters, 3 mm, one pass). The scan is read and processed on the user's own device: **nothing is
uploaded**.

**Research use only. Not a medical device.** Not for diagnosis, treatment decisions or any other
clinical use.

## What it does

- With "MR" chosen as the scan type, runs SegLite-MR instead: the 50 structures of the `total_mr`
  task in an MR volume (NIfTI or a DICOM MR series), with volumes but no intensity statistics.
- Reads one NIfTI file or one DICOM CT series (classic or enhanced; uncompressed, RLE, JPEG,
  JPEG Lossless, JPEG-LS, JPEG 2000, HTJ2K).
- Runs the network with ONNX Runtime Web on WebAssembly (threads and SIMD) or WebGPU.
- Shows the result in a tri-planar viewer with a table of volumes and Hounsfield statistics.
- Exports a NIfTI label map and a CSV table and, for DICOM input, a DICOM Segmentation object and
  an RT Structure Set.
- `bench.html` times a fixed set of 10 public examinations on the device and compares the label
  maps with the reference implementation.

## Run it

It is a static site: any web server will do.

```bash
python3 serve.py
```

then open <http://127.0.0.1:8377/>. `python3 serve.py --lan` serves HTTPS on the local network for
phones and tablets.

The site sends nothing to any other origin and its content-security policy forbids it. For
WebAssembly threads the page must be cross-origin isolated; `serve.py` and `_headers` send the
headers for that, and on hosts that cannot (GitHub Pages) a small service worker adds them.

## Layout

| | |
|---|---|
| `index.html`, `bench.html` | the app and the benchmark page |
| `js/`, `css/`, `img/` | page code, styles, logos and icons |
| `model/` | the network as ONNX files, with `meta.json` |
| `vendor/` | ONNX Runtime Web and the DICOM codecs, with their licences |
| `testdata/bench10/` | the benchmark set: 10 examinations of the TotalSegmentator test split with reference label maps |
| `serve.py` | local server with the right headers |
| [DEVELOPMENT.md](DEVELOPMENT.md) | how it works and what was checked |

## Credits

Built on [ONNX Runtime Web](https://onnxruntime.ai/) (MIT). Compressed DICOM is decoded with CharLS,
OpenJPEG and OpenJPH through the Cornerstone codecs (MIT/BSD). Label definitions and the benchmark
examinations come from the TotalSegmentator CT dataset (Wasserthal et al., Radiology: Artificial
Intelligence 2023; dataset CC BY 4.0, doi:10.5281/zenodo.10047292). SegLite-MR was trained and evaluated on the
TotalSegmentator MRI dataset v3.0.0 (Akinci D'Antonoli et al., arXiv:2405.19492; dataset CC BY 4.0,
doi:10.5281/zenodo.22688334). SegLite is an independent
project and is not affiliated with TotalSegmentator.

## License

The code in this repository is released under the [Apache License 2.0](LICENSE). The files in
`vendor/` keep their own licences, which are included there. The examinations in
`testdata/bench10/` are from the TotalSegmentator CT dataset and remain under CC BY 4.0.
