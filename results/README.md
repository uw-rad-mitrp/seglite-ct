# Results on the public test partition

Per-examination results on the 89 examinations of the test partition of the TotalSegmentator CT
dataset, at native resolution, measured on one GPU (NVIDIA TITAN V, 12 GB). Each file holds, for
every examination, the Dice and normalized surface Dice (`nsd`: 3 mm tolerance; `nsd2`: 1.5 mm
tolerance) of each of the 117 structures, the time in seconds, and the peak GPU memory in GB; a metric that was not computed in a run is `null`.

| File | Model |
|---|---|
| `public_test/seglite_ct_3mm.json` | SegLite-CT 3 mm |
| `public_test/seglite_ct_1p5mm.json` | SegLite-CT 1.5 mm (3 mm network with the 1.5 mm stage) |
| `public_test/totalsegmentator_3mm.json` | TotalSegmentator 2.18.0, 3 mm model (`--fast`): accuracy |
| `public_test/totalsegmentator_1p5mm.json` | TotalSegmentator 2.18.0, 1.5 mm configuration: accuracy |
| `public_test/totalsegmentator_1p5mm_nsd1p5.json` | the same, surface Dice at 1.5 mm tolerance |
| `public_test/totalsegmentator_3mm_timing.json`, `totalsegmentator_1p5mm_timing.json` | time and memory of the two TotalSegmentator models, measured again on an idle machine; these are the times to use |
| `public_test/width_sweep_w64.json` … `w160.json` | trunk widths 64, 96, 128 and 160 at 30,000 iterations |
| `public_test/energy_gpu.json` | GPU energy per examination, 20 examinations per model |

Paired comparison of two files (Wilcoxon signed-rank test, bootstrap confidence intervals):

```bash
python scripts/stats.py results/public_test/seglite_ct_3mm.json results/public_test/totalsegmentator_3mm.json
```
