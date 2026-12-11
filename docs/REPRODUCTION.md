# Reproduction from a fresh clone

**Verdict: the study reproduces.** The data curation, the tuned contour configuration and the headline conclusions match exactly; 261 of the 279 numbers in the paper are bit-identical and the other 18 are within 0.01.

## How it was run

- Fresh `git clone` of commit `9f6ef84` into `C:\acp_repro`: no data, no virtual environment, no checkpoints, no caches.
- One command: `scripts\run_experiments.ps1` (all 14 steps, including the dataset download from Simula).
- Machine: Windows 11, RTX 4060 Laptop 8 GB, Python 3.12.10, torch 2.11.0+cu128, torchvision 0.26.0, timm 1.0.30.
- Started 2026-12-10 09:30, finished 16:29 (about 7 hours), exit code 0, no step failed or had to be resumed.
- Compared with `python scripts/compare_reproduction.py C:\Projects\ML_Project C:\acp_repro`.

| Step | Started |
|---|---|
| 1 environment | 09:30 |
| 3 download + verify | 09:42 |
| 5 dedup, groups, splits, audit | 09:53 |
| 7 contour tuning | 09:55 |
| 10 classical baselines | 10:07 |
| 11 deep experiments (all six groups) | 10:45 |
| 12 analysis + figures | 16:10 |
| 13 bundle, interpretability, robustness | 16:11 |
| 14 paper assets + PDFs | 16:29 |

## What differed, and why

All 18 numbers that moved come from components that are not bit-deterministic on this setup; every ConvNeXt / ACGNet result, every statistical test on them and the contour Dice values reproduced exactly.

| Quantity | Original | Rerun |
|---|---|---|
| DINOv2 macro-F1 (± SD) | 0.9344 ± 0.0058 | 0.9333 ± 0.0025 |
| DINOv2 accuracy | 0.9343 | 0.9333 |
| DINOv2 polyp AUROC | 0.9916 | 0.9918 |
| DINOv2 ECE (± SD 0.0035 → 0.0042) | 0.0242 | 0.0271 |
| Ensemble macro-F1 | 0.9385 | 0.9372 |
| Ensemble accuracy | 0.9385 | 0.9373 |
| LightGBM, contour features: F1 / acc / AUROC | 0.806 / 0.807 / 0.972 | 0.802 / 0.803 / 0.973 |
| LightGBM, global + ellipse: F1 / acc / AUROC | 0.800 / 0.801 / 0.979 | 0.804 / 0.804 / 0.977 |
| XGBoost, global + contour: F1 / acc | 0.795 / 0.795 | 0.798 / 0.798 |

- **DINOv2 and the ensemble:** the ViT attention kernels are not deterministic on CUDA, so the DINOv2 runs (and the ensemble that includes them) drift slightly. The ranking is unchanged: the ensemble is still the best model and DINOv2 still the best single backbone.
- **LightGBM / XGBoost:** multithreaded tree building is not bit-reproducible; differences are under 0.005.
- **Profiling table (`paper/tables/profiling.tex`):** the two wall-clock columns changed a lot. Single-image latency went e.g. ConvNeXt-T 15.1 → 31.9 ms and DINOv2 30.5 → 12.8 ms; training minutes per run moved by up to 8.4 min (Swin-T 13.9 → 5.5). These depend on what else the laptop was doing. They are not among the graded paper numbers and no claim rests on them, but they should be read as indicative only. Parameter counts, peak VRAM and checkpoint sizes reproduced exactly.
- All other changed tracked files differ only in line endings (CRLF written by Windows vs LF in git) or are regenerated binaries.

## Problem found and fixed

The report build in step 14 produced an 8-page `report/report.pdf` that was actually the paper: with `TEXINPUTS` set to `..\paper;` only, MiKTeX found `paper\main.tex` before `report\main.tex`. Fixed in `scripts/run_experiments.ps1` by putting the current directory first (`.;..\paper;`); rebuilt in the clone, the report is 35 pages with no undefined citations or references.

---

# Comparator output

## 1. Data curation (must be identical)

- `n_ingested`: identical
- `n_after_cleaning`: identical
- `dedup`: identical
- `scene_groups`: identical
- `cleanlab_flagged`: identical
- `split_sizes`: identical
- `split_sha256`: identical

Data curation identical: **True**

## 2. Tuned contour configuration

identical

## 3. Every paper number

identical: 261, close: 18, moderate: 0, large: 0, text: 0, missing: 0 (of 279)

Close = within 0.01 (or 1 percentage point, or 2 % relative for counts).

## 4. Headline conclusions on the reproduced numbers

- contour guidance not significant (Holm p > 0.05): holds
- guided-vs-plain 95% CI includes zero: holds
- shuffled-contour control not significant: holds
- ellipse control not significant: holds
- contour Dice above central ellipse: holds

## Changes after this reproduction (2026-12-11 audit)

The comparison above is between the original run and the fresh clone, both at `9f6ef84`. The following audit fixes changed a few
reported numbers afterwards; everything else is untouched.

- **Robustness, shuffled-contour control:** the robustness script took both the mask *and* the features of another image, whereas
  training uses another image's mask with features recomputed from this image's pixels. Fixed to match training and re-run: the
  shuffled row moved by at most 0.01 (JPEG 50: 0.926 → 0.922, JPEG 10: 0.835 → 0.837, blur 3 px: 0.845 → 0.855). All other robustness
  rows are bit-identical. The conclusion is unchanged under JPEG and now stated separately for blur.
- **Majority-class baseline:** a 1e-9 random jitter on constant scores was removed, so its polyp AUROC is exactly 0.500 (was 0.492).
- **Standard deviations** of the calibration and conformal summaries now use the sample SD (ddof = 1) like every other table
  (e.g. coverage SD 1.1 % is unchanged at the shown precision).

