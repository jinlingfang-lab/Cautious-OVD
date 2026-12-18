# cautious-ovd

**When Open-Vocabulary Traffic Detectors Become Overconfident: Scale- and Shift-Aware Calibration and Conformal Risk Control under Adverse Weather**

> Sequel to [`cautious-vision`](https://github.com/jinlingfang-lab/cautious-vision): moving from 32×32 cropped classification reliability to full-resolution open-vocabulary traffic object detection under real weather shifts.

## Problem & Motivation

In `cautious-vision`, we showed on CIFAR-10 and GTSRB that clean-validation temperature scaling breaks under distribution shift, and even 5-member deep ensembles remain "confidently wrong" under severe degradations. Moving to **real-world traffic detection** introduces three harder challenges:

1. **Multi-object localization + classification coupling** — object detectors must localize small, occluded targets in cluttered road scenes rather than classify pre-cropped 32×32 icons.
2. **Open-vocabulary detector (OVD) bias** — zero-shot detectors (`YOLO-World`, `Grounding DINO`) exhibit structural confidence distortion tied to **bounding-box pixel area**, **aspect ratio**, and **text prompt phrasing**.
3. **Lack of statistical risk guarantees** — heuristic validation thresholds fail silently under night, rain, fog, snow, or sandstorm domain shifts.

`cautious-ovd` investigates three research questions without retraining heavy detector backbones:

- **RQ1 (Shift & Bias Diagnosis):** How severely do zero-shot OVDs miscalibrate across real weather shifts (BDD100K Night/Rain/Fog-Snow, DAWN) and high-resolution camera corruptions, and how much is driven by target scale and prompt sensitivity?
- **RQ2 (Zero-Retrain Post-Hoc Calibration):** Can lightweight post-hoc calibrators combining box geometry (`log(area)`, aspect ratio, center distance), zero-cost no-reference image quality statistics (sharpness, luminance, high-frequency noise), and prompt-ensemble consistency outperform global Platt/temperature scaling?
- **RQ3 (Shift-Aware Conformal Risk Control):** Can quality-weighted Conformal Risk Control (CRC) control false-negative risk $\le \alpha$ on safety-critical classes (`pedestrian`, `rider`, `traffic light`, `traffic sign`) under weather shift with `< 1.5 ms` edge overhead?

## Experimental Design

### Datasets & Leak-Free Splitting

All calibration parameters are fit strictly on `cal_clean` (`clear + daytime` images sampled from BDD100K `train`) and verified to be scene-disjoint from all evaluation splits (`assert_disjoint_splits`):

| Split | Source | Purpose |
| --- | --- | --- |
| `cal_clean` | BDD100K `train` (`clear + daytime`, `N=2000`) | Fit calibrators `M1–M5` and conformal thresholds `C0–C3` |
| `test_id_clear_day` | BDD100K `val` (`clear + daytime`) | In-distribution benchmark |
| `test_shift_night` | BDD100K `val` (`night`) | Real low-light / glare shift |
| `test_shift_rain` | BDD100K `val` (`rainy`) | Real precipitation shift |
| `test_shift_fog_snow` | BDD100K `val` (`foggy` / `snowy`) | Real visibility degradation |
| `test_dawn` | DAWN (`Fog` / `Rain` / `Snow` / `Sand`) | Cross-dataset extreme-weather evaluation |

### Model & Ablation Matrix

- **Detectors:** `YOLO-World v2-S`, `YOLO-World v2-L`, `Grounding DINO (Swin-T)`, and closed-set anchor `YOLO11s`.
- **Calibrators (`M0–M5`):**
  - `M0`: Raw detector score
  - `M1`: Global Platt scaling (1D logit)
  - `M2`: Class-wise Platt scaling (with global fallback for rare classes)
  - `M3`: Scale-aware calibration (`logit + log(norm_area) + log(aspect_ratio) + center_dist`)
  - `M4`: Scale + no-reference image-quality calibration (`M3` + 7 image quality features)
  - `M5`: `M4` + multi-prompt consistency (`prompt_score_std`, `prompt_iou_agree`)
- **Risk Controllers (`C0–C3`):**
  - `C0`: Fixed validation-coverage threshold (heuristic baseline)
  - `C1`: Split Conformal Risk Control (CRC) on raw scores
  - `C2`: Split CRC on `M4`/`M5` calibrated scores
  - `C3`: Quality-Weighted Shift-Aware CRC (density-ratio reweighting via unlabeled target quality features)

## Compute Split: Local + Colab L4 Offline Cache

To iterate rapidly on an 8 GB laptop GPU (`RTX 4060`) and Colab `L4`:

1. **One-time inference (`scripts/extract_preds.py` / `notebooks/colab_extract.ipynb`):** Run each frozen detector once per split/prompt-set and save detections, GT matches, and 7D image-quality features to `.jsonl.gz` or `.parquet`.
2. **Instant local ablation (`scripts/run_benchmark.py`):** Run all `M0–M5` calibrators, `C0–C3` conformal controllers, and 1,000-resample bootstrap CIs locally in seconds from cached predictions.
3. **Consistent edge latency check (`scripts/bench_latency.py`):** Measure quality-feature extraction + calibration + CRC gating overhead on a single local machine.

## Setup & Verification

Core evaluation and unit tests require only the base environment (`torch`, `torchvision`, `numpy`, `pillow`, `matplotlib`):

```powershell
python -m unittest discover -s tests -v
```

Run the synthetic end-to-end smoke benchmark and latency check:

```powershell
python scripts/run_benchmark.py --synthetic-demo --output-dir outputs-smoke
python scripts/bench_latency.py --num-images 100
```

For real detector inference (`YOLO-World`, `Grounding DINO`, `YOLO11`) and Parquet output, install `requirements-infer.txt`.

## Current Status

- **M1 (Scaffold & Engine):** Core data schemas, leak-free BDD100K/DAWN splitters, high-resolution corruptions, 7D quality extractor, IoU matcher, detection metrics (`D-ECE`, `2D Scale D-ECE`, `AURC`, `Failure-AUROC`, `mAP`), `M0–M5` calibrators, `C0–C3` conformal controllers, synthetic benchmark, and unit tests are implemented and verified.
- **M2 (Next):** Extract full offline prediction caches on BDD100K + DAWN.

## License

MIT — see [LICENSE](LICENSE).
