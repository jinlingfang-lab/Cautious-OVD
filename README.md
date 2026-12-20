# cautious-ovd

**When Open-Vocabulary Traffic Detectors Become Overconfident: Scale- and Shift-Aware Calibration and Conformal Risk Control under Adverse Weather**

> Sequel to [`cautious-vision`](https://github.com/jinlingfang-lab/cautious-vision): moving from 32×32 cropped classification reliability to full-resolution open-vocabulary traffic object detection under real adverse-weather shifts.

## Problem & Motivation

In `cautious-vision`, we showed on CIFAR-10 and GTSRB that clean-validation temperature scaling breaks under distribution shift (`CIFAR-10` ECE `0.0094 → 0.2758` at severity-5 corruptions), and even 5-member deep ensembles remain confidently wrong under strong noise (`65.4%` coverage at `29.10%` accepted accuracy on severity-5 Gaussian noise). Moving to **real-world traffic detection** introduces three harder challenges:

1. **Multi-object localization + classification coupling** — detectors must localize small, occluded targets in cluttered road scenes rather than classify pre-cropped 32×32 icons.
2. **Open-vocabulary detector (OVD) bias** — zero-shot detectors (`YOLO-World`, `Grounding DINO`) exhibit structural confidence distortion tied to **bounding-box scale**, **class priors**, and **text prompt phrasing**.
3. **Lack of statistical risk guarantees** — heuristic validation thresholds fail silently under night, rain, fog, snow, or sandstorm domain shifts.

`cautious-ovd` investigates three research questions **without retraining heavy detector backbones**:

- **RQ1 (Shift & Bias Diagnosis):** How severely do zero-shot OVDs miscalibrate across real weather shifts (BDD100K Night/Rain/Fog-Snow and cross-dataset DAWN) compared with a closed-set detector (`YOLO11s`), and how much residual error hides behind global `D-ECE` across object scales?
- **RQ2 (Zero-Retrain Post-Hoc Calibration):** Can lightweight post-hoc calibrators combining box geometry (`log(norm_area)`, `log(aspect_ratio)`, `center_dist`), `z`-clipped no-reference image quality statistics, multi-prompt consistency (`prompt_score_std`, `prompt_iou_agree`), and per-class intercepts outperform global and class-wise Platt scaling?
- **RQ3 (Shift-Aware Conditional Conformal Risk Control):** Given finite detector recall ceilings on BDD100K, can quality-weighted Conformal Risk Control (`QW-CRC`) over detectable ground-truth objects maintain conditional false-negative risk `FNR ≤ α` (`α = 0.10`) under real weather shifts with lightweight edge overhead (`5.74 ms/image` measured at `1280×720` on an RTX 4060 Laptop GPU)?

## Experimental Design

### Datasets & Leak-Free Splitting

All calibration parameters and conformal thresholds are fit strictly on `cal_clean` (`clear + daytime` images sampled from BDD100K `train`) and verified to be scene-disjoint from all evaluation splits (`assert_disjoint_splits`):

| Split | Source | Images | GT Boxes | Purpose |
| --- | --- | ---: | ---: | --- |
| `cal_clean` | BDD100K `train` (`clear + daytime`) | 2,000 | 38,703 | Fit calibrators `M1–M6` and controllers `C0–C3` |
| `test_id_clear_day` | BDD100K `val` (`clear + daytime`) | 1,764 | 34,105 | In-distribution benchmark |
| `test_shift_night` | BDD100K `val` (`night`) | 3,929 | 64,951 | Real low-light / glare shift |
| `test_shift_rain` | BDD100K `val` (`rainy`) | 452 | 8,443 | Real precipitation shift |
| `test_shift_fog_snow` | BDD100K `val` (`foggy` / `snowy`) | 502 | 9,848 | Real visibility degradation |
| `all_dawn` | DAWN (`fog`: 300, `rain`: 200, `sand`: 323, `snow`: 204) | 1,027 | 7,845 | Cross-dataset extreme-weather evaluation |

### Model & Ablation Matrix

- **Detectors (4 architectures × 6 splits = 24 offline caches):** `YOLO-World v2-S`, `YOLO-World v2-L` (CNN OVD), `Grounding DINO Swin-T` (Transformer OVD, token-span `positive_map` decoding + `batched_nms(0.70, max_det=300)`), and closed-set anchor `YOLO11s`.
- **Calibrators (`M0–M6`):**
  - `M0`: Raw detector score
  - `M1`: Global Platt scaling (1D logit)
  - `M2`: Class-wise Platt scaling (with global fallback for rare classes)
  - `M3`: Scale-aware calibration (`logit + log(norm_area) + log(aspect_ratio) + center_dist`)
  - `M4`: Scale + `z`-clipped (`[-3, 3]`) 7D no-reference image quality features
  - `M5`: `M4` + multi-prompt consistency (`prompt_score_std`, `prompt_iou_agree`)
  - `M6`: Full `Cautious-OVD` calibrator (per-class intercepts + scale + `z`-clipped quality + prompt consistency)
- **Conditional Risk Controllers (`C0–C3`, `α = 0.10` over detectable GT objects):**
  - `C0`: Fixed 90% retention-coverage threshold (heuristic baseline)
  - `C1`: Split Conformal Risk Control (CRC) on raw scores
  - `C2`: Split CRC on `M6` calibrated scores
  - `C3`: Quality-Weighted Shift-Aware CRC (`QW-CRC`, density-ratio reweighting via unlabeled target image quality features, weights clipped to `[0.1, 10.0]`)

## Main Results

### 1. Detection & Calibration Across Weather Shifts (Table 1 Highlight)

| Detector | Domain | mAP@50 | M0 (D-ECE / 2D-ECE / AUROC) | M1 (D-ECE / 2D-ECE / AUROC) | M6 (D-ECE / 2D-ECE / NLL / AUROC) |
| --- | --- | ---: | :---: | :---: | :---: |
| YOLO-World-S | ID Clear | 0.2577 | 0.2132 / 0.2132 / 0.8550 | 0.0080 / 0.0499 / 0.8550 | 0.0111 / 0.0225 / 0.3775 / **0.8914** |
| YOLO-World-S | Night | 0.1905 | 0.1800 / 0.1800 / 0.8005 | 0.0118 / 0.0272 / 0.8005 | 0.0248 / 0.0350 / 0.4004 / **0.8389** |
| YOLO-World-S | DAWN | 0.4420 | 0.1928 / 0.1935 / 0.8695 | 0.0380 / 0.0381 / 0.8695 | 0.0526 / 0.0654 / 0.4064 / **0.8881** |
| YOLO-World-L | ID Clear | 0.3373 | 0.3101 / 0.3101 / 0.8141 | 0.0095 / 0.0467 / 0.8141 | 0.0164 / **0.0323** / **0.4351** / **0.8770** |
| YOLO-World-L | Night | 0.2621 | 0.2910 / 0.2911 / 0.7762 | 0.0111 / 0.0346 / 0.7762 | 0.0236 / 0.0382 / **0.4797** / **0.8360** |
| YOLO-World-L | DAWN | 0.5573 | 0.2125 / 0.2133 / 0.8379 | 0.0967 / 0.0977 / 0.8379 | 0.0943 / 0.0995 / **0.4812** / **0.8713** |
| Grounding DINO-T | ID Clear | 0.4789 | 0.0629 / 0.0636 / 0.9332 | 0.0027 / 0.0094 / 0.9332 | **0.0022** / **0.0037** / **0.0868** / **0.9653** |
| Grounding DINO-T | Night | 0.3372 | 0.0580 / 0.0585 / 0.9057 | 0.0022 / 0.0099 / 0.9057 | 0.0035 / **0.0079** / **0.0909** / **0.9496** |
| Grounding DINO-T | DAWN | 0.5743 | 0.0550 / 0.0560 / 0.9729 | 0.0160 / 0.0160 / 0.9729 | **0.0118** / **0.0118** / **0.0449** / **0.9812** |
| YOLO11s (Closed) | ID Clear | 0.2580 | 0.0927 / 0.1004 / 0.9010 | 0.0073 / 0.0418 / 0.9010 | 0.0204 / **0.0219** / **0.3102** / **0.9167** |
| YOLO11s (Closed) | Night | 0.1961 | 0.0712 / 0.0712 / 0.8486 | 0.0124 / 0.0210 / 0.8486 | 0.0180 / 0.0211 / **0.3103** / **0.8646** |
| YOLO11s (Closed) | DAWN | 0.5341 | 0.0750 / 0.0760 / 0.9099 | 0.0191 / 0.0211 / 0.9099 | 0.0200 / 0.0386 / 0.3274 / **0.9116** |

![Scale-stratified miscalibration on ID clear daytime](assets/fig1_scale_miscalibration.png)

### 2. Conditional Conformal Risk Control (`α = 0.10`, Table 3 Highlight)

| Detector | Domain | C1 Raw (FNR / FDR / FPPI) | C2 M6 (FNR / FDR / FPPI) | C3 QW-CRC (FNR / FDR / FPPI) |
| --- | --- | :---: | :---: | :---: |
| YOLO-World-S | ID Clear | 0.1046 / 0.4844 / 8.62 | 0.1009 / **0.4298** / **6.83** | 0.1009 / 0.4298 / 6.83 |
| YOLO-World-S | Night | 0.1957 / 0.5792 / 7.94 | 0.1538 / 0.5669 / 7.83 | **0.1011** / 0.6148 / 10.13 |
| YOLO-World-S | Rain | 0.1029 / 0.5023 / 9.20 | 0.1119 / **0.4577** / **7.60** | **0.1008** / 0.4693 / 8.10 |
| YOLO-World-L | ID Clear | 0.0921 / 0.4034 / 7.12 | 0.0964 / **0.3269** / **4.95** | 0.0964 / 0.3269 / 4.95 |
| YOLO-World-L | Night | 0.1555 / 0.4598 / 5.90 | 0.1476 / 0.4026 / 4.46 | **0.1084** / 0.4330 / 5.31 |
| YOLO-World-L | Rain | 0.0955 / 0.4202 / 7.58 | 0.1122 / **0.3348** / **5.10** | **0.0990** / 0.3502 / 5.56 |
| Grounding DINO-T | ID Clear | 0.0929 / 0.7818 / 56.59 | 0.0951 / **0.6485** / **28.45** | 0.0942 / 0.6514 / 28.85 |
| Grounding DINO-T | Night | 0.1565 / 0.8208 / 53.77 | 0.1568 / 0.7043 / 27.08 | **0.1037** / 0.7771 / 42.43 |
| Grounding DINO-T | Rain | 0.0939 / 0.7946 / 58.80 | 0.1096 / **0.6568** / **28.34** | **0.0962** / 0.6840 / 32.36 |
| YOLO11s (Closed) | ID Clear | 0.0955 / 0.4822 / 8.43 | 0.0953 / **0.4374** / **7.19** | 0.0949 / 0.4386 / 7.23 |
| YOLO11s (Closed) | Night | 0.1933 / 0.6290 / 10.04 | 0.1853 / 0.6005 / 9.26 | **0.0828** / 0.7126 / 16.90 |
| YOLO11s (Closed) | Rain | 0.1066 / 0.5156 / 9.91 | 0.1136 / **0.4602** / **8.03** | **0.1043** / 0.4727 / 8.54 |

![Conditional conformal risk control across domains](assets/fig2_crc_shift_control.png)
![Box FDR and FPPI tradeoff across domains](assets/fig3_fdr_fppi_tradeoff.png)

On the **safety-critical subset** (`pedestrian`, `rider`, `traffic light`, `traffic sign`), the same pattern holds: `C2` reduces ID `FPPI` from `33.51 → 20.03` on `Grounding DINO-T` (`FNR 0.0995`), and `C3` pulls night `FNR` back from `0.1246 → 0.0966` (`Grounding DINO-T`), `0.1576 → 0.1007` (`YOLO-World-S`), and `0.1779 → 0.1283` (`YOLO-World-L`).

## Key Takeaways & Honest Limitations

- **CNN OVD vs. Transformer OVD vs. Closed-set:** Raw overconfidence is sharpest in CNN OVDs (`YOLO-World-L` `M0 D-ECE = 0.3101`, `YOLO-World-S` `0.2132`), far exceeding closed-set `YOLO11s` (`0.0927`) and Transformer-based `Grounding DINO-T` (`0.0629`).
- **Global `D-ECE` hides scale bias:** After `M1` global Platt scaling, `2D-ECE` remains `4×–6×` higher than global `D-ECE` on ID Clear (`YOLO-World-S`: `0.0080` vs. `0.0499`; `YOLO-World-L`: `0.0095` vs. `0.0467`; `YOLO11s`: `0.0073` vs. `0.0418`; `Grounding DINO-T`: `0.0027` vs. `0.0094`). `M6` achieves the best ID `NLL` and `Failure-AUROC` on all four detectors.
- **Calibration sharpens risk-controlled filtering:** At the same target `FNR ≈ 0.10` in-distribution, `C2 (M6)` cuts false alarms sharply relative to raw `C1` — halving `Grounding DINO-T` `FPPI` (`56.59 → 28.45`, `Box FDR 0.7818 → 0.6485`) and lowering `YOLO-World-L` `FPPI` (`7.12 → 4.95`).
- **Shift-aware `C3` restores night/rain risk control without target labels:** Under `test_shift_night`, unadapted `C1/C2` violate `α = 0.10` on all four detectors (`0.1476–0.1957`). Quality-weighted `C3` lowers the threshold automatically and restores night `FNR` to `0.1011` (`YOLO-World-S`), `0.1084` (`YOLO-World-L`), `0.1037` (`Grounding DINO-T`), and `0.0828` (`YOLO11s`).
- **Honest limitations:**
  1. *Zero-retrain recall ceiling:* At `conf_threshold = 0.01` on BDD100K, even keeping 100% of proposed boxes misses many tiny/occluded ground-truth objects (unconditional `FNR_min ≈ 0.39–0.47` on YOLO baselines), making global `FNR ≤ 0.10` infeasible and motivating conditional recall control over detectable objects.
  2. *Cross-dataset base-rate shift on DAWN:* Because DAWN images have lower Laplacian sharpness yet higher detector precision (`mAP@50 = 0.44–0.57`) than cluttered BDD100K frames, quality features learned on BDD `cal_clean` slightly over-penalize DAWN predictions for YOLO-World (`M4–M6` mildly higher `D-ECE` than `M3` on DAWN, even with `[-3, 3]` `z`-clipping).
  3. *Measured overhead:* `scripts/bench_latency.py` measures `5.737 ms/image` on `1280×720` frames on an RTX 4060 Laptop GPU (feature extraction + calibration + CRC gating), dominated by CPU/image quality statistics rather than calibration math.
  4. *Single split & real-shift focus:* Current tables use one leak-free calibration split (`seed = 42`, `500`-resample bootstrap CIs); multi-seed splitting and controlled synthetic corruptions (`colab_extract.ipynb` Cell 6) are deferred unless needed for camera-ready or rebuttal.

## Compute Split: Local + Colab L4 Offline Cache

1. **One-time inference (`scripts/extract_preds.py` / `notebooks/colab_extract.ipynb`):** Run each frozen detector once per split/prompt set on Colab `L4` and save detections, GT matches, and 7D image-quality features to `.jsonl.gz`.
2. **Instant local ablation (`scripts/run_benchmark.py`):** Evaluate `M0–M6` calibrators and `C0–C3` conformal controllers locally on cached predictions in ~40–90 s per detector (with optional `--safety-critical-only` and `--crc-mode conditional|total`).
3. **Unified tables & figures (`scripts/aggregate_tables.py`):** Generate `outputs/paper/paper_tables.md`, `paper_tables.tex`, and the three 300-DPI summary figures.

## Setup & Reproducibility

Core evaluation and unit tests require only `torch`, `torchvision`, `numpy`, `pillow`, and `matplotlib`:

```powershell
# 1. Unit tests (13/13)
python -m unittest discover -s tests -v

# 2. Local benchmark (all classes + safety-critical subset)
python scripts/run_benchmark.py --cache-dir caches/grounding-dino-t --output-dir outputs/grounding-dino-t
python scripts/run_benchmark.py --cache-dir caches/grounding-dino-t --output-dir outputs_safety/grounding-dino-t --safety-critical-only

# 3. Aggregate 4-detector tables (MD + LaTeX) and 300-DPI figures
python scripts/aggregate_tables.py --outputs-dir outputs --safety-dir outputs_safety --out-dir outputs/paper

# 4. Synthetic smoke demo & edge latency measurement
python scripts/run_benchmark.py --synthetic-demo --output-dir outputs-smoke
python scripts/bench_latency.py --num-images 100
```

For real detector inference (`YOLO-World`, `Grounding DINO`, `YOLO11`), install `requirements-infer.txt` (used in `notebooks/colab_extract.ipynb`).

## Project Status

- **M1 (Scaffold & Engine):** Completed (`src/`, unit tests, CI, leak-free splitters, latency bench).
- **M2 (Datasets & 24 Offline Caches):** Completed (BDD100K + DAWN × 4 detectors extracted on Colab L4; Grounding DINO `positive_map` token-span + `batched_nms` fix verified in commit `3817eae`).
- **M3 (Evaluation, Tables & Figures):** Completed (`M0–M6` with `[-3, 3]` `z`-clipping, conditional CRC `C0–C3`, safety-critical subset, `scripts/aggregate_tables.py`, unified Tables 1–4, and 3 publication figures).
- **M4 (Next):** Independent third-party audit, 2-page research summary / paper drafting, and arXiv preprint.

## License

MIT — see [LICENSE](LICENSE).
