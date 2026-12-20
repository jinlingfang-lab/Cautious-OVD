# cautious-ovd

**Global Scaling Fixes Global Calibration, Not Scale-Conditioned Bias or Under-Shift Risk: A Post-Hoc Calibration and Conditional Conformal Study of Open-Vocabulary Traffic Detectors**

> Sequel to [`cautious-vision`](https://github.com/jinlingfang-lab/cautious-vision): moving from 32×32 cropped classification reliability to full-resolution open-vocabulary traffic object detection under real adverse-weather shifts.

## Problem & Motivation

In `cautious-vision`, clean-validation temperature scaling lowered CIFAR-10 ECE (`0.0241 → 0.0094`, 5-seed mean) but broke under severity-5 camera corruptions (`0.2758`); even a 5-member deep ensemble (`0.2091`) still answered `65.4%` of severity-5 Gaussian noise inputs at `29.10%` accepted accuracy. Moving to **real-world traffic detection** introduces three harder challenges:

1. **Multi-object localization + classification coupling** — detectors must localize small, occluded targets in cluttered road scenes rather than classify pre-cropped 32×32 icons.
2. **Architecture-dependent confidence bias** — CNN open-vocabulary detectors (`YOLO-World`) exhibit far stronger raw overconfidence than Transformer-based `Grounding DINO` or closed-set `YOLO11s`, and global scaling leaves scale-conditioned error behind.
3. **Lack of shift-robust risk control** — heuristic thresholds and exchangeable Split CRC thresholds both shift away from target miss rates under night and rain domain shifts.

Without retraining detector backbones, `cautious-ovd` investigates three research questions:

- **RQ1 (Diagnosis):** How severely do zero-shot CNN and Transformer OVDs miscalibrate across real weather shifts (BDD100K Night/Rain/Fog-Snow and DAWN) compared with closed-set `YOLO11s`, and how much error hides behind equal-bin global `D-ECE`?
- **RQ2 (Zero-Retrain Calibration):** How do post-hoc calibrators (`M1–M6` plus non-parametric `M_iso`) trade off global `D-ECE`, scale-conditioned `2D-ECE`, `NLL`, and `Ranking-AUROC` in-distribution and under shift?
- **RQ3 (Post-Proposal Conditional Risk Control):** Among detector-matched ground-truth objects (explicitly distinguished from unconditional recall ceilings), how well do Split CRC (`C1`, `C2`), transductive Quality-Weighted CRC (`C3`), and Mondrian CRC (`C4`) trade off post-proposal `FNR` against `Box FDR` and `FPPI`?

## Experimental Design (Strict Disjoint Calibration Split)

All models are evaluated on **disjoint splits** (`assert_disjoint_splits`). Critically, `cal_clean` (`N=2,000`) is **further split into two disjoint halves** (`split_calibration_rows`, zero `image_id` or `scene_key` overlap — `948` vs. `942` scene keys across `1,000 / 1,000` images; note this is `image-disjoint + scene_key-disjoint`, not full video-sequence grouping):
- **`cal_fit` (`1,000` images):** fits calibrators `M1–M6`, `M_iso`, and `M_kuppers`.
- **`cal_crc` (`1,000` images):** fits conformal thresholds `C0–C4` and `C3` source quality statistics.

| Split | Source | Images | GT Boxes | Role |
| --- | --- | ---: | ---: | --- |
| `cal_clean` (`cal_fit` / `cal_crc`) | BDD100K `train` (`clear + daytime`) | 1,000 / 1,000 | 38,703 total | Disjoint calibrator fit / CRC threshold fit |
| `test_id_clear_day` | BDD100K `val` (`clear + daytime`) | 1,764 | 34,105 | In-distribution benchmark |
| `test_shift_night` | BDD100K `val` (`night`) | 3,929 | 64,951 | Real low-light / glare shift |
| `test_shift_rain` | BDD100K `val` (`rainy`) | 452 | 8,443 | Real precipitation shift |
| `test_shift_fog_snow` | BDD100K `val` (`foggy` / `snowy`) | 502 | 9,848 | Real visibility degradation |
| `all_dawn` | DAWN (`fog`: 300, `rain`: 200, `sand`: 323, `snow`: 204) | 1,027 | 7,845 | Cross-dataset extreme weather (`pedestrian` only for safety subset) |

### Anchored Top-Venue Protocols vs. Supplementary Analyses

This is an **empirical & diagnostic study** (not a novel detector architecture). Rather than inventing an ad-hoc framework, our primary evaluation directly anchors on established **top-venue protocols**, while keeping extra baselines and shift heuristics clearly separated as supplementary ablations:

| Component | Primary Top-Venue Anchor | Exact Scope in `cautious-ovd` |
| --- | --- | --- |
| **Under-shift calibration audit** | **Ovadia et al. (NeurIPS 2019)** [2] & **Guo et al. (ICML 2017)** [1]; metric & baseline **Küppers et al. (CVPRW 2020)** [3] | ID-fitted calibrators (incl. faithful **`M_kuppers`** `[logit(s), cx, cy, w, h]`) evaluated across real weather shifts using greedy `IoU >= 0.5` matching, equal `10`-bin `D-ECE`, joint `2D-ECE` (`10×3`), `NLL`, `Ranking-AUROC`, and paired image-level bootstrap `ΔNLL`. |
| **Downstream risk control** | **Angelopoulos et al. (ICLR 2024)** [5] *(detection FNR setup: Andéol et al. [6])* | Strictly disjoint `cal_fit` / `cal_crc` **Split CRC** on monotone image-level FNR (`alpha = 0.10`), comparing raw `C1` vs. calibrated `C2` (with full unconditional recall ceilings in Table 3b). |
| **Benchmarks & OVD backbones** | **BDD100K (CVPR 2020)** [9], **YOLO-World (CVPR 2024)** [7], **Grounding DINO (ECCV 2024)** [8] | `YOLO-World v2-S/L` (CNN OVD), `Grounding DINO Swin-T` (Transformer OVD, `positive_map` decoding padded to 256 logits + `batched_nms(0.70, max_det=300)`), and closed-set anchor `YOLO11s` across BDD100K + cross-dataset **DAWN** [10]. |
| **Supplementary ablations & shift sensitivity** | *Controls & heuristics (not core claims)* | `M_iso` (pure-NumPy PAVA 1D isotonic), `M2 / M4 / M5` (step-wise feature ablations; `z`-clipped `[-3, 3]` non-score covariates), `C0` (fixed 90% coverage on `M6`), `C4` (Mondrian per-class Split CRC), and **transductive** `C3` (quality density-ratio heuristic inspired by **Tibshirani et al., NeurIPS 2019** [4], clipped `[0.1, 10.0]`). |

**Core Calibrator Progression:** `M0` raw → `M1` global Platt [1] → **`M_kuppers`** faithful box-geometry logistic (`[logit(s), cx, cy, w, h]` [3]) → `M3` area/aspect/center-distance (`logit + log(norm_area) + log(aspect) + center_dist`) → `M6` full covariates (`M3` + `z`-clipped 7D image quality + multi-prompt consistency + per-class intercepts). Full `M0–M6 + M_iso + M_kuppers` ladder lives in `outputs/paper/paper_tables.md` Table 2.

## Main Results (Post-Audit Disjoint Split)

### 1. Calibration Summary (Equal 10-bin ECE, Table 1 Highlight)

| Detector | Domain | mAP@50 | M0 (D-ECE / 2D-ECE / AUROC) | M1 (D-ECE / 2D-ECE / AUROC) | M_iso (D-ECE / 2D-ECE / NLL) | M6 (D-ECE / 2D-ECE / NLL / AUROC) |
| --- | --- | ---: | :---: | :---: | :---: | :---: |
| YOLO-World-S | ID Clear | 0.2577 | 0.2132 / 0.2132 / 0.8550 | **0.0039** / 0.0494 / 0.8550 | 0.0088 / 0.0476 / 0.4328 | 0.0109 / **0.0223** / **0.3773** / **0.8915** |
| YOLO-World-S | Night | 0.1905 | 0.1800 / 0.1800 / 0.8005 | **0.0111** / **0.0263** / 0.8005 | 0.0161 / 0.0282 / 0.4372 | 0.0184 / 0.0267 / **0.4004** / **0.8381** |
| YOLO-World-S | DAWN | 0.4420 | 0.1928 / 0.1935 / 0.8695 | 0.0402 / 0.0402 / 0.8695 | **0.0392** / **0.0393** / 0.4365 | 0.0482 / 0.0640 / **0.4073** / **0.8871** |
| YOLO-World-L | ID Clear | 0.3373 | 0.3101 / 0.3101 / 0.8141 | **0.0083** / 0.0449 / 0.8141 | 0.0097 / 0.0437 / 0.5223 | 0.0163 / **0.0319** / **0.4353** / **0.8768** |
| YOLO-World-L | Night | 0.2621 | 0.2911 / 0.2911 / 0.7762 | **0.0132** / 0.0343 / 0.7762 | 0.0174 / **0.0335** / 0.5468 | 0.0256 / 0.0372 / **0.4828** / **0.8351** |
| YOLO-World-L | DAWN | 0.5573 | 0.2125 / 0.2133 / 0.8379 | 0.1004 / 0.1008 / 0.8379 | 0.0999 / 0.1001 / 0.5290 | **0.0894** / **0.0960** / **0.4802** / **0.8708** |
| Grounding DINO-T | ID Clear | 0.4789 | 0.0629 / 0.0636 / 0.9332 | 0.0023 / 0.0093 / 0.9332 | **0.0009** / 0.0088 / 0.1160 | 0.0020 / **0.0036** / **0.0868** / **0.9653** |
| Grounding DINO-T | Night | 0.3372 | 0.0580 / 0.0585 / 0.9057 | **0.0023** / 0.0099 / 0.9057 | 0.0031 / 0.0096 / 0.1126 | 0.0035 / **0.0076** / **0.0911** / **0.9496** |
| Grounding DINO-T | DAWN | 0.5743 | 0.0548 / 0.0560 / 0.9729 | 0.0162 / 0.0162 / 0.9729 | 0.0160 / 0.0160 / 0.0536 | **0.0111** / **0.0111** / **0.0444** / **0.9812** |
| YOLO11s (Closed) | ID Clear | 0.2580 | 0.0927 / 0.1004 / 0.9010 | 0.0081 / 0.0413 / 0.9010 | **0.0049** / 0.0419 / 0.3370 | 0.0198 / **0.0219** / **0.3102** / **0.9168** |
| YOLO11s (Closed) | Night | 0.1961 | 0.0712 / 0.0712 / 0.8486 | 0.0124 / 0.0214 / 0.8486 | **0.0062** / **0.0197** / 0.3217 | 0.0181 / 0.0209 / **0.3110** / **0.8639** |
| YOLO11s (Closed) | DAWN | 0.5341 | 0.0750 / 0.0760 / 0.9099 | 0.0191 / **0.0221** / 0.9099 | 0.0197 / 0.0222 / 0.3296 | **0.0186** / 0.0391 / **0.3295** / **0.9109** |

**Table note:** **Bold** = best among the four **displayed columns** (`M0`, `M1`, `M_iso`, `M6`); see `outputs/paper/paper_tables.md` Table 2 for the full `M0–M6 + M_iso + M_kuppers` ladder and Table 2c for 5-seed split stability.

**Paired image-level bootstrap `ΔNLL (M6 − M1)` on ID Clear (image-averaged, box-unweighted; negative favors `M6`; bootstrap resamples images only, excluding calibrator training variance):** `YOLO-World-S`: `-0.0577 [-0.0608, -0.0546]`; `YOLO-World-L`: `-0.0891 [-0.0936, -0.0847]`; `Grounding DINO-T`: `-0.0292 [-0.0303, -0.0283]`; `YOLO11s`: `-0.0345 [-0.0371, -0.0320]`. All four CIs are strictly negative on ID Clear and Night.

![Scale-stratified miscalibration on ID clear daytime (10-bin ECE)](assets/fig1_scale_miscalibration.png)

### 2. Post-Proposal Conditional CRC (`α = 0.10`, Table 3 Highlight)

> **Important:** Compare `FPPI` **within each detector only** (`Grounding DINO-T` retains up to `max_det=300` candidates/image at `conf=0.01`, whereas YOLO models emit ~24–35 boxes/image). Full unconditional recall ceilings (`FNR_min`: `YOLO-World-S` `0.4634`, `YOLO-World-L` `0.3953`, `YOLO11s` `0.4720`, `Grounding DINO-T` `0.1136` on ID Clear) are reported in `outputs/paper/paper_tables.md` Table 3b.

| Detector | Domain | C0 Fixed-90% (M6) | C1 Raw (FNR / FDR / FPPI) | C2 M6 (FNR / FDR / FPPI) | C3 QW-CRC trans. (FNR / FDR / FPPI) | C4 Mondrian M6 |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| YOLO-World-S | ID Clear | 0.0048 / 0.6190 / 16.75 | 0.1046 / 0.4844 / 8.62 | 0.1014 / **0.4289** / **6.80** | 0.1006 / 0.4303 / 6.83 | 0.1073 / 0.4839 / 8.89 |
| YOLO-World-S | Night | 0.0045 / 0.7148 / 17.84 | 0.1957 / 0.5792 / 7.94 | 0.1896 / 0.5385 / 6.66 | **0.0624** / 0.6504 / 12.32 | 0.2090 / 0.5941 / 8.64 |
| YOLO-World-L | ID Clear | 0.0080 / 0.4764 / 10.57 | 0.0921 / 0.4034 / 7.12 | 0.0949 / **0.3278** / **4.98** | 0.0945 / 0.3283 / 5.00 | 0.0973 / 0.3700 / 6.40 |
| YOLO-World-L | Night | 0.0145 / 0.5337 / 9.08 | 0.1555 / 0.4598 / 5.90 | 0.1890 / 0.3724 / 3.72 | **0.0790** / 0.4589 / 6.17 | 0.2019 / 0.4059 / 4.64 |
| Grounding DINO-T | ID Clear | 0.0002* / 0.9391 / 254.44 | 0.0929 / 0.7818 / 56.59 | 0.0932 / **0.6525** / **29.14** | 0.0922 / 0.6556 / 29.56 | 0.1032 / 0.7344 / 43.66 |
| Grounding DINO-T | Night | 0.0002* / 0.9506 / 253.81 | 0.1565 / 0.8208 / 53.77 | 0.1619 / 0.6976 / 26.12 | **0.0662** / 0.8299 / 62.05 | 0.1935 / 0.7495 / 34.53 |
| YOLO11s (Closed) | ID Clear | 0.0056 / 0.6731 / 21.34 | 0.0939 / 0.4858 / 8.57 | 0.0963 / **0.4335** / **7.07** | 0.0961 / 0.4347 / 7.11 | 0.0978 / 0.4889 / 9.32 |
| YOLO11s (Closed) | Night | 0.0081 / 0.8042 / 30.43 | 0.1903 / 0.6322 / 10.23 | 0.1918 / 0.5944 / 9.02 | **0.0700** / 0.7296 / 18.69 | 0.2133 / 0.6610 / 11.97 |

*\*On `Grounding DINO-T`, `C0` (`tau = 0.000`) is a degenerate operating point at the 300-box candidate cap.*

![Post-proposal conditional FNR across domains (disjoint split)](assets/fig2_crc_shift_control.png)
![Box FDR and FPPI tradeoff across domains](assets/fig3_fdr_fppi_tradeoff.png)
![FNR-FPPI risk tradeoff curves with C0-C3 operating points](assets/fig4_fnr_fppi_curve.png)

### 3. 5-Seed Disjoint Split Stability (`mean ± sample std`, `ddof=1`, seeds `[42, 0, 1, 2, 3]`)

To rule out single-seed split artifacts, `scripts/run_multiseed_stability.py` re-runs five disjoint scene-key-grouped 50/50 `cal_fit / cal_crc` splits across all four detectors (full table in `outputs/paper/multiseed_stability.md` and `paper_tables.md` Table 2c):

| Detector | ID 2D-ECE (`M1 / M_kuppers / M3 / M6`) | ID NLL (`M1 / M_kuppers / M6`) | Shift AUROC (`M1 / M_kuppers / M6`) | ID C2 FPPI | Night C2 FNR | Night C3 FNR / FPPI | `ΔNLL < 0` (ID / Night) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| YOLO-World-S | `0.0494±0.0006` / `0.0221±0.0003` / `0.0198±0.0007` / `0.0225±0.0005` | `0.4318±0.0001` / `0.4121±0.0001` / `0.3776±0.0003` | `0.8408±0.0000` / `0.8453±0.0002` / `0.8705±0.0003` | `6.84±0.16` | `0.1594±0.0198` | `0.0575±0.0112` / `12.63±0.64` | `5/5` / `5/5` |
| YOLO-World-L | `0.0456±0.0028` / `0.0206±0.0009` / `0.0350±0.0008` / `0.0322±0.0010` | `0.5217±0.0002` / `0.4926±0.0002` / `0.4355±0.0001` | `0.8102±0.0000` / `0.8217±0.0002` / `0.8598±0.0001` | `4.97±0.06` | `0.1550±0.0221` | `0.0625±0.0132` / `6.74±0.46` | `5/5` / `5/5` |
| Grounding DINO-T | `0.0093±0.0002` / `0.0075±0.0002` / `0.0078±0.0002` / `0.0037±0.0001` | `0.1160±0.0000` / `0.1144±0.0000` / `0.0868±0.0000` | `0.9359±0.0000` / `0.9389±0.0000` / `0.9641±0.0001` | `28.79±0.69` | `0.1565±0.0040` | `0.0642±0.0066` / `63.37±4.76` | `5/5` / `5/5` |
| YOLO11s (Closed) | `0.0415±0.0003` / `0.0194±0.0002` / `0.0205±0.0004` / `0.0225±0.0005` | `0.3370±0.0000` / `0.3190±0.0001` / `0.3103±0.0001` | `0.8903±0.0000` / `0.8935±0.0001` / `0.8996±0.0002` | `7.23±0.15` | `0.1826±0.0177` | `0.0660±0.0075` / `18.97±0.89` | `5/5` / `5/5` |

All paired image-averaged `ΔNLL(M6 − M1)` signs are negative in **`5/5` seeds** on both ID Clear and Night for all four detectors, and transductive `C3` yields Night conditional `FNR <= 0.10` in **`5/5` seeds** on all four detectors (at `1.6×–2.4×` higher `FPPI`). By contrast, per-class Mondrian `C4` shows noticeably higher split-seed `FPPI` variance on `Grounding DINO-T` (`45.97 ± 7.29` ID, `39.25 ± 7.73` Night) due to rare-class calibration counts.

## Key Answers & Honest Limitations

- **Answer to RQ1 (Global `D-ECE` hides scale bias):** Even under equal `10`-bin confidence binning, `M1` leaves substantial `2D-ECE` relative to global `D-ECE` on ID Clear (`YOLO-World-S`: `0.0039` vs. `0.0494`; `YOLO-World-L`: `0.0083` vs. `0.0449`; `YOLO11s`: `0.0081` vs. `0.0413`; `Grounding DINO-T`: `0.0023` vs. `0.0093`). Note that `2D-ECE` (`10×3 = 30` cells) is a finer joint partition, so its raw magnitude is not directly subtractable from 10-bin 1D `D-ECE`. Same-granularity 10-bin per-scale ECE after `M1` confirms scale-conditioned bias directly (`Small / Medium / Large`): `YOLO-World-S` `0.0559 / 0.0280 / 0.1001`, `YOLO-World-L` `0.0240 / 0.0316 / 0.1269`, `YOLO11s` `0.0333 / 0.0298 / 0.1032`, `Grounding DINO-T` `0.0082 / 0.0086 / 0.0156`. Raw overconfidence is largest in CNN OVDs (`0.2132–0.3101`) vs. closed-set `YOLO11s` (`0.0927`) and Transformer `Grounding DINO-T` (`0.0629`).
- **Answer to RQ2 (Nuanced win, including faithful `M_kuppers` baseline):** Compared with `M1` and `M_iso`, `M6` lowers ID `2D-ECE` on all four detectors; however, adding the faithful **Küppers et al. (CVPRW 2020) `M_kuppers`** baseline (`[logit(s), cx, cy, w, h]`) reveals an important trade-off — on **ID `2D-ECE`**, `M_kuppers` matches or beats `M6` on all three YOLO detectors (`YOLO-World-S`: `0.0221` vs. `0.0223`; `YOLO-World-L`: `0.0202` vs. `0.0319`; `YOLO11s`: `0.0194` vs. `0.0219`) and beats `M3` on 3/4 detectors (`L`, `GDINO`, `YOLO11s`), while `M6` beats `M_kuppers` on Transformer `Grounding DINO-T` (`0.0036` vs. `0.0075`). Across the full `M1–M6 + M_kuppers` ladder, `M6` still achieves the **lowest ID `NLL`**, **highest ID `Ranking-AUROC`**, and **highest shifted `Ranking-AUROC`** on **4/4 detectors** (dominating `M_kuppers` sharply on every detector, e.g., `YOLO-World-L` Shift `AUROC 0.8217 → 0.8598`, Shift `NLL 0.5199 → 0.4652`, confirmed across all `5/5` split seeds). On **ID global `D-ECE`**, `M1`, `M_iso`, or `M_kuppers` matches or beats `M6` on **4/4 detectors** (`M_kuppers`: `S 0.0032`, `L 0.0082`, `GDINO 0.0023`); on **shifted `NLL`**, `M6` is lowest on `YOLO-World-L` (`0.4652`) and `Grounding DINO-T` (`0.0784`), while class-wise `M2` is lower on `YOLO-World-S` (`0.3908` vs. `0.3966`) and `YOLO11s` (`0.3049` vs. `0.3075`), and `M1`/`M_iso` have lower mean shifted `D-ECE` on 3/4 detectors (`YOLO-World-S/L`, `YOLO11s`).
- **Answer to RQ3 (Explicit FNR ↔ FPPI trade-off, conditional vs. unconditional):**
  - `C0` (90% retention coverage on `M6` scores) achieves the lowest post-proposal `FNR` (`0.0002–0.0145` on ID Clear and Night; `0.0000–0.0166` across all 20 cells) and the **lowest unconditional total missed-object rate** across all four detectors, only by inflating `FPPI` sharply (e.g., `YOLO-World-S` Night: `17.84` vs `C2` `6.66`; `Grounding DINO-T`: degenerate `tau = 0.000`, `FPPI = 254.44`).
  - At `C2`'s ID Clear post-proposal `FNR` of `0.093–0.101` (vs. `C1`'s `0.092–0.105`), `C2 (M6)` cuts false alarms inside every detector vs. raw `C1` (e.g., `YOLO-World-L` `FPPI 7.12 → 4.98`, `Grounding DINO-T` `56.59 → 29.14`).
  - On **Night**, unadapted `C1/C2` miss `0.10` (`0.1555–0.1957`). Transductive `C3 (QW-CRC)` lowers thresholds conservatively and pushes Night **post-proposal conditional `FNR`** down to `0.0624–0.0790` (all 95% CIs `< 0.10`), **at the cost of `1.6×–2.4×` higher `FPPI`**, while the **unconditional total missed-object rate** (image-averaged, box-unweighted; `outputs/paper/paper_tables.md` Table 3b) remains dominated by the proposal recall ceiling: Night `Uncond. FNR (C0 / C1 / C2 / C3 / C4)` is `0.5583 / 0.6402 / 0.6373 / 0.5827 / 0.6468` (`YOLO-World-S`), `0.5122 / 0.5791 / 0.5958 / 0.5428 / 0.6012` (`YOLO-World-L`), `0.1668 / 0.2935 / 0.2981 / 0.2205 / 0.3238` (`Grounding DINO-T`), and `0.5498 / 0.6269 / 0.6285 / 0.5758 / 0.6383` (`YOLO11s`). On `Fog/Snow`, `C3` point estimates sit slightly above `0.10` on `YOLO-World-S` (`0.1061 [0.0955, 0.1177]`), `YOLO-World-L` (`0.1050 [0.0945, 0.1160]`), and `YOLO11s` (`0.1019 [0.0907, 0.1145]`) — we do **not** claim an exact distribution-free guarantee under shift.
  - `C4` (Mondrian per-class CRC, per-class thresholds persisted in `summary.json`) yields higher `FPPI` than global `C2` in all 20 detector–domain cells (mean `15.55` vs. `11.23`) and higher conditional `FNR` on average (mean `0.1227` vs. `0.1163`; higher in 16/20 cells, slightly lower in 4 shifted cells).
- **Measured Local Latency (RTX 4060 Laptop GPU, `1280×720`, `scripts/bench_latency.py`):**
  - `yolo-world-l` (`mean_boxes=23.5`): `quality=5.489 ms` + `m6_cal=0.097 ms` + `gate=0.0017 ms` = **`5.588 ms/image`**.
  - `grounding-dino-t` (`mean_boxes=300.0`): `quality=6.241 ms` + `m6_cal=0.156 ms` + `gate=0.0025 ms` = **`6.399 ms/image`**.
  - *(Measured on synthetic `1280×720` frame tensors with real cached box features; excludes offline transductive `C3` batch fitting.)*
- **Additional Honest Limitations:** (1) `C3` is **transductive** (needs a batch of unlabeled target-domain quality features); (2) `DAWN` safety-critical annotations contain **`pedestrian` only** (zero `rider`/`traffic light`/`traffic sign` GT) and exhibit strong cross-dataset base-rate/resolution shift (`M0 → M1 / M6` increases `2D-ECE` on `DAWN` `pedestrian`); (3) primary tables report `seed = 42` while 5-seed stability (`[42, 0, 1, 2, 3]`) verifies split robustness; splits are `image-disjoint + scene_key-disjoint` rather than full video-sequence grouping, so intra-video correlation may affect bootstrap CIs (which also exclude calibrator training variance); (4) `Grounding DINO-T` `pre_cap=1200` + `max_det=300` affects candidate density; (5) `prompt_score_std` records `0` when an alternate prompt misses a box and scales with score magnitude; (6) `scale_bucket` uses COCO absolute pixel-area thresholds, so `DAWN` (widths `254–2667`, heights `161–1950`) differs in scale distribution from `BDD100K` (`1280×720`).

## References

1. Guo et al., *On Calibration of Modern Neural Networks*, ICML 2017.
2. Ovadia et al., *Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift*, NeurIPS 2019.
3. Küppers et al., *Multivariate Confidence Calibration for Object Detection*, CVPR 2020 Workshops.
4. Tibshirani et al., *Conformal Prediction Under Covariate Shift*, NeurIPS 2019.
5. Angelopoulos et al., *Conformal Risk Control*, ICLR 2024.
6. Andéol et al., *Confident Object Detection via Conformal Prediction and Conformal Risk Control: an Application to Railway Signaling*, COPA 2023 (PMLR Vol. 204).
7. Cheng et al., *YOLO-World: Real-Time Open-Vocabulary Object Detection*, CVPR 2024.
8. Liu et al., *Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection*, ECCV 2024.
9. Yu et al., *BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning*, CVPR 2020.
10. Kenk & Hassaballah, *DAWN: Vehicle Detection in Adverse Weather Nature Dataset*, arXiv:2008.05402, 2020.

## Reproducibility

```powershell
# Unit tests (17/17, including disjoint cal_fit/cal_crc, M_iso, M_kuppers, multi-seed splits, Mondrian CRC, unconditional FNR identity, paired bootstrap)
python -m unittest discover -s tests -v

# Local benchmark (disjoint cal_fit/cal_crc, 10-bin ECE, M0-M6 + M_iso + M_kuppers, C0-C4)
python scripts/run_benchmark.py --cache-dir caches/grounding-dino-t --output-dir outputs/grounding-dino-t
python scripts/run_benchmark.py --cache-dir caches/grounding-dino-t --output-dir outputs_safety/grounding-dino-t --safety-critical-only

# 5-seed disjoint split stability (mean ± sample std ddof=1)
python scripts/run_multiseed_stability.py --caches-dir caches --out-dir outputs/paper --seeds 42 0 1 2 3

# Aggregate 4-detector tables (MD + LaTeX, incl. Table 2c if multiseed_stability.json exists) and 4 figures
python scripts/aggregate_tables.py --outputs-dir outputs --safety-dir outputs_safety --out-dir outputs/paper

# Real-cache 3-stage M6 latency benchmark (RTX 4060 Laptop GPU)
python scripts/bench_latency.py --cache-dir caches/yolo-world-l --num-images 100
python scripts/bench_latency.py --cache-dir caches/grounding-dino-t --num-images 100
```

## License

MIT — see [LICENSE](LICENSE).
