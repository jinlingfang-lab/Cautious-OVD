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

All models are evaluated on **scene-disjoint splits** (`assert_disjoint_splits`). Critically, `cal_clean` (`N=2,000`) is **further split by scene into two strictly disjoint halves** (`split_calibration_rows`, zero `image_id` or `scene_key` overlap):
- **`cal_fit` (`1,000` images):** fits calibrators `M1–M6` and `M_iso`.
- **`cal_crc` (`1,000` images):** fits conformal thresholds `C0–C4` and `C3` source quality statistics.

| Split | Source | Images | GT Boxes | Role |
| --- | --- | ---: | ---: | --- |
| `cal_clean` (`cal_fit` / `cal_crc`) | BDD100K `train` (`clear + daytime`) | 1,000 / 1,000 | 38,703 total | Disjoint calibrator fit / CRC threshold fit |
| `test_id_clear_day` | BDD100K `val` (`clear + daytime`) | 1,764 | 34,105 | In-distribution benchmark |
| `test_shift_night` | BDD100K `val` (`night`) | 3,929 | 64,951 | Real low-light / glare shift |
| `test_shift_rain` | BDD100K `val` (`rainy`) | 452 | 8,443 | Real precipitation shift |
| `test_shift_fog_snow` | BDD100K `val` (`foggy` / `snowy`) | 502 | 9,848 | Real visibility degradation |
| `all_dawn` | DAWN (`fog`: 300, `rain`: 200, `sand`: 323, `snow`: 204) | 1,027 | 7,845 | Cross-dataset extreme weather (`pedestrian` only for safety subset) |

### Matrix

- **Detectors (4 architectures × 6 splits = 24 offline caches):** `YOLO-World v2-S`, `YOLO-World v2-L` (CNN OVD), `Grounding DINO Swin-T` (Transformer OVD, `positive_map` token-span decoding padded to 256 logits + `batched_nms(0.70, max_det=300)`), and closed-set anchor `YOLO11s`.
- **Calibrators (`M0–M6 + M_iso`):** `M0` raw; `M1` global Platt; `M_iso` pure-NumPy PAVA 1D isotonic regression; `M2` class-wise Platt; `M3` scale-aware (`logit + log(norm_area) + log(aspect) + center_dist`); `M4` `M3` + `z`-clipped (`[-3, 3]`) 7D quality features; `M5` `M4` + multi-prompt consistency (`prompt_score_std`, `prompt_iou_agree`); `M6` `M5` + per-class intercepts.
- **Metrics:** Equal **`10`-bin** `D-ECE` and `2D-ECE` (`10 conf × 3 scale`), `NLL`, paired image-level bootstrap `ΔNLL (M6−M1)`, and **`Ranking-AUROC`** (TP-vs-FP discrimination, invariant to strictly monotonic 1D scaling such as `M0 → M1`).
- **Controllers (`C0–C4`, `α = 0.10` post-proposal conditional FNR among matched GT):**
  - `C0`: Fixed 90% retention-coverage threshold **on `M6`-calibrated scores** (conservative heuristic operating point)
  - `C1`: Split CRC on raw scores
  - `C2`: Split CRC on `M6` calibrated scores
  - `C3`: **Transductive** Quality-Weighted CRC (`QW-CRC`, batch-level unlabeled target quality density-ratio weights clipped to `[0.1, 10.0]`)
  - `C4`: Class-conditional Mondrian Split CRC on `M6` scores

## Main Results (Post-Audit Disjoint Split)

### 1. Calibration Summary (Equal 10-bin ECE, Table 1 Highlight)

| Detector | Domain | mAP@50 | M0 (D-ECE / 2D-ECE / AUROC) | M1 (D-ECE / 2D-ECE / AUROC) | M_iso (D-ECE / 2D-ECE / NLL) | M6 (D-ECE / 2D-ECE / NLL / AUROC) |
| --- | --- | ---: | :---: | :---: | :---: | :---: |
| YOLO-World-S | ID Clear | 0.2577 | 0.2132 / 0.2132 / 0.8550 | 0.0039 / 0.0494 / 0.8550 | 0.0088 / 0.0476 / 0.4328 | 0.0109 / **0.0223** / **0.3773** / **0.8915** |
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

**Paired image-level bootstrap `ΔNLL (M6 − M1)` on ID Clear (negative favors `M6`):** `YOLO-World-S`: `-0.0577 [-0.0608, -0.0546]`; `YOLO-World-L`: `-0.0891 [-0.0936, -0.0847]`; `Grounding DINO-T`: `-0.0292 [-0.0303, -0.0283]`; `YOLO11s`: `-0.0345 [-0.0371, -0.0320]`. All four CIs are strictly negative on ID Clear and Night.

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

## Key Answers & Honest Limitations

- **Answer to RQ1 (Global `D-ECE` hides scale bias):** Even under equal `10`-bin evaluation, `M1` leaves substantial `2D-ECE` relative to global `D-ECE` on ID Clear (`YOLO-World-S`: `0.0039` vs. `0.0494`; `YOLO-World-L`: `0.0083` vs. `0.0449`; `YOLO11s`: `0.0081` vs. `0.0413`; `Grounding DINO-T`: `0.0023` vs. `0.0093`). Raw overconfidence is largest in CNN OVDs (`0.2132–0.3101`) vs. closed-set `YOLO11s` (`0.0927`) and Transformer `Grounding DINO-T` (`0.0629`).
- **Answer to RQ2 (Nuanced win, not universal):** On **ID Clear**, `M6` achieves the best `2D-ECE`, `NLL`, and `Ranking-AUROC` on all four detectors (all paired `ΔNLL` CIs strictly negative), beating both `M1` and `M_iso`. On **global `D-ECE` (ID)** and **mean shifted `D-ECE`**, simple `M1` or `M_iso` already matches or beats `M6` on 3/4 detectors (`YOLO-World-S/L`, `YOLO11s`), while `M6` consistently achieves the lowest shifted `NLL` and highest shifted `Ranking-AUROC`.
- **Answer to RQ3 (Explicit FNR ↔ FPPI trade-off):**
  - `C0` (90% retention coverage on `M6` scores) achieves the lowest `FNR` (`0.0002–0.0145`) only by inflating `FPPI` sharply (e.g., `YOLO-World-S` Night: `17.84` vs `C2` `6.66`; `Grounding DINO-T`: degenerate `tau = 0.000`, `FPPI = 254.44`).
  - At matched `FNR ≈ 0.093–0.101` on ID Clear, `C2 (M6)` cuts false alarms inside every detector vs. raw `C1` (e.g., `YOLO-World-L` `FPPI 7.12 → 4.98`, `Grounding DINO-T` `56.59 → 29.14`).
  - On **Night**, unadapted `C1/C2` miss the `0.10` budget (`0.1555–0.1957`). Transductive `C3 (QW-CRC)` lowers thresholds conservatively and pushes Night post-proposal `FNR` down to `0.0624–0.0790` (all 95% CIs `< 0.10`), **at the cost of `1.6×–2.4×` higher `FPPI`** (`YOLO-World-L`: `3.72 → 6.17`, `YOLO-World-S`: `6.66 → 12.32`, `YOLO11s`: `9.02 → 18.69`, `Grounding DINO-T`: `26.12 → 62.05`). On `Fog/Snow`, `C3` point estimates sit slightly above `0.10` on `YOLO-World-S` (`0.1061 [0.0955, 0.1177]`), `YOLO-World-L` (`0.1050 [0.0945, 0.1160]`), and `YOLO11s` (`0.1019 [0.0907, 0.1145]`) — we do **not** claim an exact distribution-free guarantee under shift.
  - `C4` (Mondrian per-class CRC) keeps slightly higher overall `FNR` and `FPPI` than global `C2` due to rare classes pulling thresholds down.
- **Measured Local Latency (RTX 4060 Laptop GPU, `1280×720`, `scripts/bench_latency.py`):**
  - `yolo-world-l` (`mean_boxes=23.5`): `quality=5.489 ms` + `m6_cal=0.097 ms` + `gate=0.0017 ms` = **`5.588 ms/image`**.
  - `grounding-dino-t` (`mean_boxes=300.0`): `quality=6.241 ms` + `m6_cal=0.156 ms` + `gate=0.0025 ms` = **`6.399 ms/image`**.
  - *(Measured on synthetic `1280×720` frame tensors with real cached box features; excludes offline transductive `C3` batch fitting.)*
- **Additional Honest Limitations:** (1) `C3` is **transductive** (needs a batch of unlabeled target-domain quality features); (2) `DAWN` safety-critical annotations contain **`pedestrian` only** (zero `rider`/`traffic light`/`traffic sign` GT) and exhibit strong cross-dataset base-rate/resolution shift (`M1/M6` increase `2D-ECE` on `DAWN` `pedestrian`); (3) single calibration split seed (`seed = 42`), BDD100K/DAWN possible intra-video correlation affecting bootstrap CIs; (4) `Grounding DINO-T` `pre_cap=1200` + `max_det=300` affects candidate density; (5) `prompt_score_std` records `0` when an alternate prompt misses a box and scales with score magnitude; (6) `scale_bucket` uses COCO absolute pixel-area thresholds, so `DAWN` (`254×320..2667×1804`) differs in scale distribution from `BDD100K` (`1280×720`).

## Reproducibility

```powershell
# Unit tests (14/14, including disjoint cal_fit/cal_crc, M_iso, Mondrian CRC, paired bootstrap)
python -m unittest discover -s tests -v

# Local benchmark (disjoint cal_fit/cal_crc, 10-bin ECE, M0-M6 + M_iso, C0-C4)
python scripts/run_benchmark.py --cache-dir caches/grounding-dino-t --output-dir outputs/grounding-dino-t
python scripts/run_benchmark.py --cache-dir caches/grounding-dino-t --output-dir outputs_safety/grounding-dino-t --safety-critical-only

# Aggregate 4-detector tables (MD + LaTeX) and 4 figures
python scripts/aggregate_tables.py --outputs-dir outputs --safety-dir outputs_safety --out-dir outputs/paper

# Real-cache 3-stage M6 latency benchmark (RTX 4060 Laptop GPU)
python scripts/bench_latency.py --cache-dir caches/yolo-world-l --num-images 100
python scripts/bench_latency.py --cache-dir caches/grounding-dino-t --num-images 100
```

## License

MIT — see [LICENSE](LICENSE).
