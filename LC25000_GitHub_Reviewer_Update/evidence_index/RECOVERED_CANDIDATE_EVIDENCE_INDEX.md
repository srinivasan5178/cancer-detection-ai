# Recovered-Candidate Evaluation Evidence Index

**Experiment:** LC25000 five-class classification, 64×64 input  
**Evaluation type:** Recovered-candidate evaluation  
**Status:** Evaluation and prediction-integrity audit completed; artifact transfer to this repository remains pending unless individual files are linked below.

## Configuration provenance

The following configuration was recovered from a previous BOHB execution log:

| Parameter | Value |
|---|---:|
| CatBoost depth | 8 |
| Neural-head dropout rate | 0.4232078395739002 |
| CatBoost iterations | 277 |
| Neural-head learning rate | 0.0005520984318377108 |
| CatBoost learning rate | 0.1958894880429056 |
| Weight decay | 5.24403219925522e-06 |

**Provenance limitation:** This configuration is a recovered candidate, not a verified BOHB incumbent. The original BOHB optimization history and selected budget were not recovered. No BOHB retuning was performed. The neural head was trained for a fixed three epochs; therefore, this evaluation is not an exact reproduction of the original BOHB run.

## Data and feature protocol

- Dataset size: 25,000 images across five classes.
- Existing split preserved: 17,510 training, 3,747 validation and 3,743 test images.
- Input resolution: 64×64.
- Saved DenseNet201–EfficientNetV2L fusion model reused; backbones were not retrained.
- Feature extraction layer: `fusion_concat_3200`.
- Fused feature dimension: 3,200.
- Learned embedding dimension: 128.
- Class mapping:
  - `colon_aca`: 0
  - `colon_n`: 1
  - `lung_aca`: 2
  - `lung_n`: 3
  - `lung_scc`: 4

## Independently recalculated test metrics

| Metric | Neural-network Softmax | CatBoost on 128-D embedding |
|---|---:|---:|
| Accuracy | 0.983970 | 0.987710 |
| Macro precision | 0.983956 | 0.987678 |
| Macro recall | 0.983892 | 0.987677 |
| Macro-F1 | 0.983901 | 0.987674 |
| Weighted-F1 | 0.983966 | 0.987719 |

CatBoost accuracy improvement over Softmax: approximately 0.374 percentage points.

### CatBoost class-wise results

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| colon_aca | 0.996032 | 0.990789 | 0.993404 | 760 |
| colon_n | 0.992021 | 0.995995 | 0.994004 | 749 |
| lung_aca | 0.973154 | 0.978408 | 0.975774 | 741 |
| lung_n | 0.998658 | 0.995984 | 0.997319 | 747 |
| lung_scc | 0.978523 | 0.977212 | 0.977867 | 746 |

## Integrity audit

- Prediction rows aligned with the original test manifest: **passed**.
- True class order matched the original test manifest: **passed**.
- True label IDs matched the original test manifest: **passed**.
- Prediction class IDs and confidence ranges: **passed**.
- Exact SHA-256 overlap across train, validation and test: **zero**.
- Patient-level independence: **not verified**; patient/source identifiers and complete augmentation lineage are unavailable.

## Generated artifacts

The following files were generated under the Colab Drive directory `reviewer_response_output_technical_v2/`. They should be uploaded into the matching repository folders after confirming their contents and transfer integrity.

| Local artifact | Intended repository folder |
|---|---|
| `reports/recovered_candidate_evaluation_report.json` | `reports/` |
| `reports/recovered_candidate_final_evidence_audit.json` | `reports/` |
| `reports/recovered_candidate_independent_metrics.csv` | `reports/` |
| `reports/recovered_candidate_classwise_metrics.csv` | `reports/` |
| `reports/recovered_candidate_classification_reports.json` | `reports/` |
| `reports/recovered_candidate_verified_catboost_cm.csv` | `reports/` |
| `reports/recovered_candidate_verified_softmax_cm.csv` | `reports/` |
| `reports/recovered_candidate_aligned_test_predictions.csv` | `results/` |
| `predictions/recovered_candidate_test_predictions.csv` | `results/` |
| `models/recovered_candidate_neural_head.keras` | `results/models/` |
| `models/recovered_candidate_catboost.cbm` | `results/models/` |

Large binary model files and the feature cache should be added only if repository storage and Git LFS policies permit. Do not commit the 3,200-D feature cache by default; it can be regenerated from the saved fusion model and original split manifest.

## Reviewer-response interpretation

This evidence supports a reproducible evaluation of the recovered candidate on the stated fixed split. It does **not** verify BOHB incumbent selection, reproduce the original BOHB optimization run, establish patient-level independence, or reproduce the manuscript's separate repeated five-fold, three-seed experiment. Keep these limitations explicit in reviewer responses and the manuscript.
