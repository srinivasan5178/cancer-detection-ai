# LC25000 Five-Class Classification — Reviewer Evidence Update

This package organizes the **existing experimental results and reviewer-response information**
for uploading to the GitHub repository `srinivasan5178/cancer-detection-ai`.

## Scope
This is a documentation/evidence organization package only. It does not modify, replace, or
provide new model-training code. The reported results below are transcribed from the
`Reviewer_1_Comments_and_Response_30Dec2026.docx` document supplied for this update.

## Project architecture reported in the reviewer document
- DenseNet201 global-average-pooling representation: 1,920 dimensions.
- EfficientNetV2L global-average-pooling representation: 1,280 dimensions.
- Concatenated representation: 3,200 dimensions (1,920 + 1,280).
- Learned fusion embedding: 128 dimensions.
- Reported model parameter count: 137,786,853.

The 3,200-D concatenation and 128-D learned embedding are distinct representations.
Do not describe the 128-D embedding as the 3,200-D concatenated vector.

## Dataset partition reported
| Partition | Images |
|---|---:|
| Training | 17,510 |
| Validation | 3,747 |
| Held-out test | 3,743 |
| Total | 25,000 |

The fixed split uses SHA-256 exact-duplicate grouping and random seed 42.
The reviewer document reports zero exact-hash overlap between partitions.
This verifies byte-identical duplicate separation only; patient-level and source-parent
independence are **not established**.

## Resolution comparison reported
| Resolution | CatBoost accuracy | CatBoost macro-F1 | CNN Softmax accuracy | CNN Softmax macro-F1 |
|---|---:|---:|---:|---:|
| 64×64 | 98.3436% | 98.3362% | 97.2215% | 97.2060% |
| 128×128 | 99.1718% | 99.1677% | 98.4504% | 98.4444% |
| 224×224 | 99.6794% | 99.6777% | 99.3054% | 99.3017% |

All three saved test-prediction files are reported to contain 3,743 rows with matching
test image paths and ground-truth labels.

## Reviewer status
- R1-1: Addressed — scope clarified. Architecture dimensions and actual fixed-split protocol
  are reported; repeated nested group-CV is not claimed.
- R1-2: Not yet addressed. Exact-duplicate separation is verified; patient/source independence
  remains unestablished.
- R1-3: Not yet addressed. The available feature-scaling ablation does not reproduce the
  historical feature-energy measurements or reported energy ratio.
- R1-4: Verification required. The three resolutions use the same split and test rows;
  a full preprocessing-code audit remains pending.
- R1-6: Addressed. Figures, prediction files, class-wise audit reports and confusion-matrix
  consistency checks are reported as completed.

## Important evidence-handling note
This package includes documentation and evidence indexes. It does not fabricate or recreate
the underlying CSVs, plots, manifests, model checkpoints, or raw prediction files. Place the
actual existing files listed in `reviewer_response/evidence_index/EXPECTED_EVIDENCE_FILES.md`
into their matching folders before claiming those files are present in GitHub.

## Repository guidance
Upload the folders in this package into the existing repository structure. Preserve the
existing `code/`, `.py`, `.ipynb`, model files and other implementation files unchanged.
