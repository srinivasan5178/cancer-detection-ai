# Reviewer Corrections – LC25000

This directory contains the corrected research code, audit reports,
revised manuscript, and reviewer response documents.


# LC25000 Five-Class Histopathology Image Classification Using Deep Feature Fusion

## 1. Project Overview

This repository contains the implementation and research documentation for a five-class histopathology image-classification study using the LC25000 dataset.

The study investigates deep feature extraction and feature fusion using DenseNet201 and EfficientNetV2L, followed by classification using Softmax and CatBoost.

The research emphasizes group-aware dataset partitioning, reproducible evaluation, checkpoint integrity, and transparent reporting of experimental limitations.

## 2. Research Objectives

- Develop a five-class histopathology image-classification framework.
- Extract complementary image features using DenseNet201 and EfficientNetV2L.
- Investigate feature fusion through a learned low-dimensional representation.
- Compare standalone and fusion-based classification approaches.
- Evaluate classification performance using independent group-aware data partitions.
- Audit prediction reproducibility and model checkpoint integrity.

## 3. Dataset Description

**Dataset:** LC25000

**Total images:** 25,000

**Number of classes:** 5

| Class | Images |
|---|---:|
| colon_aca | 5,000 |
| colon_n | 5,000 |
| lung_aca | 5,000 |
| lung_n | 5,000 |
| lung_scc | 5,000 |
| **Total** | **25,000** |

The dataset contains previously augmented image derivatives. The current pipeline does not apply additional offline augmentation.

### Group-aware data partition

| Partition | Images | Groups |
|---|---:|---:|
| Training | 17,212 | 866 |
| Validation | 3,926 | 190 |
| Testing | 3,862 | 190 |
| **Total** | **25,000** | **1,246** |

The group-aware split assigns each identified group to only one partition. Cross-partition group overlap was not detected.

**Important:** These group identifiers are not verified patient or specimen identifiers. Patient-level independence is therefore not established.

## 4. Proposed Model Architecture

The feature extraction and fusion framework consists of:

### DenseNet201
- Global pooled feature dimension: 1,920.

### EfficientNetV2L
- Global pooled feature dimension: 1,280.

### Feature Fusion
- Concatenated feature representation: 3,200 dimensions.
- Learned fusion embedding: 128 dimensions.

### Classification approaches
1. Fusion Softmax classifier.
2. CatBoost classifier using the 128-dimensional fusion embedding.

## 5. Experimental Results

Current group-aware holdout test results:

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| DenseNet201 | 93.79% | 93.66% |
| EfficientNetV2L | 95.70% | 95.63% |
| Fusion Softmax | 95.47% | 95.42% |
| Fusion + CatBoost | 96.09% | 96.04% |

CatBoost achieved the highest observed accuracy and macro-F1 in this evaluation. Statistical superiority over the other models has not been established.

These results should be interpreted as dataset-level experimental findings, not clinical diagnostic performance.

## 6. Reproducibility and Audit

The final end-to-end audit evaluated existing checkpoints without retraining.

The audit verified:

- Test-generator reconstruction.
- Model output dimensions.
- Softmax probability reconstruction.
- Saved prediction consistency.
- Fusion embedding extraction.
- CatBoost probability reconstruction.
- Checkpoint integrity.
- Reproducibility of saved outputs.

The reported audit result was 10/10 checks passed.

### Checkpoint SHA-256

Fusion model:

`5b3a795483f7382aae66b73cf4e1c84d153a5264c600471cdabc3965da5aa2e9`

CatBoost model:

`6f9bb8703719de2ccebc1eee5b58fefeb7275b251a2de3fd11b437ca7dbfddea`

## 7. Repository Structure

```text
cancer-detection-ai/
│
├── reviewer_corrections_final/
│   ├── code/
│   │   ├── LC25000_Final_Reviewer_Corrected_Complete_Code.ipynb
│   │   └── LC25000_Final_Reviewer_Corrected_Complete_Code.py
│   │
│   ├── reports/
│   │   └── LC25000_STEP6_Final_End_to_End_Audit_Report.docx
│   │
│   ├── manuscript/
│   │   ├── Final_Paper_Reviewer_Revisions_Highlighted.docx
│   │   └── Point_by_Point_Response_to_Reviewers_With_Line_Numbers.docx
│   │
│   └── README.md
│
└── README.md
```

This is the intended organization; the actual repository structure should be checked before files are moved or uploaded.

## 8. Execution Instructions

The corrected notebook defaults to audit mode:

```python
RUN_MODE = "AUDIT_EXISTING"
ALLOW_FRESH_TRAINING = False
```

This mode is intended to reuse existing checkpoints and avoid accidental retraining.

Fresh training requires explicit changes:

```python
RUN_MODE = "FULL_TRAIN"
ALLOW_FRESH_TRAINING = True
```

Do not enable fresh training unless the required datasets, pretrained weights, computational resources, and output paths have been checked.

## 9. Software Environment

The recorded environment includes:

- Python 3.13.18
- TensorFlow 2.22.0
- scikit-learn 1.6.1
- CatBoost 1.2.10

Hardware details and pretrained-weight identifiers remain subject to final verification.

## 10. Research Limitations

- Patient-level independence has not been established.
- External dataset validation has not been performed.
- Clinical validation has not been performed.
- The 64 × 64 input resolution has not been established as optimal through a resolution ablation.
- Statistical superiority of CatBoost has not been established.
- Historical optimization results are not interchangeable with the current group-aware holdout results.

The framework is a research prototype and is not intended for clinical diagnosis.

## 11. Research Documentation

The `reviewer_corrections_final/` directory contains:

- Corrected implementation.
- End-to-end checkpoint audit report.
- Revised research manuscript.
- Point-by-point reviewer response.

## 12. Citation

If you use this implementation or its results, cite the corresponding research manuscript after its final publication details are available.

## 13. Disclaimer

This repository is intended for academic research and experimental evaluation. It does not provide a validated medical diagnostic system.
