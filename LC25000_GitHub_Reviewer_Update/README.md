# LC25000 Reviewer-Correction Evidence Package

## Project

This directory contains the organized technical evidence and reviewer-response material for the **LC25000 five-class histopathology image-classification study**. It is maintained to improve traceability between the reported methodology, executable implementation, saved experimental outputs, and reviewer comments.

This directory is an evidence and documentation package. The presence of a report or result file does not, by itself, establish that the corresponding method is implemented in the supplied source code.

## Scope

The package focuses on technical and empirical reviewer concerns:

1. Feature representation and dimensionality.
2. Feature-block standardization and preprocessing.
3. Dataset partitioning and duplicate-group leakage checks.
4. Repeated group-aware cross-validation.
5. Fusion ablation experiments.
6. Hyperparameter optimization, including BOHB where execution evidence is available.
7. Paired statistical comparisons and reproducibility.

## Repository structure

| Directory | Purpose |
|---|---|
| `dataset_audit/` | Dataset manifests, duplicate checks, split-integrity and prediction-alignment audits. |
| `evidence_index/` | Evidence-to-reviewer-comment mapping and verification status. |
| `figures/` | Experimental plots, confusion matrices, ROC curves and convergence figures. |
| `reports/` | Metrics, experiment summaries, statistical outputs, configuration and reproducibility reports. |
| `results/` | Saved predictions, model outputs and other measured experimental results. |
| `reviewer_response/` | Reviewer-response documents and correction-status records. |
| `source_code/` | Verified source code and notebooks corresponding to the reported methods. |
| `source_documents/` | Manuscript extracts, protocol documents and supporting technical references. |

## Latest evidence index

See [Recovered-Candidate Evaluation Evidence Index](evidence_index/RECOVERED_CANDIDATE_EVIDENCE_INDEX.md) for the 64×64 recovered-candidate evaluation, independently recalculated test metrics, class-wise results, prediction-alignment checks, duplicate audit and provenance limitations.

**Important:** The recovered hyperparameter configuration is not a verified BOHB incumbent. The associated results must not be presented as an exact reproduction of the original BOHB run.

## Methodology-to-implementation verification

The following items must be verified against executable source code and associated run artifacts before being described as fully implemented.

| Component | Verification requirement | Current evidence status |
|---|---|---|
| 3,200-dimensional standardized feature vector | Show the feature-block construction, concatenation order, final dimension check and downstream use. | Requires direct source-code verification. |
| 128-dimensional learned embedding | Identify the extraction layer and document the embedding's role separately from the 3,200-dimensional representation. | Embedding evidence exists; its relationship to the reported 3,200-dimensional vector must be made explicit. |
| Block-wise standardization | Provide the scaler implementation and demonstrate that each scaler is fitted on training data only. | Requires direct source-code verification. |
| Repeated group-aware cross-validation | Provide executable fold-generation code, group definitions, repeat/seed settings and fold-wise metrics. | Not established by the currently summarized evidence. |
| Fusion ablation | Provide comparable branch-only and fused experiments using the same split and evaluation protocol. | Results require source/configuration and protocol verification. |
| BOHB | Provide the actual run configuration, search history/logs and evaluated outputs. Historical report values must be identified separately from current-run evidence. | Historical reports are available; current-package BOHB execution is not established. |
| Statistical comparisons | Provide paired predictions, resampling/test code, group unit, random seed, p-values and confidence intervals. | Paired bootstrap and corrected permutation outputs are available; limitations of the grouping unit must be stated. |

## Dataset split and leakage limitations

The available audit records exact-SHA256 duplicate-group separation across the fixed train, validation and test partitions. This is an image-byte duplicate check. It does **not** establish patient-level or source-parent independence because patient/source-parent identifiers and complete augmentation lineage are not available in the current evidence summary.

Do not describe this audit as proof of patient-level independence.

## Experimental result reporting

Resolution-wise prediction files and recalculated metrics should be reported only with their corresponding resolution, split and model identity. The current 64×64, 128×128 and 224×224 comparison uses a fixed ordered test set of 3,743 images.

Historical BOHB reports use a separate 3,750-image test set. They must be labelled as historical, separate experiments and must not be directly ranked against the current 3,743-image results as though the test sets were identical.

GWO is an optimization method in the current comparison; the classifier should be identified as **GWO-tuned CatBoost**, not as a separate GWO classifier.

## Reproducibility and integrity

- Preserve original experiment outputs and source files.
- Do not replace missing evidence with placeholder files.
- Do not infer implementation from a figure, metric table or model checkpoint alone.
- Record the exact source file, configuration, split and output associated with each reported result.
- Keep historical and current-run experiments clearly separated.
- Document unresolved items rather than marking them as completed.

## Reviewer-response policy

A reviewer requirement is marked **Addressed** only when the repository contains sufficient, traceable implementation and execution evidence. Otherwise use **Partially addressed**, **Manual verification required**, or **Unresolved**, with a concise explanation.

## Update history

This directory is being organized to improve evidence traceability and methodology-to-code consistency. New files should be added with descriptive names and a commit message that identifies the evidence or implementation added.
