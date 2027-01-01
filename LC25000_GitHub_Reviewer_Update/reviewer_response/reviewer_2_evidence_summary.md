# Reviewer 2 — Evidence-Based Response and Correction Status

**Study:** Scale-Aware Late Feature Fusion of DenseNet201 and EfficientNetV2L for Five-Class Lung-Colon Cancer Histopathology Classification  
**Repository:** `srinivasan5178/cancer-detection-ai`  
**Branch reviewed:** `main`  
**Review basis:** Reviewer 2 comments supplied in `Reviwer2.docx`; repository evidence checked through 1 January 2027.

## Verification policy

Statuses below distinguish evidence that is present in the repository from claims that still require implementation, original run records, or manuscript changes. A metric or evidence index is not treated as proof that the corresponding method is implemented in executable source code.

## R2-1 — Dataset partitioning and potential source-image leakage

**Status: Partially addressed — source-parent independence unresolved.**

The repository documents a fixed partition of 25,000 images: 17,510 training, 3,747 validation and 3,743 testing. It reports zero exact SHA-256 hash overlap between partitions. This supports separation of byte-identical images under the audited split.

However, patient identifiers, original source-image identifiers and complete augmentation lineage are not established in the available repository evidence. Exact-hash separation does not detect every visually related or transformed derivative. The evidence therefore does not establish patient-level or source-parent independence.

**Response:** We have documented the exact-duplicate audit and clarified its scope. We cannot claim source-image-level independence without source-parent identifiers or a validated lineage map. The manuscript must explicitly acknowledge this limitation and avoid describing the results as independent-specimen validation.

**Remaining action:** Recover original-source/augmentation lineage if available; otherwise retain the limitation and qualify the generalization claim.

## R2-2 — Feature extraction and cross-validation procedure

**Status: Partially addressed — executable fold-wise procedure not verified.**

The repository evidence index documents a 3,200-dimensional fused feature representation and a 128-dimensional learned embedding. The recovered-candidate report identifies the feature layer as `fusion_concat_3200`, the feature dimension as 3,200 and the embedding dimension as 128. It also records that a saved fusion model was reused and the backbones were not retrained for that recovered-candidate evaluation.

The repository README explicitly states that direct source-code verification is still required for the concatenation, scaler fitting and downstream use. It also states that repeated group-aware cross-validation and fold-wise CNN feature extraction are not established by the currently summarized evidence.

**Response:** The current verified evidence supports a fixed-split evaluation using a reused fusion checkpoint. It does not establish that CNN features were independently extracted for each of the 15 fold-seed observations. We will distinguish fixed-split checkpoint evaluation from the manuscript's repeated cross-validation description.

**Remaining action:** Provide executable source showing fold generation, feature extraction, preprocessing and training-fold-only scaler fitting, or revise the protocol description to match the actual fixed-split experiment.

## R2-3 — Statistical validity of repeated cross-validation

**Status: Partially addressed — dependence correction and original 15-observation analysis not fully verified.**

The repository README notes that paired bootstrap and corrected permutation outputs are available, but also says that the grouping unit and limitations must be stated. The evidence currently reviewed does not establish a complete executable analysis that accounts for overlap among the repeated cross-validation training partitions.

**Response:** We agree that the 15 fold-seed observations should not automatically be treated as independent samples. The statistical interpretation will be restricted to the observed experimental protocol unless a dependence-aware analysis can be reproduced from the original fold-level outputs. Any confidence intervals and significance tests must identify their resampling unit and assumptions.

**Remaining action:** Upload or identify the fold-level paired results and the exact statistical analysis code; report the dependence-aware procedure, resampling unit, confidence intervals and corrected p-values. Do not claim independent generalization evidence from naive 15-observation tests.

## R2-4 — Consistency of reported backbone performance

**Status: Unresolved — result provenance and protocol reconciliation required.**

The repository evidence reviewed does not provide a verified mapping that reconciles the approximately 99.30%, 95.81% and 93.40% DenseNet201 results to their feature configurations, classifier heads, normalization procedures, splits and evaluation protocols.

**Response:** We will not combine these values or select one without traceable experiment provenance. The final manuscript should retain only results that can be tied to a specific controlled configuration and evaluation partition. Preliminary or unreproducible values should be identified as excluded rather than presented as directly comparable results.

**Remaining action:** Add a result-reconciliation table linking every retained DenseNet201 value to its run, feature configuration, classifier, preprocessing and split. Remove or clearly label values whose provenance cannot be recovered.

## R2-5 — Justification of scale-aware feature standardization

**Status: Partially addressed — implementation and historical energy calculation require verification.**

The repository identifies backbone-wise standardization as a methodological component and records that the 3,200-dimensional representation and 128-dimensional embedding are distinct. However, the README says the scaler implementation and training-only fitting still require direct source-code verification.

The repository's experimental limitations record also states that the historical feature-energy measurements and reported ratio have not been independently reproduced. Therefore, the manuscript's approximately 22.98:1 value is not independently confirmed by the current repository evidence.

**Response:** We will describe the standardization procedure only to the extent supported by the actual implementation. The manuscript must specify the statistics, feature axis, variance handling and training-fold fitting procedure. Feature energy will be described as a scale diagnostic, not as a direct measure of discriminative contribution.

**Remaining action:** Provide the exact scaler code and a reproducible energy calculation, including the feature tensor, aggregation axis, formula, epsilon/zero-variance handling and resulting ratio. Compare standardization with the relevant alternative scaling methods under the same split.

## R2-6 — Novelty and distinction from conventional feature fusion

**Status: Manuscript revision required — not established by repository artifacts alone.**

The repository documents the DenseNet201 and EfficientNetV2L feature dimensions and the scale-aware fusion motivation. It does not, by itself, establish a new backbone architecture or prove novelty over existing heterogeneous feature-fusion methods.

**Response:** The contribution should not be framed as introducing the two established CNN backbones or simple concatenation as a new architecture. The defensible contribution is the quantitative investigation of feature-scale imbalance, backbone-wise feature regulation and controlled evaluation of fusion configurations, subject to the implementation and ablation evidence being verified.

**Remaining action:** Add a comparison with relevant heterogeneous feature-fusion approaches and clearly distinguish the diagnostic/experimental contribution from conventional concatenation and normalization.

## R2-7 — GWO and BOHB optimization experiments

**Status: Partially addressed — BOHB incumbent and optimization protocol unresolved.**

The repository contains a recovered-candidate evaluation report. It explicitly records:
- The recovered configuration is not a verified BOHB incumbent.
- BOHB retuning was not performed.
- The original BOHB optimization budget was not recovered.
- The neural head was trained for a fixed three epochs.
- The backbones were reused rather than retrained.
- The evaluation is not an exact reproduction of the original BOHB run.

The report records a fixed split of 17,510 training, 3,747 validation and 3,743 test images. It does not establish the original BOHB resource allocation, search history or stopping procedure. The available repository evidence also does not provide a complete GWO population/iteration/budget record.

**Response:** The recovered-candidate results will be labelled separately and will not be represented as verified BOHB results. No statistical superiority of GWO over BOHB will be claimed. The held-out test set must not be used for hyperparameter selection.

**Remaining action:** Recover the original GWO and BOHB configurations, search logs, objectives, search-space boundaries, resource budgets and stopping criteria. If they cannot be recovered, explicitly identify these protocol details as unavailable and avoid claims of exact reproduction.

## R2-8 — Input resolution and preservation of histopathological information

**Status: Partially addressed — comparative result records exist; preprocessing audit remains pending.**

The Reviewer 1 evidence summary in the repository reports 64×64, 128×128 and 224×224 runs on the same fixed partition, with 3,743 test observations and matching test paths and labels.

Reported test results in that summary are:

| Resolution | CatBoost accuracy | CatBoost macro-F1 | Softmax accuracy | Softmax macro-F1 |
|---|---:|---:|---:|---:|
| 64×64 | 98.3436% | 98.3362% | 97.2215% | 97.2060% |
| 128×128 | 99.1718% | 99.1677% | 98.4504% | 98.4444% |
| 224×224 | 99.6794% | 99.6777% | 99.3054% | 99.3017% |

The same evidence summary notes that a complete preprocessing-code audit remains pending. These reported values should be tied to their specific run and model configuration and should not be confused with the separate recovered-candidate evaluation.

**Response:** The higher-resolution comparison provides evidence that the reported results are not restricted to 64×64 inputs. It does not, by itself, establish preservation of all fine-grained histopathological information or prove that the preprocessing pipelines are identical in every implementation detail.

**Remaining action:** Verify resizing/interpolation and normalization code for each resolution, identify the checkpoint and split for every result, and discuss the remaining limitations of image downsampling.

## R2-9 — Class-wise performance and diagnostic interpretation

**Status: Partially addressed — one recovered-candidate class-wise report is documented.**

The recovered-candidate evidence index reports CatBoost-on-128-D-embedding class-wise precision, recall and F1:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| colon_aca | 0.996032 | 0.990789 | 0.993404 | 760 |
| colon_n | 0.992021 | 0.995995 | 0.994004 | 749 |
| lung_aca | 0.973154 | 0.978408 | 0.975774 | 741 |
| lung_n | 0.998658 | 0.995984 | 0.997319 | 747 |
| lung_scc | 0.978523 | 0.977212 | 0.977867 | 746 |

These values belong to the recovered-candidate 64×64 fixed-split evaluation and must not be silently substituted for the manuscript's repeated cross-validation results. The reviewed evidence does not establish a complete set of class-wise sensitivity, specificity, precision and F1 values for every final model/configuration, nor does it provide a fully verified confusion-matrix mapping for all stated evaluation partitions.

**Response:** We will identify the evaluation partition and classifier for every class-wise table and confusion matrix. Macro-AUROC will not be described as equivalent to threshold-specific diagnostic accuracy. Misclassification between lung adenocarcinoma and lung squamous cell carcinoma should be discussed only using the corresponding verified confusion matrix and class-wise results.

**Remaining action:** Add the five-class confusion matrices and complete per-class precision, sensitivity/recall, specificity and F1 for each final model on the explicitly identified partition. Recompute the tables from aligned predictions.

## R2-10 — Reproducibility and implementation details

**Status: Partially addressed — several details documented; complete implementation record not verified.**

The repository documents the class mapping, 64×64 recovered-candidate input resolution, 3,200-dimensional fusion layer, 128-dimensional embedding, fixed split counts and recovered candidate hyperparameters. The repository README nevertheless states that source-code verification is still required for feature construction, block-wise standardization and repeated cross-validation. The recovered-candidate report explicitly states that the original BOHB budget and incumbent are not verified.

**Response:** We will report exact implementation details only where the source, configuration or run artifact supports them. Missing augmentation ranges, probabilities, backbone freezing/fine-tuning settings and optimization details will be identified as unavailable rather than inferred.

**Remaining action:** Provide a reproducibility manifest containing pretrained weight source/checksum, library versions, image preprocessing, model architecture, classifier configuration, training settings, random seeds, hardware, augmentation settings and optimization records. Link each item to the relevant executable source and run output.

## R2-11 — Computational complexity and practical feasibility

**Status: Unresolved — quantitative runtime and memory evidence not found in the reviewed repository files.**

The current evidence index documents the 3,200-dimensional fusion representation and 128-dimensional embedding. The Reviewer 1 evidence summary records a manuscript-reported parameter count of 137,786,853, but the reviewed repository files do not provide an independently reproducible parameter-count calculation or measured inference-time and memory profile.

**Response:** We will distinguish the cost of running both CNN feature extractors from the cost of training and applying the downstream classifier. We will not invent latency, throughput or memory values.

**Remaining action:** Measure and report parameter count, model/checkpoint size, peak inference memory, feature extraction latency for each backbone and both backbones together, downstream classifier inference latency, hardware, batch size, warm-up and timing methodology. Report repeated measurements and their summary statistics.

## R2-12 — Funding and manuscript consistency

**Status: Manual manuscript verification required.**

The GitHub evidence package does not establish the correct grant number or whether funding was received. The manuscript placeholder “Grant Number: TBD” cannot be resolved from the reviewed repository evidence. The repository also does not contain a complete verified cross-check of abstract, tables, figures and supplementary material.

**Response:** The funding placeholder must be replaced only with a confirmed grant number or removed if no grant number applies. Performance values and evaluation protocols must be reconciled across the abstract, main text, tables, figures and supplementary material.

**Remaining action:** Confirm funding details with the authors and complete a manuscript-wide numerical/protocol consistency audit.

## Overall status

| Reviewer comment | Status |
|---|---|
| R2-1 | Partially addressed |
| R2-2 | Partially addressed |
| R2-3 | Partially addressed |
| R2-4 | Unresolved |
| R2-5 | Partially addressed |
| R2-6 | Manuscript revision required |
| R2-7 | Partially addressed |
| R2-8 | Partially addressed |
| R2-9 | Partially addressed |
| R2-10 | Partially addressed |
| R2-11 | Unresolved |
| R2-12 | Manual manuscript verification required |

## Final verification note

This response is an evidence-based working draft prepared from the current GitHub repository state. It is not a claim that all Reviewer 2 corrections have been completed. In particular, source-parent independence, repeated-CV implementation and dependence-aware statistics, historical feature-energy reproduction, verified BOHB/GWO execution records, complete class-wise outputs, implementation provenance and computational profiling remain open or require additional evidence. Update each status only after the corresponding source and run artifacts have been checked.
