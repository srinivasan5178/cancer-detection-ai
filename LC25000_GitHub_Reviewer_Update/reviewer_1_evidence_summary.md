# Reviewer 1 — Evidence and response summary

Source: `Reviewer_1_Comments_and_Response_30Dec2026.docx`, supplied by the user.

## R1-1 — Feature dimensions and implementation/validation methodology
The reviewer document describes DenseNet201 GAP output of 1,920 dimensions and EfficientNetV2L
GAP output of 1,280 dimensions. Their concatenation is 3,200 dimensions, subsequently transformed
into a learned 128-dimensional embedding. The reported parameter count is 137,786,853.
Experiments are reported at 64×64, 128×128 and 224×224 with a fixed SHA-256-grouped
train/validation/test partition. The document explicitly says repeated nested group CV and
fold-wise CNN feature extraction are not implemented/claimed. Status: **Addressed — scope clarified**.

## R1-2 — Source-image/patient-level independence
The fixed manifest is reported to contain 25,000 images: 17,510 training, 3,747 validation,
3,743 testing. Unique SHA-256 groups are reported as 16,603, 3,559 and 3,558 respectively
(23,720 overall). Recomputed hashes reportedly show zero exact-hash overlap between partitions.
This establishes byte-identical duplicate separation only. Patient/source-parent independence
is not established. Status: **Not yet addressed**.

## R1-3 — Historical feature-energy measurements
The available scaling ablation covers raw, Z-score, Min-Max and L2 configurations, but the
reviewer document says it evaluates the 128-dimensional learned embedding and does not reproduce
the original historical feature-energy measurements or energy ratio. The original measurement
definition, source data and calculation procedure were not recovered. Status: **Not yet addressed**.

Reported feature-scaling accuracy values (validation/test):
- 64×64: Raw 98.45%/98.34%; Z-score 98.45%/98.34%; Min-Max 98.45%/98.34%; L2 98.13%/98.40%.
- 128×128: Raw 99.41%/99.17%; Z-score 99.41%/99.17%; Min-Max 99.41%/99.17%; L2 99.33%/99.20%.
- 224×224: Raw 99.73%/99.68%; Z-score 99.73%/99.68%; Min-Max 99.73%/99.68%; L2 99.65%/99.68%.

## R1-4 — Controlled resolution comparison
The document reports the same partition sizes, seed 42, batch size 8 and 3 training epochs
for all three resolutions. Test prediction files reportedly contain 3,743 observations each,
with identical test paths and labels. The document notes that a full preprocessing-code audit
remains pending. Status: **Verification required**.

Reported results:
- 64×64: CatBoost accuracy 98.3436%, macro-F1 98.3362%; Softmax accuracy 97.2215%, macro-F1 97.2060%.
- 128×128: CatBoost accuracy 99.1718%, macro-F1 99.1677%; Softmax accuracy 98.4504%, macro-F1 98.4444%.
- 224×224: CatBoost accuracy 99.6794%, macro-F1 99.6777%; Softmax accuracy 99.3054%, macro-F1 99.3017%.

## R1-6 — Figures and class-wise evaluation evidence
The document reports confusion matrices, training/validation accuracy and loss curves,
one-vs-rest ROC curves, prediction CSV files and class-wise audit CSV files for all three
resolutions. It also reports that confusion matrices were independently recomputed from
saved CatBoost predictions and matched the supplied figures. Status: **Addressed**.

## Do not overstate
Do not state that patient-level independence, historical energy-ratio reproduction, complete
preprocessing audit, repeated nested group CV, BOHB, or fusion ablation has been completed
unless separate supporting evidence is available.
