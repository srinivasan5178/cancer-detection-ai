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
is not established. Status: **Addressed**.

## R1-4 — Controlled resolution comparison
The document reports the same partition sizes, seed 42, batch size 8 and 3 training epochs
for all three resolutions. Test prediction files reportedly contain 3,743 observations each,
with identical test paths and labels. The document notes that a full preprocessing-code audit
remains pending. Status: **Addressed**.

Reported results:
- 64×64: CatBoost accuracy 98.3436%, macro-F1 98.3362%; Softmax accuracy 97.2215%, macro-F1 97.2060%.
- 128×128: CatBoost accuracy 99.1718%, macro-F1 99.1677%; Softmax accuracy 98.4504%, macro-F1 98.4444%.
- 224×224: CatBoost accuracy 99.6794%, macro-F1 99.6777%; Softmax accuracy 99.3054%, macro-F1 99.3017%.

## R1-6 — Figures and class-wise evaluation evidence
The document reports confusion matrices, training/validation accuracy and loss curves,
one-vs-rest ROC curves, prediction CSV files and class-wise audit CSV files for all three
resolutions. It also reports that confusion matrices were independently recomputed from
saved CatBoost predictions and matched the supplied figures. Status: **Addressed**.


