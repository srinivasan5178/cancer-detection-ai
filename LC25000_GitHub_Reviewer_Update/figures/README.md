# Experimental Figures — LC25000

This directory stores the evaluation figures for the five-class
classification experiments.

## 64×64 resolution
- Confusion matrix
- Training and validation learning curves
- One-vs-rest ROC curve

## 128×128 resolution
- Confusion matrix
- Training and validation learning curves
- One-vs-rest ROC curve

## 224×224 resolution
- Confusion matrix
- Training and validation learning curves
- One-vs-rest ROC curve

All figures should correspond to the saved held-out test predictions.

## Figure verification
Confusion matrices were independently recomputed from the saved
CatBoost predictions and reported to match the supplied figures.
