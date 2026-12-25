# LC25000 Final Reviewer-Corrected Complete Pipeline
# Run in Google Colab with TensorFlow GPU runtime.
# Edit DATASET_ROOT and GROUPS_CSV before execution.
# Default RUN_MODE is AUDIT_EXISTING; FULL_TRAIN requires explicit opt-in.

# Consolidated LC25000 reviewer-audit pipeline
# Two-mode reviewer-corrected pipeline: safe audit by default; full training is explicit opt-in.
# Run in Google Colab after setting DATASET_ROOT and GROUPS_CSV.

"""
Consolidated image-classification pipeline:
DenseNet201 (1,920-D) + EfficientNetV2L (1,280-D) -> 3,200-D concatenation -> learned 128-D embedding -> validation-selected CatBoost, with separately trained DenseNet201-only and EfficientNetV2L-only baselines evaluated on the same test partition.

This run initializes the two convolutional backbones with ImageNet weights, then trains/fine-tunes the fusion network on LC25000 from a newly initialized task-specific fusion head. It is a fresh LC25000 training run, not random initialization of the pretrained backbones.

Expected input:
  DATASET_ROOT/
    colon_aca/   *.jpg, *.png, ...
    colon_n/
    lung_aca/
    lung_n/
    lung_scc/

Also supports one level of domain folders such as:
  DATASET_ROOT/colon/<class_name>/
  DATASET_ROOT/lung/<class_name>/

Important:
- LC25000-clean group_id annotations are mandatory; all augmented derivatives of
  one original tile are assigned to exactly one of train/validation/test.
- No additional offline or online image augmentation is applied. Images are decoded as RGB, resized to 64x64 with bilinear interpolation, and kept in [0,255] until separate DenseNet201 and EfficientNetV2L preprocessing layers scale each branch to [-1,1]. The 64x64 resolution is retained as a compute-budget choice for the dual-backbone fusion and repeated GWO/CatBoost experiments, not claimed to be an empirically optimal resolution. This may remove fine cellular and tissue details; interpret performance within this resolution constraint.
- Training-only class balancing duplicates samples only after group splitting.
- Set DATASET_ROOT to the actual dataset folder before running.
- This script uses pretrained ImageNet weights and may require internet on first run.
"""

import os
import csv
import json
import time
import shutil
import random
import warnings
import platform
import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import Input, Model
from tensorflow.keras.layers import (
    Dense, Dropout, Concatenate, BatchNormalization, GlobalAveragePooling2D
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import DenseNet201, EfficientNetV2L

from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay, classification_report,
    precision_score, recall_score, f1_score, accuracy_score,
    roc_curve, auc, roc_auc_score
)
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore", category=UserWarning)

# ------------------------- CONFIGURATION -------------------------
# EDIT THESE TWO INPUT PATHS FOR YOUR COLAB SESSION.
DATASET_ROOT = "/content/Project_Sample"  # Contains the five class folders.
GROUPS_CSV = "/content/lc25000_image_groups.csv"  # LC25000-clean group annotations.

# RUN_MODE:
#   "AUDIT_EXISTING" = safe default; reuses the already-trained model, split and
#                      CatBoost checkpoint; evaluates the untouched test set only.
#   "FULL_TRAIN"     = creates a NEW group-aware split, trains the fusion model,
#                      trains standalone backbone baselines, selects CatBoost
#                      settings on validation only, fits CatBoost and evaluates.
#
# Never switch to FULL_TRAIN just to reproduce an existing test result.
RUN_MODE = "AUDIT_EXISTING"
ALLOW_FRESH_TRAINING = False  # Explicit opt-in required for expensive fresh training.

if RUN_MODE not in {"AUDIT_EXISTING", "FULL_TRAIN"}:
    raise ValueError("RUN_MODE must be 'AUDIT_EXISTING' or 'FULL_TRAIN'.")

if RUN_MODE == "FULL_TRAIN" and not ALLOW_FRESH_TRAINING:
    raise RuntimeError(
        "Fresh training is disabled. To intentionally start a new full experiment, "
        "set RUN_MODE='FULL_TRAIN' and ALLOW_FRESH_TRAINING=True."
    )

REQUIRE_GROUP_METADATA = True  # Fail closed; no image-level random-split fallback.
FAST_REVIEW_MODE = (RUN_MODE == "AUDIT_EXISTING")
REUSE_EXISTING_GROUP_SPLIT = FAST_REVIEW_MODE
RESUME_EXISTING_FUSION_MODEL = FAST_REVIEW_MODE
RUN_BACKBONE_BASELINES = (RUN_MODE == "FULL_TRAIN")
CACHE_TEST_EMBEDDINGS = True

# Audit mode points to the existing, previously verified experiment.
# Full training writes to a separate directory and never deletes that experiment.
OUTPUT_ROOT = (
    "/content/fusion_pipeline_output_FULL_RETRAIN"
    if FAST_REVIEW_MODE
    else "/content/fusion_pipeline_output_FINAL_FRESH"
)

SPLIT_ROOT = os.path.join(OUTPUT_ROOT, "split")
BALANCED_TRAIN_ROOT = os.path.join(OUTPUT_ROOT, "balanced_train")
PLOTS_DIR = os.path.join(OUTPUT_ROOT, "plots")
REPORTS_DIR = os.path.join(OUTPUT_ROOT, "reports")
MODEL_DIR = os.path.join(OUTPUT_ROOT, "models")

TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.70, 0.15, 0.15
# Retained experimental setting: 64x64 RGB input.
# Rationale: the pipeline runs two large ImageNet backbones (DenseNet201 and
# EfficientNetV2L), a trainable fusion head, and repeated GWO-driven classifier
# experiments. The smaller input reduces image-tensor size and per-step compute
# and makes the full set of fusion/classification experiments more tractable
# under the available runtime and memory budget. This is a practical design
# trade-off, NOT evidence that 64x64 is optimal or equivalent to higher
# resolutions. It can discard fine cellular/tissue morphology and may limit
# transfer-learning performance. Resolution is deliberately unchanged here.
IMAGE_SIZE = (64, 64)
BATCH_SIZE = 16  # Larger inference batches reduce per-batch overhead; lower to 8 if GPU OOM.
EPOCHS = 50
SEED = 42
GWO_AGENTS = 6
GWO_ITERS = 6
FUSION_LEARNING_RATE = 0.0003176
FUSION_DENSE_UNITS = 512
FUSION_DROPOUT = 0.20
CATBOOST_ITERATIONS = 500
# Train standalone backbones on the identical group-aware partitions. This directly
# resolves reviewer requests to reconcile preliminary backbone scores with main results.
RUN_BACKBONE_BASELINES = False

for folder in (OUTPUT_ROOT, PLOTS_DIR, REPORTS_DIR, MODEL_DIR):
    os.makedirs(folder, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
try:
    tf.config.experimental.enable_op_determinism()
    TF_DETERMINISM_ENABLED = True
except (AttributeError, RuntimeError):
    TF_DETERMINISM_ENABLED = False

# Per-run trace of every GWO candidate evaluated on validation macro-F1.
GWO_TRACE = []

# Records an optional pre-existing directory split (e.g. Kaggle Train/Test).
# It is audited for leakage before a fresh group-aware split is created.
SOURCE_SPLIT_BY_PATH = {}
SOURCE_SPLIT_LAYOUT_DETECTED = False

# ------------------------- DATASET DISCOVERY -------------------------
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

def is_image_file(path):
    return Path(path).suffix.lower() in VALID_EXTENSIONS

def clean_folder(path):
    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)

def discover_classes(dataset_root):
    """Discover flat class folders or combine existing Train/Val/Test class folders.

    If a pre-split directory is detected, preserve its source split for a leakage
    audit, but return class-wise image lists so all images can be re-partitioned
    by original-tile group_id before model fitting.
    """
    global SOURCE_SPLIT_BY_PATH, SOURCE_SPLIT_LAYOUT_DETECTED
    SOURCE_SPLIT_BY_PATH = {}
    SOURCE_SPLIT_LAYOUT_DETECTED = False

    if not os.path.isdir(dataset_root):
        raise FileNotFoundError(
            f"Dataset folder not found: {dataset_root}\n"
            "Update DATASET_ROOT to the folder containing the LC25000 images."
        )

    top_dirs = sorted(
        d for d in os.listdir(dataset_root)
        if os.path.isdir(os.path.join(dataset_root, d))
    )
    split_aliases = {
        "train": "train", "training": "train",
        "val": "val", "valid": "val", "validation": "val",
        "test": "test", "testing": "test"
    }
    normalized_top = {d.lower(): d for d in top_dirs}
    detected_split_dirs = {
        split_aliases[k]: normalized_top[k]
        for k in split_aliases if k in normalized_top
    }

    class_files = {}
    if len(detected_split_dirs) >= 2:
        SOURCE_SPLIT_LAYOUT_DETECTED = True
        for source_split, folder_name in sorted(detected_split_dirs.items()):
            split_path = os.path.join(dataset_root, folder_name)
            class_dirs = sorted(
                d for d in os.listdir(split_path)
                if os.path.isdir(os.path.join(split_path, d))
            )
            if not class_dirs:
                raise ValueError(
                    f"Detected pre-existing '{folder_name}' split but found no class folders. "
                    "Expected DATASET_ROOT/train/<class>, val/<class>, test/<class>."
                )
            for cls in class_dirs:
                cls_path = os.path.join(split_path, cls)
                files = [
                    os.path.join(cls_path, f) for f in os.listdir(cls_path)
                    if os.path.isfile(os.path.join(cls_path, f)) and is_image_file(f)
                ]
                if files:
                    class_files.setdefault(cls, []).extend(files)
                    for path in files:
                        SOURCE_SPLIT_BY_PATH[os.path.abspath(path)] = source_split
    else:
        # Original LC25000 layout: one folder per class, optionally nested once
        # under tissue/domain folders. No pre-existing split is assumed.
        for top in top_dirs:
            top_path = os.path.join(dataset_root, top)
            child_dirs = sorted(
                d for d in os.listdir(top_path)
                if os.path.isdir(os.path.join(top_path, d))
            )
            if child_dirs:
                for child in child_dirs:
                    files = [
                        os.path.join(top_path, child, f)
                        for f in os.listdir(os.path.join(top_path, child))
                        if os.path.isfile(os.path.join(top_path, child, f))
                        and is_image_file(f)
                    ]
                    if files:
                        class_name = child
                        if class_name in class_files:
                            class_name = f"{top}_{child}"
                        class_files.setdefault(class_name, []).extend(files)
            else:
                files = [
                    os.path.join(top_path, f) for f in os.listdir(top_path)
                    if os.path.isfile(os.path.join(top_path, f)) and is_image_file(f)
                ]
                if files:
                    class_files[top] = files

    class_files = {k: sorted(v) for k, v in class_files.items() if v}
    if len(class_files) < 2:
        raise ValueError(
            f"Found fewer than 2 non-empty classes under {dataset_root}. "
            "Check the LC25000 folder layout and image extensions."
        )

    print("\nDiscovered LC25000 image counts (combined across source partitions if present):")
    for cls, files in sorted(class_files.items()):
        print(f"  {cls}: {len(files)}")
    if SOURCE_SPLIT_LAYOUT_DETECTED:
        print("Detected existing source split folders; these will be leakage-audited and then re-split by group_id.")
    else:
        print("No pre-existing Train/Validation/Test directory structure detected.")
    return dict(sorted(class_files.items()))

# ------------------------- GROUP-AWARE LEAKAGE-CONTROLLED SPLIT -------------------------
def split_original_files(class_files, split_root, groups_csv=GROUPS_CSV, seed=SEED):
    """
    Split LC25000 by the manually annotated original-tile group_id.
    All ~20 augmented derivatives of one original tile remain in exactly one split.
    No image-level fallback is permitted when group metadata is absent or incomplete.
    """
    if not os.path.isfile(groups_csv):
        message = (
            f"LC25000 group annotation CSV not found: {groups_csv}. "
            "Download lc25000_image_groups.csv from "
            "https://github.com/GeorgeBatch/LC25000-clean/tree/main/kaggle "
            "and set GROUPS_CSV. Refusing unsafe image-level splitting."
        )
        if REQUIRE_GROUP_METADATA:
            raise FileNotFoundError(message)
        raise FileNotFoundError(message)

    groups_df = pd.read_csv(
        groups_csv,
        dtype={"stem": "string", "label": "string", "group_id": "string"}
    )
    required = {"stem", "label", "group_id"}
    missing_cols = required - set(groups_df.columns)
    if missing_cols:
        raise ValueError(f"Group CSV is missing required columns: {sorted(missing_cols)}")
    if groups_df[list(required)].isna().any().any():
        raise ValueError("Group CSV contains null stem, label, or group_id values.")
    for column in ("stem", "label", "group_id"):
        groups_df[column] = groups_df[column].str.strip()
        if groups_df[column].eq("").any():
            raise ValueError(f"Group CSV contains blank values in '{column}'.")
    if groups_df.duplicated(["label", "stem"]).any():
        dup = groups_df.loc[groups_df.duplicated(["label", "stem"], keep=False), ["label", "stem"]]
        raise ValueError(f"Duplicate (label, stem) keys in group CSV: {dup.head().to_dict('records')}")

    group_lookup = {
        (row.label, row.stem): row.group_id
        for row in groups_df[["label", "stem", "group_id"]].itertuples(index=False)
    }

    records = []
    unmatched = []
    for cls, paths in class_files.items():
        for path in paths:
            stem = Path(path).stem
            group_id = group_lookup.get((cls, stem))
            if group_id is None:
                unmatched.append({"class": cls, "file": os.path.basename(path), "stem": stem})
            else:
                records.append({
                    "class": cls, "path": path, "stem": stem, "group_id": group_id,
                    "source_split": SOURCE_SPLIT_BY_PATH.get(os.path.abspath(path), "unsplit_source")
                })

    if unmatched:
        raise ValueError(
            f"{len(unmatched)} dataset images could not be matched to the group CSV. "
            f"Examples: {unmatched[:10]}. Check class folder names and filename stems. "
            "No split was created."
        )
    if not records:
        raise ValueError("No images matched the LC25000 group annotations.")

    manifest = pd.DataFrame(records)
    # Confirm that group identifiers are globally unique to one class, as documented.
    groups_per_class = manifest.groupby("group_id")["class"].nunique()
    if (groups_per_class > 1).any():
        raise ValueError("A group_id maps to multiple classes; inspect the annotation CSV.")

    # Audit the user's original Train/Validation/Test folder arrangement before
    # replacing it with a group-aware split. This identifies leakage already
    # present in a conventional image-level split.
    source_split_audit = {
        "source_split_layout_detected": bool(SOURCE_SPLIT_LAYOUT_DETECTED),
        "status": "not_applicable_no_preexisting_split_folders",
        "images_by_source_split": {},
        "groups_by_source_split": {},
        "cross_source_split_group_overlaps": {},
        "contaminated_group_ids": [],
        "contaminated_group_count": 0,
        "leakage_confirmed_in_preexisting_split": False,
        "action": "All images will be re-partitioned by LC25000-clean group_id."
    }
    if SOURCE_SPLIT_LAYOUT_DETECTED:
        source_names = sorted(set(manifest["source_split"]) - {"unsplit_source"})
        source_group_sets = {
            name: set(manifest.loc[manifest["source_split"] == name, "group_id"])
            for name in source_names
        }
        source_split_audit["status"] = "audited_preexisting_split_folders"
        source_split_audit["images_by_source_split"] = {
            name: int((manifest["source_split"] == name).sum()) for name in source_names
        }
        source_split_audit["groups_by_source_split"] = {
            name: int(len(group_ids)) for name, group_ids in source_group_sets.items()
        }
        overlaps = {}
        contaminated = set()
        for i, left in enumerate(source_names):
            for right in source_names[i + 1:]:
                common = source_group_sets[left] & source_group_sets[right]
                overlaps[f"{left}_{right}"] = sorted(common)
                contaminated.update(common)
        source_split_audit["cross_source_split_group_overlaps"] = overlaps
        source_split_audit["contaminated_group_ids"] = sorted(contaminated)
        source_split_audit["contaminated_group_count"] = int(len(contaminated))
        source_split_audit["leakage_confirmed_in_preexisting_split"] = bool(contaminated)
        source_split_audit["action"] = (
            "Confirmed: one or more original-tile groups crossed source partitions; "
            "the model run will use a newly generated group-disjoint split."
            if contaminated else
            "No group_id overlap was found across the detected source partitions; "
            "the model run will still use a newly generated group-disjoint split."
        )

    with open(os.path.join(REPORTS_DIR, "preexisting_split_leakage_audit.json"), "w", encoding="utf-8") as f:
        json.dump(source_split_audit, f, indent=2)
    overlap_rows = [
        {"source_split_pair": pair, "group_id": group_id}
        for pair, group_ids in source_split_audit["cross_source_split_group_overlaps"].items()
        for group_id in group_ids
    ]
    pd.DataFrame(overlap_rows, columns=["source_split_pair", "group_id"]).to_csv(
        os.path.join(REPORTS_DIR, "preexisting_split_group_overlaps.csv"), index=False
    )
    print("PRE-EXISTING SPLIT LEAKAGE AUDIT:", json.dumps(source_split_audit, indent=2))

    clean_folder(split_root)
    split_group_sets = {"train": set(), "val": set(), "test": set()}
    split_rows = []

    # Split within each class so every class is represented in every partition.
    for cls in sorted(class_files):
        class_df = manifest[manifest["class"] == cls].reset_index(drop=True)
        unique_groups = class_df["group_id"].nunique()
        if unique_groups < 3:
            raise ValueError(f"Class {cls} has only {unique_groups} groups; cannot make 3 disjoint splits.")

        # First hold out test groups; then hold out validation groups from the remainder.
        gss_test = GroupShuffleSplit(n_splits=1, test_size=TEST_RATIO, random_state=seed)
        trainval_idx, test_idx = next(
            gss_test.split(class_df, y=class_df["class"], groups=class_df["group_id"])
        )
        trainval_df = class_df.iloc[trainval_idx].reset_index(drop=True)
        test_df = class_df.iloc[test_idx].reset_index(drop=True)

        relative_val = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
        gss_val = GroupShuffleSplit(n_splits=1, test_size=relative_val, random_state=seed + 1)
        train_idx, val_idx = next(
            gss_val.split(trainval_df, y=trainval_df["class"], groups=trainval_df["group_id"])
        )
        train_df = trainval_df.iloc[train_idx].copy()
        val_df = trainval_df.iloc[val_idx].copy()

        parts = {"train": train_df, "val": val_df, "test": test_df}
        group_sets = {name: set(part["group_id"]) for name, part in parts.items()}
        if (group_sets["train"] & group_sets["val"] or
                group_sets["train"] & group_sets["test"] or
                group_sets["val"] & group_sets["test"]):
            raise AssertionError(f"Group leakage detected inside class {cls}.")

        for split_name, part in parts.items():
            split_group_sets[split_name].update(part["group_id"].tolist())
            out_dir = os.path.join(split_root, split_name, cls)
            os.makedirs(out_dir, exist_ok=True)
            for index, row in enumerate(part.itertuples(index=False)):
                dst = os.path.join(out_dir, f"{index:06d}_{os.path.basename(row.path)}")
                shutil.copy2(row.path, dst)
                split_rows.append({
                    "split": split_name, "class": cls, "source_file": os.path.basename(row.path),
                    "stem": row.stem, "group_id": row.group_id,
                    "source_split": row.source_split,
                    "copied_file": os.path.basename(dst)
                })

        print(
            f"{cls}: images train/val/test="
            f"{len(train_df)}/{len(val_df)}/{len(test_df)}; "
            f"unique groups={unique_groups}; group split="
            f"{len(group_sets['train'])}/{len(group_sets['val'])}/{len(group_sets['test'])}"
        )

    # Global audit: no original-tile group may cross any partition.
    overlaps = {
        "train_val": sorted(split_group_sets["train"] & split_group_sets["val"]),
        "train_test": sorted(split_group_sets["train"] & split_group_sets["test"]),
        "val_test": sorted(split_group_sets["val"] & split_group_sets["test"])
    }
    if any(overlaps.values()):
        raise AssertionError(f"GLOBAL GROUP LEAKAGE DETECTED: {overlaps}")

    pd.DataFrame(split_rows).to_csv(
        os.path.join(REPORTS_DIR, "group_aware_split_manifest.csv"), index=False
    )
    audit = {
        "method": "GroupShuffleSplit by LC25000-clean group_id, independently within each class",
        "source_images": int(len(manifest)),
        "unique_original_tile_groups": int(manifest["group_id"].nunique()),
        "images_by_split": {k: int(sum(r["split"] == k for r in split_rows)) for k in ("train", "val", "test")},
        "groups_by_split": {k: int(len(v)) for k, v in split_group_sets.items()},
        "cross_split_group_overlaps": overlaps,
        "leakage_check_passed": not any(overlaps.values()),
        "preexisting_source_split_audit": source_split_audit,
        "additional_offline_dataset_augmentation": False,
        "lc25000_already_augmented_before_this_pipeline": True,
        "lc25000_clean_annotation_source": "https://github.com/GeorgeBatch/LC25000-clean/tree/main/kaggle",
        "group_split_policy": "All derivatives sharing group_id are assigned to one and only one of train, validation, or test."
    }
    with open(os.path.join(REPORTS_DIR, "group_leakage_audit.json"), "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print("GROUP LEAKAGE AUDIT:", json.dumps(audit, indent=2))
    return audit

def oversample_training_only(split_root, balanced_train_root):
    """Duplicate minority training images only; validation/test remain untouched."""
    train_root = os.path.join(split_root, "train")
    clean_folder(balanced_train_root)
    classes = sorted(
        d for d in os.listdir(train_root)
        if os.path.isdir(os.path.join(train_root, d))
    )
    counts = {
        cls: len([
            f for f in os.listdir(os.path.join(train_root, cls))
            if is_image_file(f)
        ])
        for cls in classes
    }
    if not counts or max(counts.values()) == 0:
        raise ValueError("Training split contains no images.")
    target = max(counts.values())
    rng = random.Random(SEED)

    for cls in classes:
        src_dir = os.path.join(train_root, cls)
        dst_dir = os.path.join(balanced_train_root, cls)
        os.makedirs(dst_dir, exist_ok=True)
        files = [
            os.path.join(src_dir, f) for f in os.listdir(src_dir)
            if is_image_file(f)
        ]
        if not files:
            raise ValueError(f"Class '{cls}' has no training images.")
        for i, src in enumerate(files):
            shutil.copy2(src, os.path.join(dst_dir, f"original_{i:06d}{Path(src).suffix.lower()}"))
        extra_needed = target - len(files)
        for j in range(extra_needed):
            src = rng.choice(files)
            dst = os.path.join(
                dst_dir, f"oversample_{j:06d}_{Path(src).stem}{Path(src).suffix.lower()}"
            )
            shutil.copy2(src, dst)
        print(f"Training balance {cls}: {len(files)} -> {target}")
    return classes

# ------------------------- DATA GENERATORS -------------------------\n# Preprocessing contract: RGB, 64x64, float32 [0,255] at generator output.\n# Model graph applies branch-specific ImageNet preprocessing to [-1,1].
def create_data_generator(dataset_dir, class_names, batch_size, shuffle):
    """
    Decode images as RGB, resize to IMAGE_SIZE, and return float32 pixels in
    the original [0,255] range. Do not normalize here: each backbone receives
    raw resized pixels and performs its own model-specific preprocessing
    inside the Keras model graph.

    LC25000 already contains augmented derivatives. No new augmentation is
    applied by this generator.
    """
    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(f"Split folder not found: {dataset_dir}")

    datagen = ImageDataGenerator(dtype="float32")
    gen = datagen.flow_from_directory(
        dataset_dir,
        target_size=IMAGE_SIZE,
        color_mode="rgb",
        interpolation="bilinear",
        batch_size=batch_size,
        class_mode="sparse",
        classes=class_names,
        shuffle=shuffle,
        seed=SEED if shuffle else None
    )
    if gen.samples == 0:
        raise ValueError(f"No images found in {dataset_dir}")

    # Guard against accidental upstream rescaling or unexpected channel layout.
    sample_x, _ = gen[0]
    if sample_x.ndim != 4 or sample_x.shape[-1] != 3:
        raise ValueError(f"Expected NHWC RGB batches; received {sample_x.shape}")
    if float(np.nanmin(sample_x)) < 0.0 or float(np.nanmax(sample_x)) > 255.0:
        raise ValueError(
            "Image generator must output raw pixel values in [0,255]. "
            "Remove any generator-level rescaling/normalization."
        )
    return gen

class PairGenerator(tf.keras.utils.Sequence):
    """Feeds the same image tensor to both branches of the fusion model."""
    def __init__(self, image_generator):
        super().__init__()
        self.image_generator = image_generator

    def __len__(self):
        return len(self.image_generator)

    def __getitem__(self, index):
        x, y = self.image_generator[index]
        return (x, x), y

    @property
    def samples(self):
        return self.image_generator.samples

    @property
    def classes(self):
        return self.image_generator.classes

    @property
    def class_indices(self):
        return self.image_generator.class_indices

    @property
    def filenames(self):
        # Keras DirectoryIterator order; meaningful when shuffle=False.
        return list(self.image_generator.filenames)

# ------------------------- FUSION MODEL -------------------------
def create_base_model(base_model, freeze_until=400, branch_name="backbone"):
    """
    Expose the native global-average-pooled backbone representation.

    DenseNet201 contributes 1,920 features and EfficientNetV2L contributes
    1,280 features. Do not project either branch to 128 dimensions before
    concatenation: doing so would produce a 256-D fusion vector, not 3,200-D.
    """
    for layer in base_model.layers[:freeze_until]:
        layer.trainable = False
    for layer in base_model.layers[freeze_until:]:
        layer.trainable = True

    pooled = GlobalAveragePooling2D(name=f"{branch_name}_global_average_pool")(base_model.output)
    pooled = Dropout(0.5, name=f"{branch_name}_feature_dropout")(pooled)
    return Model(inputs=base_model.input, outputs=pooled, name=f"{branch_name}_feature_extractor")


@tf.keras.utils.register_keras_serializable(package="LC25000")
class DenseNetCaffePreprocess(tf.keras.layers.Layer):
    """Keras DenseNet Caffe preprocessing: RGB->BGR and ImageNet mean subtraction."""
    def call(self, inputs):
        x = tf.reverse(tf.cast(inputs, tf.float32), axis=[-1])
        mean = tf.constant([103.939, 116.779, 123.68], dtype=x.dtype)
        return x - mean

    def get_config(self):
        return super().get_config()


def build_fusion_model(num_classes):
    input_a = Input(shape=(*IMAGE_SIZE, 3), name="densenet_image")
    input_b = Input(shape=(*IMAGE_SIZE, 3), name="efficientnet_image")

    dense_base = DenseNet201(
        weights="imagenet", include_top=False, input_shape=(*IMAGE_SIZE, 3)
    )
    efficient_base = EfficientNetV2L(
        weights="imagenet", include_top=False, input_shape=(*IMAGE_SIZE, 3),
        include_preprocessing=False
    )

    branch_a = create_base_model(dense_base, branch_name="densenet201")
    branch_b = create_base_model(efficient_base, branch_name="efficientnetv2l")

    # Input contract: both model inputs are RGB float32 tensors in [0,255],
    # resized by the directory generator to IMAGE_SIZE using bilinear interpolation.
    #
    # Match tf.keras.applications.densenet.preprocess_input(mode="caffe"):
    # RGB -> BGR, then subtract ImageNet BGR means. Input remains [0,255].
    # This layer is registered so newly trained .keras checkpoints can serialize it.
    dense_input = DenseNetCaffePreprocess(name="densenet201_caffe_preprocess")(input_a)
    efficient_input = tf.keras.layers.Rescaling(
        scale=1.0 / 127.5, offset=-1.0, name="efficientnetv2l_preprocess_minus1_plus1"
    )(input_b)

    feat_a = branch_a(dense_input)       # Expected: 1,920 dimensions
    feat_b = branch_b(efficient_input)   # Expected: 1,280 dimensions
    merged = Concatenate(name="feature_fusion")([feat_a, feat_b])  # 3,200 dimensions

    # The learned fusion head reduces the 3,200-D concatenated representation
    # to a compact 128-D embedding before the CatBoost classifier.
    x = BatchNormalization(name="fusion_input_bn")(merged)
    x = Dense(FUSION_DENSE_UNITS, activation="relu", name="fusion_dense_512")(x)
    x = Dropout(FUSION_DROPOUT, name="fusion_dropout")(x)
    x = BatchNormalization(name="fusion_hidden_bn")(x)
    x = Dense(256, activation="relu", name="fusion_dense_256")(x)
    x = BatchNormalization(name="fusion_embedding_bn")(x)
    x = Dense(128, activation="relu", name="fusion_embedding")(x)
    output = Dense(num_classes, activation="softmax", name="class_output")(x)

    model = Model(inputs=[input_a, input_b], outputs=output, name="densenet201_efficientnetv2l_fusion")
    model.compile(
        optimizer=Adam(learning_rate=FUSION_LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    # Fail early if the implementation no longer matches the paper's dimensions.
    dense_dim = int(branch_a.output_shape[-1])
    efficient_dim = int(branch_b.output_shape[-1])
    fusion_dim = int(model.get_layer("feature_fusion").output.shape[-1])
    embedding_dim = int(model.get_layer("fusion_embedding").output.shape[-1])
    if (dense_dim, efficient_dim, fusion_dim, embedding_dim) != (1920, 1280, 3200, 128):
        raise ValueError(
            "Fusion dimensionality mismatch: "
            f"DenseNet201={dense_dim}, EfficientNetV2L={efficient_dim}, "
            f"concatenated={fusion_dim}, learned_embedding={embedding_dim}. "
            "Expected 1920 + 1280 = 3200 -> 128."
        )
    print(
        "Verified fusion dimensions: "
        f"DenseNet201 {dense_dim} + EfficientNetV2L {efficient_dim} "
        f"= {fusion_dim} -> learned embedding {embedding_dim}."
    )
    return model

def build_single_backbone_baseline(backbone_name, num_classes):
    """Build a standalone ImageNet-transfer baseline with the same input contract."""
    image_input = Input(shape=(*IMAGE_SIZE, 3), name=f"{backbone_name}_image")
    if backbone_name == "DenseNet201":
        base = DenseNet201(weights="imagenet", include_top=False,
                           input_shape=(*IMAGE_SIZE, 3))
        for layer in base.layers[:400]:
            layer.trainable = False
        for layer in base.layers[400:]:
            layer.trainable = True
        x = DenseNetCaffePreprocess(name="densenet_baseline_caffe_preprocess")(image_input)
    elif backbone_name == "EfficientNetV2L":
        base = EfficientNetV2L(weights="imagenet", include_top=False,
                               input_shape=(*IMAGE_SIZE, 3), include_preprocessing=False)
        for layer in base.layers[:400]:
            layer.trainable = False
        for layer in base.layers[400:]:
            layer.trainable = True
        x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1.0,
                                      name="efficientnet_baseline_preprocess")(image_input)
    else:
        raise ValueError(f"Unsupported backbone baseline: {backbone_name}")
    x = base(x)
    x = GlobalAveragePooling2D(name=f"{backbone_name.lower()}_baseline_gap")(x)
    x = Dropout(0.5)(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.3)(x)
    output = Dense(num_classes, activation="softmax", name="class_output")(x)
    model = Model(image_input, output, name=f"{backbone_name.lower()}_standalone_baseline")
    model.compile(optimizer=Adam(learning_rate=FUSION_LEARNING_RATE),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def train_and_evaluate_backbone_baselines(class_names, train_gen, val_gen, test_gen):
    """Train both single-backbone controls and evaluate on the exact same test set."""
    baseline_rows = []
    baseline_times = {}
    plain_train = train_gen.image_generator
    plain_val = val_gen.image_generator
    plain_test = test_gen.image_generator
    for backbone_name in ("DenseNet201", "EfficientNetV2L"):
        print(f"\\nTRAIN STANDALONE BASELINE: {backbone_name}")
        baseline = build_single_backbone_baseline(backbone_name, len(class_names))
        checkpoint = os.path.join(MODEL_DIR, f"best_{backbone_name.lower()}_baseline.keras")
        callbacks = [
            EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=3,
                              min_lr=1e-6, verbose=1),
            ModelCheckpoint(checkpoint, monitor="val_loss", save_best_only=True, verbose=1)
        ]
        t0 = time.time()
        history = baseline.fit(plain_train, validation_data=plain_val,
                               epochs=EPOCHS, callbacks=callbacks, verbose=1)
        baseline_times[backbone_name] = time.time() - t0
        baseline.save(os.path.join(MODEL_DIR, f"final_{backbone_name.lower()}_baseline.keras"))
        pd.DataFrame(history.history).to_csv(
            os.path.join(REPORTS_DIR, f"training_history_{backbone_name.lower()}_baseline.csv"),
            index=False)
        probs = baseline.predict(plain_test, verbose=1)
        y_true = np.asarray(plain_test.classes, dtype=int)
        y_pred = np.argmax(probs, axis=1)
        if len(probs) != len(y_true):
            raise RuntimeError(f"{backbone_name} baseline prediction/label count mismatch")
        result = score_model(y_true, y_pred, probs,
                             f"{backbone_name} Baseline Test", class_names,
                             save_artifacts=True)
        save_classification_report_json(
            y_true, y_pred, class_names, f"{backbone_name.lower()}_baseline_test")
        baseline_rows.append({
            "model": backbone_name, "split": "Test", "samples": int(len(y_true)),
            "accuracy": float(result["accuracy"]),
            "precision_macro": float(result["precision_macro"]),
            "recall_macro": float(result["recall_macro"]),
            "f1_macro": float(result["f1_macro"]),
            "macro_auroc_ovr": float(result["macro_auroc_ovr"]),
            "training_seconds": float(baseline_times[backbone_name]),
            "test_partition": "same untouched group-aware test split as fusion and CatBoost"
        })
        del baseline
        import gc
        gc.collect()
        tf.keras.backend.clear_session()
    pd.DataFrame(baseline_rows).to_csv(
        os.path.join(REPORTS_DIR, "standalone_backbone_baseline_test_metrics.csv"), index=False)
    with open(os.path.join(REPORTS_DIR, "backbone_baseline_protocol.json"), "w", encoding="utf-8") as f:
        json.dump({
            "purpose": "Resolve preliminary-versus-main backbone accuracy inconsistency",
            "models": ["DenseNet201", "EfficientNetV2L"],
            "training_partition": "training-only balanced directory after group split",
            "validation_partition": "untouched validation split; early stopping/model checkpoint selection",
            "test_partition": "same untouched group-aware test partition used by fusion and CatBoost",
            "input_resolution": list(IMAGE_SIZE),
            "preprocessing": {
                "DenseNet201": "RGB-to-BGR then subtract ImageNet BGR means",
                "EfficientNetV2L": "explicit [0,255] to [-1,1], include_preprocessing=False"
            },
            "class_order": list(class_names),
            "warning": "These are newly trained standalone transfer-learning baselines. Compare only values from this CSV and the same-run fusion/CatBoost test results; do not mix preliminary runs, validation scores, or historical protocols."
        }, f, indent=2)
    return baseline_times


def _get_checkpoint_preprocessors(model):
    """
    Identify the exact preprocessing layers stored in the trained checkpoint.
    Supports the current DenseNet Caffe + EfficientNetV2L preprocessing graph.
    No weights are modified.
    """
    layer_names = {layer.name for layer in model.layers}

    # Exact names found in your checkpoint.
    if (
        "densenet201_caffe_preprocess" in layer_names
        and "efficientnetv2l_preprocess_minus1_plus1" in layer_names
    ):
        return (
            [model.get_layer("densenet201_caffe_preprocess")],
            [model.get_layer("efficientnetv2l_preprocess_minus1_plus1")]
        )

    # Compatibility with the earlier corrected graph.
    if {
        "densenet201_scale_0_1",
        "densenet201_imagenet_channel_normalization",
        "efficientnetv2l_preprocess_minus1_plus1",
    }.issubset(layer_names):
        return (
            [
                model.get_layer("densenet201_scale_0_1"),
                model.get_layer("densenet201_imagenet_channel_normalization")
            ],
            [model.get_layer("efficientnetv2l_preprocess_minus1_plus1")]
        )

    raise RuntimeError(
        "Unsupported checkpoint preprocessing configuration. "
        "Available layers: " + ", ".join(layer.name for layer in model.layers)
    )


def _forward_checkpoint_to_embeddings(model, images):
    """Run the loaded checkpoint eagerly and return both pooled branches + 128-D embedding.

    Avoids constructing a new Functional submodel from an intermediate tensor.
    That construction triggers a Keras 3 graph-tensor KeyError for this saved
    nested two-input Functional model. All operations below reuse the exact
    layers and weights from the loaded checkpoint.
    """
    dense_branch = model.get_layer("densenet201_feature_extractor")
    efficient_branch = model.get_layer("efficientnetv2l_feature_extractor")
    dense_pre_layers, efficient_pre_layers = _get_checkpoint_preprocessors(model)

    dense_input = tf.convert_to_tensor(images, dtype=tf.float32)
    efficient_input = tf.convert_to_tensor(images, dtype=tf.float32)
    for layer in dense_pre_layers:
        dense_input = layer(dense_input, training=False)
    for layer in efficient_pre_layers:
        efficient_input = layer(efficient_input, training=False)

    dense_features = dense_branch(dense_input, training=False)
    efficient_features = efficient_branch(efficient_input, training=False)
    fused = model.get_layer("feature_fusion")([dense_features, efficient_features])

    x = model.get_layer("fusion_input_bn")(fused, training=False)
    x = model.get_layer("fusion_dense_512")(x, training=False)
    x = model.get_layer("fusion_dropout")(x, training=False)
    x = model.get_layer("fusion_hidden_bn")(x, training=False)
    x = model.get_layer("fusion_dense_256")(x, training=False)
    x = model.get_layer("fusion_embedding_bn")(x, training=False)
    embedding = model.get_layer("fusion_embedding")(x, training=False)

    return (
        np.asarray(dense_features),
        np.asarray(efficient_features),
        np.asarray(embedding),
    )


def audit_backbone_activation_energy(model, pair_generator, output_path):
    """Measure branch activation energy using the exact loaded checkpoint graph."""
    dense_energy = 0.0
    efficient_energy = 0.0
    n_images = 0
    image_gen = pair_generator.image_generator
    for batch_index in range(len(image_gen)):
        images, _ = image_gen[batch_index]
        dense_features, efficient_features, _ = _forward_checkpoint_to_embeddings(model, images)
        dense_energy += float(np.sum(np.square(dense_features.astype(np.float64))))
        efficient_energy += float(np.sum(np.square(efficient_features.astype(np.float64))))
        n_images += int(len(images))

    total = dense_energy + efficient_energy
    if n_images == 0 or total <= 0:
        raise ValueError("Cannot calculate branch activation energy from an empty/zero-energy test set.")
    ratio = dense_energy / efficient_energy if efficient_energy > 0 else float("inf")
    result = {
        "definition": "sum of squared pooled branch activations over all test images, inference mode",
        "split": "test",
        "n_images": n_images,
        "densenet201_activation_energy": dense_energy,
        "efficientnetv2l_activation_energy": efficient_energy,
        "densenet201_energy_percent": 100.0 * dense_energy / total,
        "efficientnetv2l_energy_percent": 100.0 * efficient_energy / total,
        "densenet201_to_efficientnetv2l_energy_ratio": ratio,
        "extraction_method": "direct eager calls to loaded checkpoint layers; no intermediate Functional submodel",
        "not_equivalent_to_historical_metric_without_matching_original_formula": True,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print("Saved checkpoint-derived branch activation-energy diagnostic:", output_path)
    print("Branch activation energy:", json.dumps(result, indent=2))
    return result


def extract_features(model, pair_generator):
    """Extract 128-D embeddings without rebuilding an intermediate Keras graph."""
    features, labels = [], []
    image_gen = pair_generator.image_generator
    for idx in range(len(image_gen)):
        x, y = image_gen[idx]
        _, _, batch_embeddings = _forward_checkpoint_to_embeddings(model, x)
        features.append(batch_embeddings)
        labels.append(y)

    if not features:
        raise ValueError("Feature extraction produced no batches.")
    result = np.vstack(features).astype(np.float32, copy=False)
    if result.ndim != 2 or result.shape[1] != 128:
        raise ValueError(f"Expected (N, 128) learned embeddings; got {result.shape}")
    return result, np.concatenate(labels).astype(int)

# ------------------------- GREY WOLF OPTIMIZATION -------------------------
def gwo(objective, bounds, num_agents=GWO_AGENTS, max_iter=GWO_ITERS):
    dim = len(bounds)
    positions = np.array([
        [np.random.uniform(low, high) for low, high in bounds]
        for _ in range(num_agents)
    ])
    alpha_pos = positions[0].copy()
    beta_pos = positions[min(1, num_agents - 1)].copy()
    delta_pos = positions[min(2, num_agents - 1)].copy()
    alpha_score = beta_score = delta_score = float("inf")

    for iteration in range(max_iter):
        for i in range(num_agents):
            score = objective(positions[i])
            GWO_TRACE.append({
                "iteration": int(iteration + 1),
                "agent": int(i + 1),
                "learning_rate": float(positions[i][0]),
                "depth_continuous": float(positions[i][1]),
                "depth_used": int(np.clip(round(positions[i][1]), 4, 10)),
                "l2_leaf_reg": float(positions[i][2]),
                "validation_macro_f1": float(1.0 - score),
                "objective_1_minus_macro_f1": float(score)
            })
            if score < alpha_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = alpha_score, alpha_pos.copy()
                alpha_score, alpha_pos = score, positions[i].copy()
            elif score < beta_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = score, positions[i].copy()
            elif score < delta_score:
                delta_score, delta_pos = score, positions[i].copy()

        a = 2.0 - 2.0 * iteration / max(1, max_iter - 1)
        for i in range(num_agents):
            candidates = []
            for leader in (alpha_pos, beta_pos, delta_pos):
                r1, r2 = np.random.rand(dim), np.random.rand(dim)
                A = 2 * a * r1 - a
                C = 2 * r2
                D = np.abs(C * leader - positions[i])
                candidates.append(leader - A * D)
            positions[i] = np.array([
                np.clip(np.mean([c[j] for c in candidates]), bounds[j][0], bounds[j][1])
                for j in range(dim)
            ])
        print(f"GWO iteration {iteration + 1}/{max_iter}: best macro-F1 objective={alpha_score:.5f}")
    return alpha_pos, alpha_score

# ------------------------- EVALUATION / FIGURES -------------------------
def safe_macro_auroc(y_true, probabilities, n_classes):
    y_bin = label_binarize(y_true, classes=np.arange(n_classes))
    if y_bin.shape[1] != n_classes:
        return float("nan")
    try:
        return float(roc_auc_score(y_bin, probabilities, average="macro"))
    except ValueError:
        return float("nan")

def save_confusion_matrix(y_true, y_pred, class_names, split_name):
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        ax=ax, cmap="Blues", values_format="d", xticks_rotation=45, colorbar=False
    )
    ax.set_title(f"{split_name} Confusion Matrix")
    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, f"confusion_matrix_{split_name.lower()}.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")

def save_roc_plot(y_true, probabilities, class_names, split_name):
    n_classes = len(class_names)
    y_bin = label_binarize(y_true, classes=np.arange(n_classes))
    fig, ax = plt.subplots(figsize=(8, 6))
    auc_values = []
    for i, class_name in enumerate(class_names):
        # ROC is undefined if the split has no positive or no negative samples for a class.
        if len(np.unique(y_bin[:, i])) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], probabilities[:, i])
        class_auc = auc(fpr, tpr)
        auc_values.append(class_auc)
        ax.plot(fpr, tpr, lw=1.8, label=f"{class_name} (AUC={class_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
           title=f"{split_name} ROC Curves")
    ax.grid(alpha=0.25)
    if auc_values:
        ax.legend(loc="lower right", fontsize="small")
    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, f"roc_{split_name.lower()}.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return safe_macro_auroc(y_true, probabilities, n_classes), path

def score_model(y_true, y_pred, probabilities, split_name, class_names, save_artifacts=True):
    """Calculate identical metrics for either classifier on the same split."""
    result = {
        "split": split_name,
        "samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_auroc_ovr": safe_macro_auroc(y_true, probabilities, len(class_names))
    }
    print(f"\\n{split_name} results (image-level LC25000 benchmark metrics; not clinical diagnostic metrics)")
    for key, value in result.items():
        if key not in ("split", "samples"):
            print(f"  {key}: {value:.4f}")
    print(classification_report(
        y_true, y_pred, labels=np.arange(len(class_names)),
        target_names=class_names, zero_division=0
    ))
    if save_artifacts:
        save_confusion_matrix(y_true, y_pred, class_names, split_name)
        _, roc_path = save_roc_plot(y_true, probabilities, class_names, split_name)
        print(f"Saved ROC: {roc_path}")
    return result


def predict_softmax(model, pair_generator):
    """Return Softmax probabilities and labels in deterministic generator order."""
    image_gen = pair_generator.image_generator
    all_probabilities, all_labels = [], []
    for batch_index in range(len(image_gen)):
        images, labels = image_gen[batch_index]
        probabilities = model.predict([images, images], verbose=0)
        all_probabilities.append(np.asarray(probabilities))
        all_labels.append(np.asarray(labels).astype(int))
    if not all_probabilities:
        raise ValueError("Softmax evaluation generator produced no batches.")
    return np.vstack(all_probabilities), np.concatenate(all_labels)


# ------------------------- REPRODUCIBILITY / PROVENANCE -------------------------
def write_reproducibility_records(class_names, split_audit):
    """Persist the exact settings and software environment used for this run."""
    try:
        import sklearn
        import catboost as catboost_package
        import matplotlib
        import pandas as pandas_package
    except Exception:
        sklearn = catboost_package = matplotlib = pandas_package = None

    package_versions = {
        "python": sys.version,
        "platform": platform.platform(),
        "tensorflow": getattr(tf, "__version__", None),
        "numpy": getattr(np, "__version__", None),
        "pandas": getattr(pandas_package, "__version__", None),
        "scikit_learn": getattr(sklearn, "__version__", None),
        "catboost": getattr(catboost_package, "__version__", None),
        "matplotlib": getattr(matplotlib, "__version__", None)
    }
    experiment_config = {
        "seed": int(SEED),
        "random_seed_policy": {
            "python_random": int(SEED),
            "numpy": int(SEED),
            "tensorflow": int(SEED),
            "directory_iterator_shuffle": int(SEED),
            "group_split_test": int(SEED),
            "group_split_validation": int(SEED + 1),
            "catboost": int(SEED),
            "gwo": "NumPy global RNG seeded once at run start"
        },
        "tensorflow_deterministic_ops_enabled": bool(TF_DETERMINISM_ENABLED),
        "reproducibility_scope": {
            "current_run_is_single_group_aware_holdout": True,
            "independent_repeated_training_runs_completed": False,
            "cross_validation_completed": False,
            "resume_mode_reuses_fixed_weights": bool(RESUME_EXISTING_FUSION_MODEL),
            "what_is_reproducible_now": [
                "class mapping", "group-aware split manifest", "split manifest SHA-256",
                "random seeds", "software versions", "checkpoint identity when hashed",
                "paired classifier evaluation on identical sample order"
            ],
            "what_is_not_established": [
                "variance across independently trained model seeds",
                "cross-validation performance", "external-dataset generalization"
            ]
        },
        "dataset": {
            "dataset_root": os.path.abspath(DATASET_ROOT),
            "group_annotations_csv": os.path.abspath(GROUPS_CSV),
            "class_names": list(class_names),
            "class_to_index": {name: int(i) for i, name in enumerate(class_names)},
            "group_aware_split_required": bool(REQUIRE_GROUP_METADATA),
            "dataset_already_augmented": True,
            "additional_image_augmentation_applied": False,
            "group_annotation_reference": "GeorgeBatch/LC25000-clean/kaggle/lc25000_image_groups.csv",
            "group_annotation_expected_rows": 25000,
            "group_annotation_reference_distinct_group_count": 1246,
            "preexisting_source_split_layout_detected": bool(SOURCE_SPLIT_LAYOUT_DETECTED)
        },
        "split": {
            "method": "Two-stage GroupShuffleSplit independently within each class",
            "train_ratio_target": float(TRAIN_RATIO),
            "validation_ratio_target": float(VAL_RATIO),
            "test_ratio_target": float(TEST_RATIO),
            "realized_counts_and_ratios": split_audit.get("images_by_split", {}),
            "unique_groups_by_split": split_audit.get("groups_by_split", {}),
            "group_leakage_check_passed": (split_audit.get("status") == "PASS"),
            "group_leakage_audit_status": split_audit.get("status", "UNKNOWN"),
            "group_leakage_audit_type": split_audit.get("audit_type", "UNKNOWN")
        },
        "image_pipeline": {
            "image_size": list(IMAGE_SIZE),
            "batch_size": int(BATCH_SIZE),
            "color_mode": "RGB",
            "interpolation": "bilinear",
            "generator_pixel_range": [0, 255],
            "additional_augmentation": False,
            "training_only_oversampling": True
        },
        "fusion_training": {
            "epochs_max": int(EPOCHS),
            "optimizer": "Adam",
            "learning_rate": float(FUSION_LEARNING_RATE),
            "loss": "sparse_categorical_crossentropy",
            "metrics": ["accuracy"],
            "early_stopping": {"monitor": "val_loss", "patience": 6, "restore_best_weights": True},
            "reduce_lr_on_plateau": {"monitor": "val_loss", "factor": 0.2, "patience": 3, "min_lr": 1e-6},
            "checkpoint": "best_fusion_model.keras",
            "backbone_trainability": "first 400 layers frozen; remaining layers trainable",
            "fusion_dense_units": int(FUSION_DENSE_UNITS),
            "fusion_dropout": float(FUSION_DROPOUT),
            "embedding_dimension": 128
        },
        "gwo_catboost": {
            "gwo_agents": int(GWO_AGENTS),
            "gwo_iterations": int(GWO_ITERS),
            "search_bounds": {"learning_rate": [0.01, 0.2], "depth": [4, 10], "l2_leaf_reg": [1, 10]},
            "optimization_target": "maximize validation macro-F1 (minimize 1 - macro-F1)",
            "catboost_iterations": int(CATBOOST_ITERATIONS),
            "loss_function": "MultiClass",
            "eval_metric": "TotalF1",
            "class_weights": "balanced weights computed from the oversampled training labels",
            "thread_count": 1
        },
        "evaluation": {
            "evaluation_design": (
            "FAST REVIEW: test-only checkpoint evaluation on an existing group-aware split"
            if FAST_REVIEW_MODE else "single group-aware train/validation/test partition"
        ),
        "fast_review_mode": bool(FAST_REVIEW_MODE),
        "train_and_validation_metrics_recomputed_in_this_run": not bool(FAST_REVIEW_MODE),
        "fusion_model_training_in_this_run": not bool(RESUME_EXISTING_FUSION_MODEL),
        "fusion_model_checkpoint_reused": bool(RESUME_EXISTING_FUSION_MODEL),
        "resolution_ablation_performed": False,
        "independent_repeated_group_aware_training_runs_performed": False,
            "cross_validation_performed": False,
            "cross_validation_folds": None,
            "historical_manuscript_protocol": "5-fold x 3-seed (15 matched observations)",
            "historical_manuscript_protocol_reproduced_by_this_notebook": False,
            "softmax_and_catboost_compared_on_identical_partitions": True,
            "reported_metrics": [
                "accuracy", "precision_macro", "recall_macro", "f1_macro",
                "precision_weighted", "recall_weighted", "f1_weighted",
                "macro_auroc_ovr"
            ],
            "test_set_role": "independent final evaluation; not used for GWO selection",
            "confusion_matrices_and_ovr_roc_curves": True
        }
    }
    with open(os.path.join(REPORTS_DIR, "experiment_config.json"), "w", encoding="utf-8") as f:
        json.dump(experiment_config, f, indent=2)
    with open(os.path.join(REPORTS_DIR, "software_environment.json"), "w", encoding="utf-8") as f:
        json.dump(package_versions, f, indent=2)

    # Hash the exact split manifest so the partition can be checked after reruns.
    manifest_path = os.path.join(REPORTS_DIR, "group_aware_split_manifest.csv")
    if os.path.isfile(manifest_path):
        digest = hashlib.sha256()
        with open(manifest_path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        with open(os.path.join(REPORTS_DIR, "split_manifest_sha256.txt"), "w", encoding="utf-8") as f:
            f.write(digest.hexdigest() + "  group_aware_split_manifest.csv\n")

    # Hash saved model artifacts so the exact reused checkpoints can be identified.
    artifact_rows = []
    for artifact_name in ("best_fusion_model.keras", "catboost_fusion_model.cbm"):
        artifact_path = os.path.join(MODEL_DIR, artifact_name)
        if os.path.isfile(artifact_path):
            h = hashlib.sha256()
            with open(artifact_path, "rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            artifact_rows.append({
                "artifact": artifact_name,
                "sha256": h.hexdigest(),
                "size_bytes": os.path.getsize(artifact_path)
            })
    with open(os.path.join(REPORTS_DIR, "model_checkpoint_sha256.json"), "w", encoding="utf-8") as f:
        json.dump({"artifacts": artifact_rows}, f, indent=2)

def save_training_history(history):
    history_df = pd.DataFrame(history.history)
    history_df.insert(0, "epoch", np.arange(1, len(history_df) + 1))
    history_df.to_csv(os.path.join(REPORTS_DIR, "fusion_training_history.csv"), index=False)

def save_split_class_counts(split_root, class_names):
    rows = []
    for split_name in ("train", "val", "test"):
        for class_name in class_names:
            folder = os.path.join(split_root, split_name, class_name)
            count = sum(
                1 for name in os.listdir(folder)
                if is_image_file(name)
            ) if os.path.isdir(folder) else 0
            rows.append({"split": split_name, "class": class_name, "image_count": int(count)})
    pd.DataFrame(rows).to_csv(
        os.path.join(REPORTS_DIR, "split_class_counts.csv"), index=False
    )

def save_classification_report_json(y_true, y_pred, class_names, split_name):
    report = classification_report(
        y_true, y_pred, labels=np.arange(len(class_names)),
        target_names=class_names, zero_division=0, output_dict=True
    )
    with open(
        os.path.join(REPORTS_DIR, f"classification_report_{split_name.lower()}.json"),
        "w", encoding="utf-8"
    ) as f:
        json.dump(report, f, indent=2)


def independently_audit_existing_group_split(class_files, split_root=SPLIT_ROOT,
                                             groups_csv=GROUPS_CSV):
    """
    Independently verify the CURRENT source images, annotation mapping, saved
    manifest, split folders, group separation, and source/copy file identity.

    Read-only: does not rebuild splits, alter files, or train models.
    Raises an exception (fail closed) if any check fails.
    """
    required_classes = {"colon_aca", "colon_n", "lung_aca", "lung_n", "lung_scc"}
    if set(class_files) != required_classes:
        raise ValueError(
            f"Expected exactly five LC25000 classes {sorted(required_classes)}; "
            f"found {sorted(class_files)}."
        )

    if not os.path.isfile(groups_csv):
        raise FileNotFoundError(f"Required group annotation CSV missing: {groups_csv}")

    groups_df = pd.read_csv(
        groups_csv,
        dtype={"stem": "string", "label": "string", "group_id": "string"}
    )
    required_columns = {"stem", "label", "group_id"}
    if not required_columns.issubset(groups_df.columns):
        raise ValueError(
            f"Group annotation CSV must contain {sorted(required_columns)}; "
            f"found {list(groups_df.columns)}."
        )

    groups_df = groups_df[list(required_columns)].copy()
    for column in ("stem", "label", "group_id"):
        groups_df[column] = groups_df[column].astype("string").str.strip()
    if groups_df.isna().any().any() or (groups_df == "").any().any():
        raise ValueError("Group annotation CSV contains null or blank required fields.")
    if groups_df.duplicated(["label", "stem"]).any():
        raise ValueError("Duplicate (label, stem) keys found in group annotation CSV.")
    if len(groups_df) != 25000:
        raise ValueError(f"Expected 25,000 annotation rows; found {len(groups_df)}.")
    annotation_counts = groups_df["label"].value_counts().to_dict()
    if any(annotation_counts.get(c, 0) != 5000 for c in required_classes):
        raise ValueError(f"Expected 5,000 annotation rows per class; found {annotation_counts}.")

    groups_per_class = groups_df.groupby("group_id")["label"].nunique()
    if (groups_per_class > 1).any():
        raise ValueError("A group_id maps to more than one class; annotation mapping is ambiguous.")
    annotation_group_count = int(groups_df["group_id"].nunique())
    if annotation_group_count != 1246:
        raise ValueError(
            f"Expected 1,246 original-tile groups from the adopted LC25000-clean mapping; "
            f"found {annotation_group_count}. Verify annotation version/provenance."
        )

    # Index all source images by (class, filename stem), and require a one-to-one match.
    source_lookup = {}
    source_counts = {}
    for class_name, paths in class_files.items():
        source_counts[class_name] = len(paths)
        for source_path in paths:
            key = (class_name, Path(source_path).stem)
            if key in source_lookup:
                raise ValueError(f"Duplicate source image key detected: {key}")
            source_lookup[key] = os.path.abspath(source_path)

    annotation_lookup = {
        (row.label, row.stem): row.group_id
        for row in groups_df.itertuples(index=False)
    }
    source_keys, annotation_keys = set(source_lookup), set(annotation_lookup)
    if source_keys != annotation_keys:
        missing_annotations = sorted(source_keys - annotation_keys)[:10]
        missing_source_images = sorted(annotation_keys - source_keys)[:10]
        raise ValueError(
            "Source dataset and annotation CSV do not match exactly. "
            f"Images without annotation examples={missing_annotations}; "
            f"annotations without source image examples={missing_source_images}."
        )
    if len(source_lookup) != 25000 or any(source_counts.get(c, 0) != 5000 for c in required_classes):
        raise ValueError(
            f"Expected 25,000 source images and 5,000 per class; found "
            f"{len(source_lookup)} and {source_counts}."
        )

    manifest_path = os.path.join(REPORTS_DIR, "group_aware_split_manifest.csv")
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(
            f"Saved group-aware split manifest is missing: {manifest_path}. "
            "FAST REVIEW cannot treat the existing split as verified."
        )
    manifest = pd.read_csv(
        manifest_path,
        dtype={
            "split": "string", "class": "string", "source_file": "string",
            "stem": "string", "group_id": "string", "copied_file": "string"
        }
    )
    required_manifest_columns = {
        "split", "class", "source_file", "stem", "group_id", "copied_file"
    }
    if not required_manifest_columns.issubset(manifest.columns):
        raise ValueError(
            f"Split manifest missing columns: "
            f"{sorted(required_manifest_columns - set(manifest.columns))}"
        )
    for column in required_manifest_columns:
        manifest[column] = manifest[column].astype("string").str.strip()
    if manifest[list(required_manifest_columns)].isna().any().any():
        raise ValueError("Split manifest contains null required fields.")
    if (manifest[list(required_manifest_columns)] == "").any().any():
        raise ValueError("Split manifest contains blank required fields.")
    if set(manifest["split"].unique()) != {"train", "val", "test"}:
        raise ValueError(f"Manifest must contain train, val, and test; got {manifest['split'].unique().tolist()}.")
    if len(manifest) != 25000:
        raise ValueError(f"Expected 25,000 manifest rows; found {len(manifest)}.")
    if manifest.duplicated(["class", "stem"]).any():
        raise ValueError("A source image occurs more than once in the split manifest.")

    manifest_keys = set(zip(manifest["class"], manifest["stem"]))
    if manifest_keys != source_keys:
        raise ValueError("Split manifest does not cover every source image exactly once.")

    split_groups = {name: set() for name in ("train", "val", "test")}
    split_counts = {name: 0 for name in ("train", "val", "test")}
    class_split_counts = {}
    source_hash_to_splits = {}
    checked_copies = 0

    for _, row in manifest.iterrows():
        class_name = row["class"]
        stem = row["stem"]
        split_name = row["split"]
        source_path = source_lookup[(class_name, stem)]
        expected_group = annotation_lookup[(class_name, stem)]
        if row["group_id"] != expected_group:
            raise ValueError(
                f"Manifest group_id mismatch for {class_name}/{stem}: "
                f"manifest={row['group_id']}, annotation={expected_group}."
            )
        if row["source_file"] != os.path.basename(source_path):
            raise ValueError(
                f"Manifest source filename mismatch for {class_name}/{stem}: "
                f"{row['source_file']} vs {os.path.basename(source_path)}."
            )

        copied_path = os.path.join(
            split_root, split_name, class_name, row["copied_file"]
        )
        if not os.path.isfile(copied_path):
            raise FileNotFoundError(f"Manifest split copy is missing: {copied_path}")

        # Confirm that the current split copy is byte-identical to its source.
        source_digest = hashlib.sha256()
        with open(source_path, "rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                source_digest.update(chunk)
        copied_digest = hashlib.sha256()
        with open(copied_path, "rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                copied_digest.update(chunk)
        source_hash = source_digest.hexdigest()
        if source_hash != copied_digest.hexdigest():
            raise ValueError(f"Split copy differs from source image: {copied_path}")

        prior_splits = source_hash_to_splits.setdefault(source_hash, set())
        prior_splits.add(split_name)
        split_groups[split_name].add(expected_group)
        split_counts[split_name] += 1
        class_split_counts[(split_name, class_name)] = (
            class_split_counts.get((split_name, class_name), 0) + 1
        )
        checked_copies += 1

    overlaps = {
        "train_val": sorted(split_groups["train"] & split_groups["val"]),
        "train_test": sorted(split_groups["train"] & split_groups["test"]),
        "val_test": sorted(split_groups["val"] & split_groups["test"])
    }
    if any(overlaps.values()):
        raise AssertionError(
            "ORIGINAL-TILE GROUP LEAKAGE DETECTED: "
            + json.dumps({k: len(v) for k, v in overlaps.items()})
        )

    duplicate_hashes = {
        digest: sorted(names)
        for digest, names in source_hash_to_splits.items()
        if len(names) > 1
    }
    if duplicate_hashes:
        raise AssertionError(
            "Byte-identical source images occur in multiple splits. "
            f"Examples: {list(duplicate_hashes.items())[:5]}"
        )

    # The manifest itself must also agree with the physical split folders.
    for split_name in ("train", "val", "test"):
        for class_name in sorted(required_classes):
            folder = os.path.join(split_root, split_name, class_name)
            if not os.path.isdir(folder):
                raise FileNotFoundError(f"Expected split/class folder missing: {folder}")
            actual_files = {
                name for name in os.listdir(folder)
                if os.path.isfile(os.path.join(folder, name)) and is_image_file(name)
            }
            expected_files = set(
                manifest.loc[
                    (manifest["split"] == split_name) &
                    (manifest["class"] == class_name), "copied_file"
                ].tolist()
            )
            if actual_files != expected_files:
                raise ValueError(
                    f"Physical folder contents disagree with manifest for "
                    f"{split_name}/{class_name}: actual={len(actual_files)}, "
                    f"manifest={len(expected_files)}."
                )

    annotation_hash = hashlib.sha256()
    with open(groups_csv, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            annotation_hash.update(chunk)
    manifest_hash = hashlib.sha256()
    with open(manifest_path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            manifest_hash.update(chunk)

    audit = {
        "audit_type": "independent_read_only_current_split_verification",
        "status": "PASS",
        "source_images": len(source_lookup),
        "source_images_by_class": source_counts,
        "annotation_rows": len(groups_df),
        "unique_original_tile_groups": annotation_group_count,
        "images_by_split": split_counts,
        "groups_by_split": {k: len(v) for k, v in split_groups.items()},
        "cross_split_group_overlap_counts": {k: len(v) for k, v in overlaps.items()},
        "cross_split_group_overlaps": overlaps,
        "annotation_mapping_matches_all_source_images": True,
        "manifest_matches_annotation_group_ids": True,
        "manifest_covers_each_source_image_once": True,
        "physical_split_folders_match_manifest": True,
        "split_copy_sha256_checks_passed": True,
        "split_copy_files_checked": checked_copies,
        "cross_split_byte_identical_image_count": 0,
        "group_annotations_sha256": annotation_hash.hexdigest(),
        "split_manifest_sha256": manifest_hash.hexdigest(),
        "model_training_performed": False,
        "limitations": [
            "The audit depends on the correctness and provenance of the LC25000-clean group_id annotations.",
            "SHA-256 detects byte-identical images, not visually similar derivatives encoded differently.",
            "The audit verifies the current split; it does not independently prove the historical augmentation-generation process."
        ]
    }
    audit_path = os.path.join(REPORTS_DIR, "concern1_independent_group_leakage_audit.json")
    with open(audit_path, "w", encoding="utf-8") as stream:
        json.dump(audit, stream, indent=2)
    print("INDEPENDENT CONCERN 1 AUDIT:", json.dumps(audit, indent=2))
    print(f"Saved independent audit: {audit_path}")
    return audit



# ------------------------- FEATURE-ENERGY RATIO CONSISTENCY AUDIT -------------------------
# These are the contribution percentages stated in the reviewer comment.
# The original raw energy measurements are not present in this notebook, so this
# verifies the arithmetic implied by the reported percentages only.
REPORTED_FEATURE_ENERGY_PERCENTAGES = {
    "component_1": 93.78,
    "component_2": 6.22
}
PREVIOUSLY_REPORTED_ENERGY_RATIO = 22.98

def audit_feature_energy_ratio(
    contribution_1_pct=REPORTED_FEATURE_ENERGY_PERCENTAGES["component_1"],
    contribution_2_pct=REPORTED_FEATURE_ENERGY_PERCENTAGES["component_2"],
    previously_reported_ratio=PREVIOUSLY_REPORTED_ENERGY_RATIO,
    raw_energy_1=None,
    raw_energy_2=None
):
    """Calculate the ratio and cross-check percentages against optional raw energies."""
    p1, p2 = float(contribution_1_pct), float(contribution_2_pct)
    if not (math.isfinite(p1) and math.isfinite(p2)) or p1 < 0 or p2 <= 0:
        raise ValueError("Feature-energy percentages must be finite; component 2 must be > 0.")
    if not math.isclose(p1 + p2, 100.0, rel_tol=0.0, abs_tol=0.02):
        raise ValueError(
            f"Reported feature-energy percentages must sum to 100%; got {p1 + p2:.4f}%."
        )

    percentage_ratio = p1 / p2
    result = {
        "reported_contribution_percentages": {
            "component_1": p1,
            "component_2": p2
        },
        "ratio_calculated_from_reported_percentages": round(percentage_ratio, 2),
        "previously_reported_ratio": float(previously_reported_ratio),
        "previous_ratio_is_consistent": bool(
            math.isclose(percentage_ratio, float(previously_reported_ratio), rel_tol=0.0, abs_tol=0.01)
        ),
        "legacy_ratio_disposition": (
            "REJECTED_AS_INCONSISTENT_WITH_REPORTED_PERCENTAGES"
            if not math.isclose(percentage_ratio, float(previously_reported_ratio), rel_tol=0.0, abs_tol=0.01)
            else "CONSISTENT"
        ),
        "corrected_ratio_for_these_percentages": f"{percentage_ratio:.2f}:1",
        "percentage_arithmetic_verified": True,
        "raw_energy_values_supplied": raw_energy_1 is not None and raw_energy_2 is not None,
        "raw_energy_values_verified": False,
        "separate_checkpoint_activation_energy_metric": {
            "status": "computed_later_from_loaded_checkpoint_on_test_split",
            "definition": "sum of squared pooled branch activations over test images",
            "must_not_be_substituted_for_legacy_feature_energy": True
        },
        "verification_note": (
            "The notebook does not contain the original raw feature-energy values or "
            "the upstream calculation that produced the percentages. The 15.08:1 result "
            "is verified from 93.78% / 6.22% only. Recompute from the original raw energy "
            "measurements before claiming that the underlying energy experiment itself "
            "has been independently reproduced."
        )
    }

    if raw_energy_1 is not None or raw_energy_2 is not None:
        if raw_energy_1 is None or raw_energy_2 is None:
            raise ValueError("Provide both raw_energy_1 and raw_energy_2, or neither.")
        e1, e2 = float(raw_energy_1), float(raw_energy_2)
        if not (math.isfinite(e1) and math.isfinite(e2)) or e1 < 0 or e2 <= 0:
            raise ValueError("Raw energies must be finite and non-negative; energy 2 must be > 0.")
        raw_total = e1 + e2
        if raw_total <= 0:
            raise ValueError("The sum of raw feature energies must be positive.")
        raw_p1, raw_p2 = 100.0 * e1 / raw_total, 100.0 * e2 / raw_total
        result["raw_energy_validation"] = {
            "component_1_energy": e1,
            "component_2_energy": e2,
            "component_1_percentage_from_raw_energy": raw_p1,
            "component_2_percentage_from_raw_energy": raw_p2,
            "ratio_from_raw_energy": e1 / e2,
            "percentages_match_reported": bool(
                math.isclose(raw_p1, p1, abs_tol=0.02) and
                math.isclose(raw_p2, p2, abs_tol=0.02)
            )
        }
        result["raw_energy_values_verified"] = result["raw_energy_validation"]["percentages_match_reported"]

    os.makedirs(REPORTS_DIR, exist_ok=True)
    audit_path = os.path.join(REPORTS_DIR, "feature_energy_ratio_audit.json")
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    pd.DataFrame([{
        "component_1_percent": p1,
        "component_2_percent": p2,
        "calculated_ratio": f"{percentage_ratio:.2f}:1",
        "previous_ratio": float(previously_reported_ratio),
        "previous_ratio_consistent": result["previous_ratio_is_consistent"],
        "raw_energy_values_verified": result["raw_energy_values_verified"]
    }]).to_csv(
        os.path.join(REPORTS_DIR, "feature_energy_ratio_audit.csv"), index=False
    )
    print(
        f"Feature-energy ratio audit: {p1:.2f}% / {p2:.2f}% = "
        f"{percentage_ratio:.2f}:1 (previously reported {previously_reported_ratio:.2f}:1)"
    )
    return result


# ------------------------- CROSS-TISSUE / CLINICAL-SCOPE AUDIT -------------------------
# The LC25000 experiment is a joint image-level classification benchmark across
# lung and colon tissue domains. It is not a clinical diagnostic validation study.
LC25000_CLASS_DOMAIN_MAP = {
    "colon_aca": "colon",
    "colon_n": "colon",
    "lung_aca": "lung",
    "lung_n": "lung",
    "lung_scc": "lung",
}

def write_clinical_scope_audit(class_names):
    """
    Record the intended methodological scope and the tissue domain represented
    by each LC25000 class. Unknown labels are retained explicitly and are not
    silently assigned to a tissue domain.
    """
    normalized = {str(name).strip().lower(): str(name) for name in class_names}
    mapped = {}
    unmapped = []
    for normalized_name, original_name in normalized.items():
        domain = LC25000_CLASS_DOMAIN_MAP.get(normalized_name)
        if domain is None:
            # Permit a transparent prefix-based mapping for equivalent folder names.
            if normalized_name.startswith("colon_"):
                domain = "colon"
            elif normalized_name.startswith("lung_"):
                domain = "lung"
            else:
                unmapped.append(original_name)
        if domain is not None:
            mapped[original_name] = domain

    report = {
        "dataset": "LC25000",
        "task_type": "joint image-level multi-class classification",
        "tissue_domains": sorted(set(mapped.values())),
        "class_to_tissue_domain": mapped,
        "unmapped_class_labels": unmapped,
        "methodological_rationale": (
            "Lung and colon images are combined to evaluate the shared feature-fusion "
            "pipeline across distinct tissue domains and the dataset's image-level "
            "histopathological classes."
        ),
        "clinical_scope": (
            "Methodological benchmark evaluation only; not a direct clinical diagnostic "
            "application, patient-level study, screening evaluation, or evidence of "
            "clinical utility."
        ),
        "interpretation_limits": [
            "The model predicts the supplied LC25000 image-level class labels.",
            "Combining tissue domains does not establish clinical transferability between them.",
            "Benchmark performance is not equivalent to patient-level diagnostic accuracy.",
            "Independent external and prospective validation is required before any clinical use.",
            "Domain-specific performance should be interpreted separately; aggregate metrics "
            "can conceal differences between lung and colon classes."
        ],
        "clinical_validation_performed": False,
        "external_multicenter_validation_performed": False
    }
    if unmapped:
        print(
            "WARNING: Some class labels could not be assigned to lung/colon tissue domains: "
            + ", ".join(unmapped)
        )
    with open(
        os.path.join(REPORTS_DIR, "clinical_scope_audit.json"),
        "w", encoding="utf-8"
    ) as f:
        json.dump(report, f, indent=2)
    print("Saved clinical-scope audit: reports/clinical_scope_audit.json")
    return report

# ------------------------- MAIN PIPELINE -------------------------
def main():
    # SAFETY GATE: this notebook defaults to a no-retraining audit/evaluation.
    # Fresh full training requires an explicit opt-in and a separate output directory.
    if not FAST_REVIEW_MODE and not RESUME_EXISTING_FUSION_MODEL and not ALLOW_FRESH_TRAINING:
        raise RuntimeError(
            "Fresh training is blocked by the safety gate. To intentionally launch a new "
            "full training run, set ALLOW_FRESH_TRAINING=True and use a NEW OUTPUT_ROOT. "
            "For the existing trained model, keep FAST_REVIEW_MODE=True, "
            "REUSE_EXISTING_GROUP_SPLIT=True, and RESUME_EXISTING_FUSION_MODEL=True."
        )
    if FAST_REVIEW_MODE and not REUSE_EXISTING_GROUP_SPLIT:
        raise RuntimeError(
            "FAST_REVIEW_MODE requires REUSE_EXISTING_GROUP_SPLIT=True. "
            "The audit mode must never create or replace the split."
        )

    start_total = time.time()
    audit_feature_energy_ratio()
    class_files = discover_classes(DATASET_ROOT)
    class_names = list(class_files.keys())
    clinical_scope = write_clinical_scope_audit(class_names)
    if not clinical_scope["class_to_tissue_domain"]:
        raise ValueError(
            "No LC25000 lung/colon tissue-domain labels were recognized. "
            "Check the dataset class-folder names before training."
        )

    print("\\nSTEP 1: Reuse or create group-aware split")
    split_dirs_exist = all(
        os.path.isdir(os.path.join(SPLIT_ROOT, split_name))
        for split_name in ("train", "val", "test")
    )
    split_audit_path = os.path.join(REPORTS_DIR, "group_leakage_audit.json")
    if FAST_REVIEW_MODE and REUSE_EXISTING_GROUP_SPLIT:
        if not split_dirs_exist:
            raise FileNotFoundError(
                "FAST_REVIEW_MODE=True but existing train/val/test split folders are missing. "
                "This no-retraining audit will not silently rebuild or replace the split."
            )
        print(
            "FAST REVIEW: reusing existing split directories; split will be independently "
            "audited against source images, LC25000-clean group annotations, manifest, "
            "physical files, and SHA-256 hashes before evaluation."
        )
    else:
        split_audit = split_original_files(class_files, SPLIT_ROOT, groups_csv=GROUPS_CSV)
        save_split_class_counts(SPLIT_ROOT, class_names)

    # Mandatory read-only verification. This replaces trust in a previously saved
    # group_leakage_audit.json and fails closed before model inference if checks fail.
    split_audit = independently_audit_existing_group_split(
        class_files, SPLIT_ROOT, GROUPS_CSV
    )
    write_reproducibility_records(class_names, split_audit)

    print("\\nSTEP 2: Training balance")
    if FAST_REVIEW_MODE:
        print("FAST REVIEW: oversampling skipped; train/validation partitions are not evaluated.")
    else:
        oversample_training_only(SPLIT_ROOT, BALANCED_TRAIN_ROOT)

    print("\\nSTEP 3: Create generators")
    if FAST_REVIEW_MODE:
        train_gen = None
        val_gen = None
        train_eval_gen = None
        test_gen = PairGenerator(create_data_generator(
            os.path.join(SPLIT_ROOT, "test"), class_names, BATCH_SIZE, shuffle=False
        ))
    else:
        train_gen = PairGenerator(create_data_generator(
            BALANCED_TRAIN_ROOT, class_names, BATCH_SIZE, shuffle=True
        ))
        val_gen = PairGenerator(create_data_generator(
            os.path.join(SPLIT_ROOT, "val"), class_names, BATCH_SIZE, shuffle=False
        ))
        test_gen = PairGenerator(create_data_generator(
            os.path.join(SPLIT_ROOT, "test"), class_names, BATCH_SIZE, shuffle=False
        ))

    class_mapping = test_gen.class_indices
    print(f"Class mapping: {class_mapping}")
    with open(os.path.join(REPORTS_DIR, "class_mapping.json"), "w", encoding="utf-8") as f:
        json.dump(class_mapping, f, indent=2)

    # IMPORTANT: resume mode deliberately preserves the saved checkpoint graph.
    # Its DenseNet201 branch was trained with the former shared [-1,1] transform.
    # The corrected build_fusion_model() now uses Keras DenseNet Caffe preprocessing
    # (RGB->BGR and ImageNet mean subtraction) and EfficientNetV2L [-1,1]. Do NOT patch preprocessing onto
    # old weights at inference: that creates a train/inference distribution shift.
    baseline_training_times = {}
    if RUN_BACKBONE_BASELINES and not FAST_REVIEW_MODE:
        print("\\nSTEP 4B: Train standalone backbone controls on the same split")
        baseline_training_times = train_and_evaluate_backbone_baselines(
            class_names, train_gen, val_gen, test_gen
        )
    else:
        print("Standalone backbone baselines skipped (disabled or FAST REVIEW mode).")

    fusion_checkpoint_path = os.path.join(MODEL_DIR, "best_fusion_model.keras")
    if RESUME_EXISTING_FUSION_MODEL:
        if not os.path.isfile(fusion_checkpoint_path):
            raise FileNotFoundError(
                "RESUME_EXISTING_FUSION_MODEL=True, but the existing checkpoint was not found: "
                f"{fusion_checkpoint_path}. Upload/copy the already-trained best_fusion_model.keras "
                "to this path. Training is intentionally NOT started automatically."
            )
        print("\\nSTEP 4: RESUME — loading existing trained fusion checkpoint; model.fit is skipped")
        model = tf.keras.models.load_model(fusion_checkpoint_path, compile=False)
        fusion_training_seconds = 0.0
        history = type("EmptyHistory", (), {"history": {}})()
        print(f"Loaded existing checkpoint: {fusion_checkpoint_path}")
        print("No fusion-model training was performed in this run.")
    else:
        print("\\nSTEP 4: Freshly train DenseNet201 + EfficientNetV2L fusion model")
        model = build_fusion_model(num_classes=len(class_names))
        model.summary()
        callbacks = [
            EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=3, min_lr=1e-6, verbose=1),
            ModelCheckpoint(
                os.path.join(MODEL_DIR, "best_fusion_model.keras"),
                monitor="val_loss", save_best_only=True, verbose=1
            )
        ]
        t0 = time.time()
        history = model.fit(
            train_gen, validation_data=val_gen, epochs=EPOCHS,
            callbacks=callbacks, verbose=1
        )
        fusion_training_seconds = time.time() - t0
        save_training_history(history)
        model.save(os.path.join(MODEL_DIR, "final_fusion_model.keras"))

        # Save training curves.
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(history.history.get("accuracy", []), label="Train")
        axes[0].plot(history.history.get("val_accuracy", []), label="Validation")
        axes[0].set_title("Fusion Model Accuracy")
        axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy"); axes[0].legend()
        axes[1].plot(history.history.get("loss", []), label="Train")
        axes[1].plot(history.history.get("val_loss", []), label="Validation")
        axes[1].set_title("Fusion Model Loss")
        axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss"); axes[1].legend()
        fig.tight_layout()
        fig.savefig(os.path.join(PLOTS_DIR, "fusion_training_curves.png"), dpi=300)
        plt.close(fig)

    print("\\nSTEP 5: Extract only the test embeddings (FAST REVIEW MODE)")
    # Build a deterministic fingerprint from ordered test filenames and labels.
    test_filepaths = list(test_gen.image_generator.filepaths)
    test_labels_expected = np.asarray(test_gen.classes, dtype=np.int64)
    checkpoint_stat = os.stat(fusion_checkpoint_path)
    test_fingerprint_payload = json.dumps(
        {
            "filepaths": test_filepaths,
            "labels": test_labels_expected.tolist(),
            "fusion_checkpoint_size": int(checkpoint_stat.st_size),
            "fusion_checkpoint_mtime_ns": int(checkpoint_stat.st_mtime_ns)
        },
        separators=(",", ":")
    ).encode("utf-8")
    test_fingerprint = hashlib.sha256(test_fingerprint_payload).hexdigest()
    test_cache_path = os.path.join(REPORTS_DIR, "test_embeddings_cache.npz")

    t0 = time.time()
    cache_loaded = False
    if FAST_REVIEW_MODE and CACHE_TEST_EMBEDDINGS and os.path.isfile(test_cache_path):
        try:
            with np.load(test_cache_path, allow_pickle=False) as cache:
                cached_fingerprint = str(cache["fingerprint"].item())
                cached_X = cache["X_test"]
                cached_y = cache["y_test"]
            if (
                cached_fingerprint == test_fingerprint
                and len(cached_X) == len(test_labels_expected)
                and np.array_equal(cached_y, test_labels_expected)
                and cached_X.ndim == 2 and cached_X.shape[1] == 128
            ):
                X_test, y_test = cached_X.astype(np.float32, copy=False), cached_y.astype(int)
                cache_loaded = True
                print("Loaded validated test-embedding cache:", test_cache_path)
        except Exception as cache_error:
            print("Test-embedding cache invalid; recomputing test embeddings:", cache_error)

    if not cache_loaded:
        X_test, y_test = extract_features(model, test_gen)
        if FAST_REVIEW_MODE and CACHE_TEST_EMBEDDINGS:
            np.savez_compressed(
                test_cache_path,
                X_test=X_test.astype(np.float32),
                y_test=y_test.astype(np.int64),
                fingerprint=np.asarray(test_fingerprint)
            )
            print("Saved test-embedding cache:", test_cache_path)

    feature_extraction_seconds = time.time() - t0
    X_train = X_val = y_train = y_val = None
    if not FAST_REVIEW_MODE:
        print("\nSTEP 5B: Extract balanced-training and validation embeddings")
        # CatBoost is fitted on the training-only balanced partition. Validation and
        # test partitions remain untouched and are never oversampled.
        train_feature_gen = PairGenerator(create_data_generator(
            BALANCED_TRAIN_ROOT, class_names, BATCH_SIZE, shuffle=False
        ))
        t_train = time.time()
        X_train, y_train = extract_features(model, train_feature_gen)
        train_embedding_seconds = time.time() - t_train
        t_val = time.time()
        X_val, y_val = extract_features(model, val_gen)
        validation_embedding_seconds = time.time() - t_val
        if len(X_train) != len(y_train) or len(X_val) != len(y_val):
            raise RuntimeError("Training/validation embedding-label count mismatch.")
        print("Balanced training embeddings:", X_train.shape)
        print("Validation embeddings:", X_val.shape)
    else:
        train_embedding_seconds = 0.0
        validation_embedding_seconds = 0.0
    print("Test embedding shape:", X_test.shape, "| cache_loaded:", cache_loaded)
    assert X_test.ndim == 2 and X_test.shape[1] == 128, (
        f"Expected 128-D learned fusion embeddings; got {X_test.shape}"
    )
    with open(os.path.join(REPORTS_DIR, "fusion_dimensionality.json"), "w", encoding="utf-8") as f:
        json.dump({
            "densenet201_global_average_pool_dim": 1920,
            "efficientnetv2l_global_average_pool_dim": 1280,
            "concatenated_fusion_dim": 3200,
            "learned_fusion_embedding_dim": 128,
            "catboost_input_dim": int(X_test.shape[1])
        }, f, indent=2)
    preprocessing_report = {
        "resolution_methodology": {
            "input_resolution": [int(IMAGE_SIZE[0]), int(IMAGE_SIZE[1])],
            "selection_basis": (
                "A compute-budget choice for the already-completed dual-backbone run; "
                "it is not justified as an optimal histopathology resolution."
            ),
            "claim_boundary": (
                "The selected resolution is not asserted to be empirically "
                "optimal; no resolution-ablation result is implied."
            ),
            "recognized_limitation": (
                "Downsampling to 64x64 can remove fine cellular and tissue "
                "morphological details and may reduce the benefit of "
                "ImageNet-pretrained feature extraction."
            ),
            "architecture_changed": False,
            "resolution_changed": False,
            "recommended_future_validation": (
                "A 64x64 versus 128x128 versus 224x224 ablation requires separate "
                "training runs and is deliberately NOT executed in resume/audit mode. "
                "Do not claim 64x64 is optimal or equivalent to higher resolutions."
            ),
            "ablation_protocol": {
                "status": "NOT_PERFORMED_REQUIRES_NEW_TRAINING",
                "resolutions": [[64, 64], [128, 128], [224, 224]],
                "controls": [
                    "identical group-aware train/validation/test manifest",
                    "identical class order and training-only balancing policy",
                    "same pretrained backbones, fusion head, optimizer and stopping rule",
                    "same random seeds across resolutions (at least 3 seeds recommended)",
                    "select hyperparameters on validation only; evaluate test once",
                    "report macro-F1, accuracy, macro-AUROC, per-class recall, training time and peak GPU memory"
                ],
                "interpretation": "Until this experiment is run, 64x64 is a compute-budget limitation, not a validated resolution choice."
            }
        },
        "decode_color_mode": "RGB",
        "resize_target": list(IMAGE_SIZE),
        "resize_interpolation": "bilinear",
        "generator_dtype": "float32",
        "generator_pixel_range": [0, 255],
        "generator_rescaling": None,
        "additional_dataset_augmentation": False,
        "densenet201": {
            "weights": "ImageNet",
            "include_top": False,
            "preprocessing": "Keras DenseNet Caffe mode: RGB [0,255] -> BGR, then subtract BGR ImageNet means [103.939,116.779,123.68]",
            "model_input_range": "BGR mean-centered; not [-1,1]",
            "implementation_for_new_training": "Registered DenseNetCaffePreprocess layer: tf.reverse(..., axis=-1) then subtract [103.939,116.779,123.68]",
            "existing_checkpoint_note": "If RESUME_EXISTING_FUSION_MODEL=True, the loaded checkpoint retains its originally saved [-1,1] DenseNet branch preprocessing; this audit does not rewrite its graph or weights."
        },
        "efficientnetv2l": {
            "weights": "ImageNet",
            "include_top": False,
            "include_preprocessing": False,
            "preprocessing": "Explicit Rescaling(scale=1/127.5, offset=-1); include_preprocessing=False",
            "model_input_range": [-1, 1]
        }
    }
    with open(os.path.join(REPORTS_DIR, "preprocessing_audit.json"), "w", encoding="utf-8") as f:
        json.dump(preprocessing_report, f, indent=2)

    # Inspect the actually loaded checkpoint graph. This distinguishes the
    # preprocessing used by the already-trained weights from the corrected
    # preprocessing definition intended for a future training run.
    def _walk_layers(root_model, prefix=""):
        rows = []
        for layer in getattr(root_model, "layers", []):
            layer_name = f"{prefix}/{layer.name}" if prefix else layer.name
            try:
                cfg = layer.get_config()
            except Exception:
                cfg = {}
            row = {"name": layer_name, "class_name": layer.__class__.__name__}
            for key in ("scale", "offset", "mean", "variance"):
                if key in cfg:
                    value = cfg[key]
                    if isinstance(value, (list, tuple)):
                        value = list(value)
                    row[key] = value
            rows.append(row)
            if hasattr(layer, "layers") and layer is not root_model:
                rows.extend(_walk_layers(layer, layer_name))
        return rows

    checkpoint_preprocessing_audit = {
        "checkpoint_path": fusion_checkpoint_path,
        "checkpoint_reused_without_weight_updates": bool(RESUME_EXISTING_FUSION_MODEL),
        "checkpoint_layer_preprocessing_inventory": _walk_layers(model),
        "new_training_preprocessing_definition": {
            "densenet201": "Keras Caffe: RGB-to-BGR, subtract [103.939,116.779,123.68]",
            "efficientnetv2l": "include_preprocessing=False; scale [0,255] to [-1,1]"
        },
        "critical_interpretation": (
            "The loaded checkpoint retains the preprocessing graph serialized during its original training. "
            "The corrected DenseNetCaffePreprocess layer is used only when building a new model. "
            "Do not alter inference preprocessing for existing weights."
        )
    }
    with open(os.path.join(REPORTS_DIR, "checkpoint_preprocessing_audit.json"), "w", encoding="utf-8") as f:
        json.dump(checkpoint_preprocessing_audit, f, indent=2, default=str)

    catboost_checkpoint_path = os.path.join(MODEL_DIR, "catboost_fusion_model.cbm")
    if FAST_REVIEW_MODE and not os.path.isfile(catboost_checkpoint_path):
        raise FileNotFoundError(
            "FAST_REVIEW_MODE requires the existing catboost_fusion_model.cbm. "
            "Training/GWO is disabled in fast mode; restore the checkpoint or disable FAST_REVIEW_MODE intentionally."
        )
    if (FAST_REVIEW_MODE or RESUME_EXISTING_FUSION_MODEL) and os.path.isfile(catboost_checkpoint_path):
        print("\nSTEP 6-7: RESUME — loading existing CatBoost model; GWO and CatBoost fitting are skipped")
        cat_model = CatBoostClassifier()
        cat_model.load_model(catboost_checkpoint_path)
        gwo_seconds = 0.0
        catboost_training_seconds = 0.0
        print(f"Loaded existing CatBoost checkpoint: {catboost_checkpoint_path}")
    else:
        print("\\nSTEP 6: GWO tunes CatBoost using validation macro-F1")
        classes = np.arange(len(class_names))
        class_weights_array = compute_class_weight(
            class_weight="balanced", classes=classes, y=y_train
        )
        class_weights = {int(c): float(w) for c, w in zip(classes, class_weights_array)}

        def objective(params):
            learning_rate = float(params[0])
            depth = int(np.clip(round(params[1]), 4, 10))
            l2_leaf_reg = float(params[2])
            candidate = CatBoostClassifier(
                iterations=CATBOOST_ITERATIONS,
                learning_rate=learning_rate,
                depth=depth,
                l2_leaf_reg=l2_leaf_reg,
                loss_function="MultiClass",
                eval_metric="TotalF1",
                class_weights=class_weights,
                random_seed=SEED,
                thread_count=1,
                verbose=False,
                allow_writing_files=False
            )
            candidate.fit(X_train, y_train)
            pred = np.asarray(candidate.predict(X_val)).reshape(-1).astype(int)
            return 1.0 - f1_score(y_val, pred, average="macro", zero_division=0)

        t0 = time.time()
        best_pos, best_objective = gwo(
            objective, bounds=[(0.01, 0.2), (4, 10), (1, 10)],
            num_agents=GWO_AGENTS, max_iter=GWO_ITERS
        )
        gwo_seconds = time.time() - t0
        pd.DataFrame(GWO_TRACE).to_csv(
            os.path.join(REPORTS_DIR, "gwo_search_trace.csv"), index=False
        )
        best_lr = float(best_pos[0])
        best_depth = int(np.clip(round(best_pos[1]), 4, 10))
        best_l2 = float(best_pos[2])
        selected_catboost_config = {
            "learning_rate": best_lr,
            "depth": best_depth,
            "l2_leaf_reg": best_l2,
            "iterations": int(CATBOOST_ITERATIONS),
            "random_seed": int(SEED),
            "thread_count": 1,
            "validation_macro_f1_at_selection": float(1.0 - best_objective),
            "selection_metric": "macro-F1",
            "selection_split": "validation",
            "test_split_used_for_selection": False
        }
        with open(os.path.join(REPORTS_DIR, "selected_catboost_config.json"), "w", encoding="utf-8") as f:
            json.dump(selected_catboost_config, f, indent=2)
        print(
            f"Best GWO parameters: learning_rate={best_lr:.5f}, "
            f"depth={best_depth}, l2_leaf_reg={best_l2:.4f}; "
            f"validation macro-F1 objective={1-best_objective:.4f}"
        )

        print("\\nSTEP 7: Fit final CatBoost model on training embeddings")
        cat_model = CatBoostClassifier(
            iterations=CATBOOST_ITERATIONS,
            learning_rate=best_lr,
            depth=best_depth,
            l2_leaf_reg=best_l2,
            loss_function="MultiClass",
            eval_metric="TotalF1",
            class_weights=class_weights,
            random_seed=SEED,
            thread_count=1,
            verbose=100,
            allow_writing_files=False
        )
        t0 = time.time()
        cat_model.fit(X_train, y_train)
        catboost_training_seconds = time.time() - t0
        cat_model.save_model(os.path.join(MODEL_DIR, "catboost_fusion_model.cbm"))

    print("\nSTEP 8: Compare Softmax and CatBoost on identical train/validation/test partitions")
    # Step 8 is the paired classifier comparison. Both classifiers must receive
    # predictions for the same ordered images and the same ground-truth labels.
    # Train metrics describe the training-only oversampled set; validation and
    # test metrics use the untouched group-aware partitions.
    if FAST_REVIEW_MODE:
        evaluation_sets = (("Test", test_gen, X_test, y_test),)
        print("FAST REVIEW: evaluating the independent test split only.")
    else:
        evaluation_sets = (
            ("Validation", val_gen, X_val, y_val),
            ("Test", test_gen, X_test, y_test)
        )
    comparison_rows = []
    catboost_results = []
    paired_evaluation_details = []

    for split_name, generator, X, y_cat in evaluation_sets:
        y_cat = np.asarray(y_cat).astype(int).reshape(-1)
        if len(X) != len(y_cat):
            raise RuntimeError(
                f"Feature/label count mismatch on {split_name}: {len(X)} embeddings "
                f"versus {len(y_cat)} labels. Step 8 comparison aborted."
            )

        t0 = time.time()
        softmax_cache_path = os.path.join(REPORTS_DIR, "test_softmax_cache.npz")
        softmax_cache_loaded = False
        if FAST_REVIEW_MODE and split_name == "Test" and os.path.isfile(softmax_cache_path):
            try:
                with np.load(softmax_cache_path, allow_pickle=False) as cache:
                    cached_fp = str(cache["fingerprint"].item())
                    cached_prob = cache["probabilities"]
                    cached_labels = cache["labels"]
                if (
                    cached_fp == test_fingerprint
                    and np.array_equal(cached_labels, y_cat)
                    and cached_prob.shape == (len(y_cat), len(class_names))
                ):
                    softmax_probabilities = cached_prob.astype(np.float32, copy=False)
                    y_softmax = cached_labels.astype(int)
                    softmax_cache_loaded = True
                    print("Loaded validated Softmax test-prediction cache.")
            except Exception as cache_error:
                print("Softmax cache invalid; recomputing:", cache_error)

        if not softmax_cache_loaded:
            softmax_probabilities, y_softmax = predict_softmax(model, generator)
            y_softmax = np.asarray(y_softmax).astype(int).reshape(-1)
            if FAST_REVIEW_MODE and split_name == "Test":
                np.savez_compressed(
                    softmax_cache_path,
                    probabilities=np.asarray(softmax_probabilities, dtype=np.float32),
                    labels=y_softmax.astype(np.int64),
                    fingerprint=np.asarray(test_fingerprint)
                )
                print("Saved Softmax test-prediction cache.")

        softmax_prediction_seconds = time.time() - t0

        if len(softmax_probabilities) != len(y_cat) or not np.array_equal(y_softmax, y_cat):
            raise RuntimeError(
                f"Sample-order/label mismatch between Softmax and CatBoost on {split_name}. "
                "Step 8 comparison aborted to prevent an invalid paired comparison."
            )

        softmax_predictions = np.argmax(softmax_probabilities, axis=1)
        softmax_result = score_model(
            y_softmax, softmax_predictions, softmax_probabilities,
            f"Softmax {split_name}", class_names, save_artifacts=False
        )
        save_classification_report_json(
            y_softmax, softmax_predictions, class_names,
            f"softmax_{split_name.lower()}"
        )

        t0 = time.time()
        catboost_probabilities = cat_model.predict_proba(X)
        catboost_prediction_seconds = time.time() - t0
        if catboost_probabilities.shape != softmax_probabilities.shape:
            raise RuntimeError(
                f"Probability shape mismatch on {split_name}: Softmax "
                f"{softmax_probabilities.shape}, CatBoost {catboost_probabilities.shape}."
            )
        catboost_predictions = np.argmax(catboost_probabilities, axis=1)
        catboost_result = score_model(
            y_cat, catboost_predictions, catboost_probabilities,
            f"CatBoost {split_name}", class_names, save_artifacts=(split_name != "Train")
        )
        save_classification_report_json(
            y_cat, catboost_predictions, class_names,
            f"catboost_{split_name.lower()}"
        )
        catboost_result["prediction_seconds"] = catboost_prediction_seconds
        catboost_results.append(catboost_result)

        row = {
            "split": split_name,
            "samples": int(len(y_cat)),
            "same_samples_and_labels": True,
            "softmax_prediction_seconds": float(softmax_prediction_seconds),
            "catboost_prediction_seconds": float(catboost_prediction_seconds)
        }
        # Retain the complete paired metric set, not accuracy alone.
        for metric in (
            "accuracy", "precision_macro", "recall_macro", "f1_macro",
            "precision_weighted", "recall_weighted", "f1_weighted", "macro_auroc_ovr"
        ):
            row[f"softmax_{metric}"] = float(softmax_result[metric])
            row[f"catboost_{metric}"] = float(catboost_result[metric])
            row[f"catboost_minus_softmax_{metric}"] = float(
                catboost_result[metric] - softmax_result[metric]
            )

        comparison_rows.append(row)
        paired_evaluation_details.append({
            "split": split_name,
            "samples": int(len(y_cat)),
            "same_ordered_labels": True,
            "softmax_prediction_seconds": float(softmax_prediction_seconds),
            "catboost_prediction_seconds": float(catboost_prediction_seconds)
        })

    # Save paired test predictions with filename and original-tile group_id.
    # This enables cluster/group-level uncertainty analysis without retraining.
    test_filenames = list(test_gen.filenames)
    if len(test_filenames) != len(y_cat):
        raise RuntimeError(
            f"Test filename/prediction count mismatch: {len(test_filenames)} vs {len(y_cat)}."
        )

    manifest_path = os.path.join(REPORTS_DIR, "group_aware_split_manifest.csv")
    manifest_test = pd.read_csv(
        manifest_path,
        dtype={"split": "string", "class": "string", "copied_file": "string", "group_id": "string"}
    )
    manifest_test = manifest_test.loc[manifest_test["split"] == "test"].copy()
    manifest_lookup = {
        (str(row["class"]), str(row["copied_file"])): str(row["group_id"])
        for _, row in manifest_test.iterrows()
    }

    test_classes, test_basenames = [], []
    for filename in test_filenames:
        normalized = str(filename).replace("\\\\", "/")
        parts = normalized.split("/")
        if len(parts) < 2:
            raise RuntimeError(f"Unexpected test generator filename format: {filename}")
        test_classes.append(parts[-2])
        test_basenames.append(parts[-1])

    test_group_ids = []
    for cls_name, basename in zip(test_classes, test_basenames):
        key = (cls_name, basename)
        if key not in manifest_lookup:
            raise RuntimeError(
                f"Test sample missing from group-aware manifest: class={cls_name}, file={basename}"
            )
        test_group_ids.append(manifest_lookup[key])

    paired_test_predictions = pd.DataFrame({
        "sample_index_in_test_generator": np.arange(len(y_cat), dtype=int),
        "filename": test_filenames,
        "class_folder": test_classes,
        "group_id": test_group_ids,
        "y_true_index": np.asarray(y_cat, dtype=int),
        "y_true_class": [class_names[int(v)] for v in y_cat],
        "softmax_prediction_index": np.asarray(softmax_predictions, dtype=int),
        "softmax_prediction_class": [class_names[int(v)] for v in softmax_predictions],
        "catboost_prediction_index": np.asarray(catboost_predictions, dtype=int),
        "catboost_prediction_class": [class_names[int(v)] for v in catboost_predictions]
    })
    paired_test_predictions.to_csv(
        os.path.join(REPORTS_DIR, "paired_test_predictions_softmax_catboost.csv"), index=False
    )

    # Paired uncertainty analysis on the SAME test images (no model retraining).
    # Report both image-level and group-cluster bootstrap intervals. The latter
    # resamples original-tile groups as clusters, retaining all images in each
    # selected group. Neither interval replaces repeated independent training runs.
    y_test_arr = np.asarray(y_cat, dtype=int)
    sm_test_arr = np.asarray(softmax_predictions, dtype=int)
    cb_test_arr = np.asarray(catboost_predictions, dtype=int)
    group_arr = np.asarray(test_group_ids, dtype=str)
    observed_delta = float(np.mean(cb_test_arr == y_test_arr) - np.mean(sm_test_arr == y_test_arr))
    rng_ci = np.random.default_rng(SEED)
    n_test = len(y_test_arr)
    boot_delta = np.empty(2000, dtype=float)
    for b in range(len(boot_delta)):
        idx = rng_ci.integers(0, n_test, size=n_test)
        boot_delta[b] = np.mean(cb_test_arr[idx] == y_test_arr[idx]) - np.mean(sm_test_arr[idx] == y_test_arr[idx])

    unique_test_groups = np.unique(group_arr)
    if len(unique_test_groups) < 2:
        raise RuntimeError("Group-level bootstrap requires at least two test groups.")
    group_to_indices = {
        group_id: np.flatnonzero(group_arr == group_id)
        for group_id in unique_test_groups
    }
    group_boot_delta = np.empty(2000, dtype=float)
    for b in range(len(group_boot_delta)):
        sampled_groups = rng_ci.choice(unique_test_groups, size=len(unique_test_groups), replace=True)
        idx = np.concatenate([group_to_indices[group_id] for group_id in sampled_groups])
        group_boot_delta[b] = (
            np.mean(cb_test_arr[idx] == y_test_arr[idx]) -
            np.mean(sm_test_arr[idx] == y_test_arr[idx])
        )
    try:
        from scipy.stats import binomtest
        sm_correct = sm_test_arr == y_test_arr
        cb_correct = cb_test_arr == y_test_arr
        cb_only = int(np.sum(cb_correct & ~sm_correct))
        sm_only = int(np.sum(sm_correct & ~cb_correct))
        discordant = cb_only + sm_only
        mcnemar_exact_p = float(binomtest(min(cb_only, sm_only), discordant, 0.5).pvalue) if discordant else 1.0
    except Exception as exc:
        cb_only = sm_only = None
        mcnemar_exact_p = None
        mcnemar_note = str(exc)
    else:
        mcnemar_note = "Exact two-sided binomial test on discordant paired correctness outcomes."
    paired_test_statistics = {
        "test_samples": int(n_test),
        "catboost_minus_softmax_accuracy_difference": observed_delta,
        "paired_bootstrap_95_percent_ci": [float(v) for v in np.quantile(boot_delta, [0.025, 0.975])],
        "bootstrap_replicates": int(len(boot_delta)),
        "bootstrap_seed": int(SEED),
        "image_level_bootstrap_95_percent_ci": [float(v) for v in np.quantile(boot_delta, [0.025, 0.975])],
        "test_original_tile_groups": int(len(unique_test_groups)),
        "group_cluster_bootstrap_95_percent_ci": [
            float(v) for v in np.quantile(group_boot_delta, [0.025, 0.975])
        ],
        "group_cluster_bootstrap_replicates": int(len(group_boot_delta)),
        "group_cluster_bootstrap_unit": "original-tile group_id; all test images in each sampled group retained",
        "catboost_only_correct": cb_only,
        "softmax_only_correct": sm_only,
        "mcnemar_exact_two_sided_p": mcnemar_exact_p,
        "mcnemar_note": mcnemar_note,
        "interpretation_limit": "Both image-level and original-tile group-cluster bootstrap quantify uncertainty on this fixed test split only; neither substitutes for repeated independent group-aware training runs or external validation."
    }
    with open(os.path.join(REPORTS_DIR, "paired_test_uncertainty.json"), "w", encoding="utf-8") as f:
        json.dump(paired_test_statistics, f, indent=2)

    comparison_path = os.path.join(REPORTS_DIR, "softmax_catboost_accuracy_comparison.csv")
    pd.DataFrame(comparison_rows).to_csv(comparison_path, index=False)

    # Preserve the existing model_metrics.csv as the CatBoost split metrics table.
    results = catboost_results

    # A cross-validation score cannot be inferred from this notebook: the supplied
    # experiment uses one group-aware train/validation/test partition, not K-fold CV.
    evaluation_audit = {
        "evaluation_design": (
            "FAST REVIEW: test-only checkpoint evaluation on an existing group-aware split"
            if FAST_REVIEW_MODE else "single group-aware train/validation/test partition"
        ),
        "fast_review_mode": bool(FAST_REVIEW_MODE),
        "train_and_validation_metrics_recomputed_in_this_run": not bool(FAST_REVIEW_MODE),
        "cross_validation_performed": False,
        "cross_validation_results_present": False,
        "softmax_and_catboost_use_identical_split_samples": True,
        "paired_split_checks": paired_evaluation_details,
        "comparison_file": "softmax_catboost_accuracy_comparison.csv",
        "comparison_metrics": [
            "accuracy", "precision_macro", "recall_macro", "f1_macro",
            "precision_weighted", "recall_weighted", "f1_weighted", "macro_auroc_ovr"
        ],
        "softmax_reports": [
            f"classification_report_softmax_{name}.json"
            for name in (("test",) if FAST_REVIEW_MODE else ("train", "validation", "test"))
        ],
        "catboost_reports": [
            f"classification_report_catboost_{name}.json"
            for name in (("test",) if FAST_REVIEW_MODE else ("train", "validation", "test"))
        ],
        "historical_paper_and_supplementary_values_located": True,
        "historical_raw_fold_level_outputs_available_for_recalculation": False,
        "historical_controlled_protocol_as_reported": {
            "design": "Stratified 5-fold cross-validation on the development pool, repeated with 3 seeds",
            "matched_observations": 15,
            "softmax_accuracy_mean": 0.965390,
            "catboost_accuracy_mean": 0.939048,
            "softmax_minus_catboost_accuracy_difference": 0.026343,
            "difference_95_percent_ci": [0.023525, 0.029161],
            "paired_t_test_p": 1.039e-11,
            "wilcoxon_p": 0.000061,
            "cohen_dz": 5.177,
            "source_documents": [
                "Reviewer_Corrected_Paper_FINAL_All_Corrections_Highlighted.docx",
                "Supplementary_Material_Completed(2).docx"
            ]
        },
        "historical_single_run_test_accuracies_as_reported": {
            "softmax_test_accuracy": 0.9741,
            "catboost_test_accuracy": 0.9531,
            "softmax_validation_accuracy": 0.9707,
            "catboost_validation_accuracy": 0.9555,
            "source_table": "Supplementary Table S5 / single-run diagnostic performance by evaluation state"
        },
        "historical_results_recomputed_from_raw_fold_outputs": False,
        "current_notebook_reproduces_historical_15_run_protocol": False,
        "interpretation": (
            "The manuscript and supplementary material report two distinct result sets: "
            "15 matched observations from 5-fold cross-validation repeated with 3 seeds, "
            "and a separate single-run validation/test diagnostic table. The reported "
            "15-run means are Softmax 96.5390% and CatBoost 93.9048%, a 2.6343 percentage- "
            "point difference. The separate single-run test values are 97.41% and 95.31%. "
            "These are different evaluation summaries and must not be pooled or compared "
            "as if they were the same run. The current notebook intentionally executes one "
            "group-aware train/validation/test holdout; it does not reproduce the historical "
            "5-fold x 3-seed experiment. Historical values were transcribed from the located "
            "documents but could not be independently recalculated without fold-level raw "
            "predictions or run outputs."
        )
    }
    with open(os.path.join(REPORTS_DIR, "softmax_catboost_evaluation_audit.json"),
              "w", encoding="utf-8") as f:
        json.dump(evaluation_audit, f, indent=2)

    # Explicitly document that the training metrics use the oversampled training
    # distribution, while validation and test metrics use untouched group splits.
    with open(os.path.join(REPORTS_DIR, "evaluation_protocol.txt"), "w", encoding="utf-8") as f:
        f.write(
            "Train metrics are computed on the training-only oversampled directory.\n"
            "Validation and test metrics are computed on the untouched group-aware splits.\n"
            "GWO selects CatBoost hyperparameters using validation macro-F1 only.\n"
            "The test split is not used for model selection or hyperparameter tuning.\n"
            "The reported validation score is a tuning score and should not be treated as an independent final estimate.\n"
        )

    metrics_path = os.path.join(REPORTS_DIR, "model_metrics.csv")
    fieldnames = list(results[0].keys())
    with open(metrics_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    timing = [
        {"stage": "fusion_model_training", "seconds": fusion_training_seconds},
        *[{"stage": f"{name}_standalone_baseline_training", "seconds": seconds} for name, seconds in baseline_training_times.items()],
        {"stage": "feature_extraction_all_splits", "seconds": feature_extraction_seconds},
        {"stage": "gwo_search", "seconds": gwo_seconds},
        {"stage": "catboost_training", "seconds": catboost_training_seconds},
        {"stage": "total_pipeline", "seconds": time.time() - start_total}
    ]
    timing_path = os.path.join(REPORTS_DIR, "timing_summary.csv")
    with open(timing_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["stage", "seconds"])
        writer.writeheader()
        writer.writerows(timing)


    # Consolidated reviewer-point status. This is an evidence/status report,
    # not a claim that all reviewer concerns are experimentally eliminated.
    reviewer_status = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "execution_mode": "FAST_REVIEW_EXISTING_CHECKPOINTS" if FAST_REVIEW_MODE else "FULL_FRESH_TRAINING_AND_EVALUATION",
        "model_retraining_performed": bool(fusion_training_seconds > 0),
        "gwo_performed": bool(gwo_seconds > 0),
        "catboost_refitting_performed": bool(catboost_training_seconds > 0),
        "reviewer_concerns": {
            "1_dataset_augmentation_leakage": {
                "status": "PASS_WITH_ANNOTATION_PROVENANCE_QUALIFICATION",
                "evidence_file": "concern1_independent_group_leakage_audit.json",
                "required_caveat": (
                    "Depends on LC25000-clean group_id correctness; byte hashes do not detect "
                    "visually similar differently encoded derivatives; historical augmentation "
                    "generation was not independently reproduced."
                )
            },
            "2_3200d_fusion_architecture": {
                "status": "IMPLEMENTATION_DIMENSIONS_ASSERTED_AND_REPORTED",
                "evidence_file": "fusion_dimensionality.json",
                "expected_dimensions": "1920 + 1280 = 3200 -> learned 128-D embedding -> 5 classes",
                "note": "Loaded checkpoint layer inventory should be checked against the architecture description."
            },
            "3_backbone_preprocessing": {
                "status": "DOCUMENTED_AND_CHECKPOINT_GRAPH_INSPECTED",
                "evidence_files": [
                    "preprocessing_audit.json",
                    "checkpoint_preprocessing_audit.json"
                ],
                "note": (
                    "The existing checkpoint's serialized preprocessing is authoritative for inference. "
                    "The preprocessing used by a newly constructed model must not be confused with "
                    "the preprocessing embedded in the already-trained checkpoint."
                )
            },
            "4_64x64_resolution": {
                "status": "SCIENTIFIC_RATIONALE_DOCUMENTED_ABLATION_NOT_PERFORMED",
                "evidence_file": "preprocessing_audit.json",
                "required_caveat": (
                    "64x64 is a compute-budget choice, not demonstrated optimal; no 64/128/224 "
                    "resolution ablation was performed."
                )
            },
            "5_validation_and_reproducibility": {
                "status": "AUDIT_TRAIL_IMPROVED_SINGLE_SPLIT_LIMITATIONS_REMAIN",
                "evidence_files": [
                    "concern1_independent_group_leakage_audit.json",
                    "experiment_config.json",
                    "software_environment.json",
                    "softmax_catboost_evaluation_audit.json",
                    "paired_test_predictions_softmax_catboost.csv",
                    "paired_test_uncertainty.json"
                ],
                "required_caveat": (
                    "This execution does not create repeated independent training runs, "
                    "cross-validation, or external multicentre validation."
                )
            },
            "6_feature_energy_ratio": {
                "status": "PERCENTAGE_ARITHMETIC_CORRECTED_RAW_ORIGINAL_ENERGY_NOT_REPRODUCED",
                "evidence_file": "feature_energy_ratio_audit.json",
                "paper_action": (
                    "93.78% / 6.22% implies 15.08:1. Remove the inconsistent 22.98:1 claim. "
                    "If raw energy measurements and their original formula cannot be recovered, "
                    "report the ratio only as arithmetic derived from the stated percentages, "
                    "or omit the ratio and disclose that the original energy calculation is unavailable."
                )
            },
            "7_lung_colon_clinical_scope": {
                "status": "CROSS_TISSUE_IMAGE_LEVEL_BENCHMARK_SCOPE_CLARIFIED",
                "evidence_file": "clinical_scope_audit.json",
                "required_caveat": (
                    "Not a patient-level clinical diagnostic, screening, or clinical-utility validation."
                )
            },
            "9_conclusions_strength_vs_evidence": {
                "status": "CONCLUSIONS_LIMITED_TO_IMAGE_LEVEL_SINGLE_DATASET_EVIDENCE",
                "evidence_file": "conclusion_claim_evidence_matrix.json",
                "required_caveat": "No clinical deployment, patient-level diagnostic, causal, external-generalization, or clinical-utility claim is supported by this LC25000 image-level experiment."
            },
            "10_preliminary_backbone_accuracy_inconsistency": {
                "status": "SAME_RUN_STANDALONE_BASELINES_TRAINED_AND_TESTED" if RUN_BACKBONE_BASELINES and not FAST_REVIEW_MODE else "NOT_RUN",
                "evidence_files": ["standalone_backbone_baseline_test_metrics.csv", "backbone_baseline_protocol.json"],
                "required_caveat": "Use only same-run test metrics on the identical group-aware test partition. Preliminary values from different splits, preprocessing, checkpoints, or evaluation protocols must be labeled separately or removed from direct comparison."
            },
            "8_softmax_catboost_accuracy_tables": {
                "status": "CURRENT_SAME_TEST_SET_COMPARISON_REPORTED_HISTORICAL_PROTOCOLS_DISTINGUISHED",
                "evidence_files": [
                    "softmax_catboost_accuracy_comparison.csv",
                    "paired_test_predictions_softmax_catboost.csv",
                    "softmax_catboost_evaluation_audit.json"
                ],
                "note": (
                    "Use the current same-test-set metrics for the current holdout table. "
                    "Historical cross-validation and historical single-run values are distinct "
                    "protocols and must not be silently replaced or mixed. Raw historical fold-level "
                    "predictions are unavailable for independent recalculation."
                )
            }
        }
    }
    with open(os.path.join(REPORTS_DIR, "reviewer_concern_status.json"), "w", encoding="utf-8") as f:
        json.dump(reviewer_status, f, indent=2)

    conclusion_claim_matrix = {
        "supported_claims": [
            "The trained models classify the five LC25000 image-level labels under the specified group-aware holdout protocol.",
            "The current test-set metrics describe performance on this dataset split and this 64x64 preprocessing configuration.",
            "Standalone backbone, fusion Softmax, and CatBoost results are directly comparable only when generated in this same run on the same ordered test samples."
        ],
        "claims_not_supported": [
            "Clinical diagnostic accuracy or readiness for clinical deployment.",
            "Patient-level generalization or performance on external hospitals, scanners, stains, or populations.",
            "Causal explanation of model decisions or clinical benefit.",
            "Optimality of 64x64 input resolution.",
            "General superiority of fusion or CatBoost beyond this fixed experiment without repeated independent group-aware runs."
        ],
        "required_manuscript_language": "The findings provide an image-level proof-of-concept evaluation on the LC25000 benchmark. Results should not be interpreted as patient-level diagnostic performance or evidence of clinical utility. Further external validation and repeated group-aware experiments are required.",
        "test_metrics_must_be_reported_from": "model_metrics.csv and standalone_backbone_baseline_test_metrics.csv generated by this execution",
        "historical_or_preliminary_values": "Do not merge into the current-run comparison table unless their split, sample identities, preprocessing, checkpoint, and evaluation protocol are independently documented and matched."
    }
    with open(os.path.join(REPORTS_DIR, "conclusion_claim_evidence_matrix.json"), "w", encoding="utf-8") as f:
        json.dump(conclusion_claim_matrix, f, indent=2)

    print("\\nSaved outputs:")
    print(f"  Metrics CSV: {metrics_path}")
    print(f"  Timing CSV:  {timing_path}")
    print(f"  Plots:       {PLOTS_DIR}")
    print(f"  Models:      {MODEL_DIR}")
    print("\\nPipeline completed successfully.")

if __name__ == "__main__":
    main()
