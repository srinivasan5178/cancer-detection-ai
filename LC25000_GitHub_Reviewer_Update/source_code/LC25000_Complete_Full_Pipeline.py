# FInal code

"""
LC25000 complete image-classification pipeline
==================================================================
It requires real images and derives every metric from model outputs.

Configure DATASET_ROOT before running.
No patient/parent identifiers are inferred from LC25000 filenames. In the
absence of patient metadata or an augmentation lineage manifest, this version
uses SHA-256 exact-duplicate clusters as conservative split groups only.
This does NOT establish patient-level independence.

Outputs: reports/, plots/, models/, split_manifest.csv and ZIP archive.
"""

from __future__ import annotations
import os, re, gc, json, time, random, hashlib, platform, sys, zipfile, warnings
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, roc_auc_score, roc_curve, auc
)
from sklearn.preprocessing import StandardScaler, MinMaxScaler, Normalizer, label_binarize
from catboost import CatBoostClassifier

warnings.filterwarnings("default")
tf.get_logger().setLevel("ERROR")

# ---------------------------------------------------------------------
# 1. USER CONFIGURATION — EDIT THESE VALUES
# ---------------------------------------------------------------------
DATASET_ROOT = Path("/content/Project_Final_5000")
OUTPUT_ROOT = Path("/content/LC25000_Complete_Experiment_Output")
# The supplied LC25000 directory has five class folders and 5,000 images
# per class. No patient IDs or augmentation mapping were supplied.
# Therefore we DO NOT claim 500 patients. We group exact byte-identical files
# by SHA-256 solely to prevent exact duplicates crossing partitions.
SOURCE_MANIFEST_CSV = None
GROUP_ID_REGEX = None
EXPECTED_GROUP_COUNT = None      # Never hardcode an unsupported patient count.
GROUPING_METHOD = "sha256_exact_duplicate_clusters"
EXPECTED_CLASS_NAMES = ["colon_aca", "colon_n", "lung_aca", "lung_n", "lung_scc"]
RANDOM_SEED = 42
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
RESOLUTIONS = [(64, 64)]  # Phase 1 baseline; Phase 2 runs 128x128 and 224x224
BATCH_SIZE = 8
EPOCHS = 3
UNFREEZE_LAST_N = 0              # 0 = frozen ImageNet backbones; set deliberately if fine-tuning.
GWO_AGENTS = 9
GWO_ITERATIONS = 3
BOOTSTRAP_ITERATIONS = 1000
PERMUTATION_ITERATIONS = 20000
CATBOOST_ITERATIONS = 300
RUN_ALL_RESOLUTIONS = False  # Phase 1 is intentionally 64x64 only

REPORTS_DIR = OUTPUT_ROOT / "reports"
PLOTS_DIR = OUTPUT_ROOT / "plots"
MODELS_DIR = OUTPUT_ROOT / "models"
for d in (REPORTS_DIR, PLOTS_DIR, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# ---------------------------------------------------------------------
# 2. ENVIRONMENT AND INPUT VALIDATION
# ---------------------------------------------------------------------
def environment_metadata():
    gpus = tf.config.list_physical_devices("GPU")
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "tensorflow_version": tf.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "catboost_version": __import__("catboost").__version__,
        "gpu_available": bool(gpus),
        "gpu_devices": [d.name for d in gpus],
        "cpu_count": os.cpu_count(),
        "seed": RANDOM_SEED,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
    }
    try:
        import psutil
        meta["system_ram_bytes"] = int(psutil.virtual_memory().total)
    except Exception:
        meta["system_ram_bytes"] = None
    return meta

def sha256_file(path, chunk_size=1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

def discover_images(root):
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    records = []
    allowed = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
    for class_name in EXPECTED_CLASS_NAMES:
        class_dir = root / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Expected class directory missing: {class_dir}")
        for p in sorted(class_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in allowed:
                records.append({"path": str(p.resolve()), "filename": p.name, "class_name": class_name})
    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError("No supported image files were found.")
    if df["path"].duplicated().any():
        raise RuntimeError("Duplicate absolute image paths detected.")
    observed = set(df["class_name"])
    if observed != set(EXPECTED_CLASS_NAMES):
        raise RuntimeError(f"Class mismatch. Observed={observed}")
    return df

def attach_duplicate_cluster_ids(df):
    """Create conservative exact-duplicate clusters using SHA-256.

    This is an image-duplicate grouping, NOT a patient/source-parent mapping.
    Exact byte-identical files receive the same group_id. Distinct images from
    the same patient cannot be identified without external patient metadata.
    """
    out = df.copy()
    print("Computing SHA-256 hashes for exact-duplicate screening...")
    out["sha256"] = out["path"].map(sha256_file)
    out["group_id"] = out["sha256"].map(lambda x: "sha256:" + x)

    # An exact duplicate assigned to different class folders is a label conflict.
    class_counts = out.groupby("group_id")["class_name"].nunique()
    conflicts = class_counts[class_counts > 1]
    if len(conflicts):
        examples = out[out.group_id.isin(conflicts.index)][
            ["filename", "class_name", "group_id"]
        ].head(20)
        raise ValueError(
            "Exact byte-identical images occur under multiple class labels. "
            "Resolve these label conflicts before splitting. Examples:\n" +
            examples.to_string(index=False)
        )
    return out

def validate_group_counts(df):
    n_groups = int(df["group_id"].nunique())
    counts = df.groupby("group_id").size()
    duplicate_groups = int((counts > 1).sum())
    duplicate_excess = int((counts - 1).clip(lower=0).sum())
    return {
        "image_count": int(len(df)),
        "unique_exact_duplicate_clusters": n_groups,
        "exact_duplicate_clusters_with_multiple_files": duplicate_groups,
        "excess_exact_duplicate_files": duplicate_excess,
        "images_per_cluster_min": int(counts.min()),
        "images_per_cluster_median": float(counts.median()),
        "images_per_cluster_max": int(counts.max()),
        "grouping_method": GROUPING_METHOD,
        "patient_level_independence_established": False,
        "active_resolution_phase": "64x64_only",
    }

# ---------------------------------------------------------------------
# 3. GROUP-WISE SPLIT — BEFORE TRAINING OR AUGMENTATION
# ---------------------------------------------------------------------
def make_group_split(df):
    group_table = df[["group_id", "class_name"]].drop_duplicates()
    if group_table["group_id"].duplicated().any():
        raise ValueError("A duplicate cluster maps to more than one class.")
    groups = group_table["group_id"].to_numpy()
    labels = group_table["class_name"].to_numpy()

    # Split exact-duplicate clusters, not individual files. This prevents
    # byte-identical images from crossing partitions but is NOT patient-wise.
    trainval_g, test_g, trainval_y, test_y = train_test_split(
        groups, labels, test_size=TEST_FRACTION, random_state=RANDOM_SEED, stratify=labels
    )
    val_relative = VAL_FRACTION / (TRAIN_FRACTION + VAL_FRACTION)
    train_g, val_g, _, _ = train_test_split(
        trainval_g, trainval_y, test_size=val_relative,
        random_state=RANDOM_SEED + 1, stratify=trainval_y
    )
    split_sets = {"train": set(train_g), "val": set(val_g), "test": set(test_g)}
    overlaps = {
        "train_val": sorted(split_sets["train"] & split_sets["val"]),
        "train_test": sorted(split_sets["train"] & split_sets["test"]),
        "val_test": sorted(split_sets["val"] & split_sets["test"]),
    }
    if any(overlaps.values()):
        raise AssertionError("Exact-duplicate-cluster leakage detected across partitions.")

    out = df.copy()
    out["partition"] = out["group_id"].map(
        lambda g: "train" if g in split_sets["train"] else ("val" if g in split_sets["val"] else "test")
    )
    if out["partition"].isna().any():
        raise AssertionError("Some images were not assigned to a partition.")
    # Every class must be present in each partition.
    for part in ("train", "val", "test"):
        present = set(out.loc[out.partition == part, "class_name"])
        if present != set(EXPECTED_CLASS_NAMES):
            raise ValueError(f"Partition {part} is missing classes: {set(EXPECTED_CLASS_NAMES)-present}")
    summary = {
        "groups_per_partition": {p: int(out.loc[out.partition == p, "group_id"].nunique()) for p in ("train", "val", "test")},
        "images_per_partition": {p: int((out.partition == p).sum()) for p in ("train", "val", "test")},
        "overlap_counts": {k: len(v) for k, v in overlaps.items()},
        "overlap_group_ids": overlaps,
        "class_image_counts": pd.crosstab(out["partition"], out["class_name"]).to_dict(),
    }
    if sum(summary["groups_per_partition"].values()) != out["group_id"].nunique():
        raise AssertionError("Group count reconciliation failed.")
    return out, summary

# ---------------------------------------------------------------------
# 4. INPUT PIPELINE AND CORRECT 3,200 -> 128 FUSION ARCHITECTURE
# ---------------------------------------------------------------------
CLASS_TO_INDEX = {name: i for i, name in enumerate(EXPECTED_CLASS_NAMES)}

def make_dataset(frame, image_size, training=False):
    paths = frame["path"].astype(str).to_numpy()
    labels = frame["class_name"].map(CLASS_TO_INDEX).astype(np.int32).to_numpy()
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    def load(path, label):
        raw = tf.io.read_file(path)
        image = tf.io.decode_image(raw, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, image_size, antialias=True)
        image = tf.cast(image, tf.float32)  # pixel range [0,255]
        if training:
            image = tf.image.random_flip_left_right(image, seed=RANDOM_SEED)
            image = tf.image.random_flip_up_down(image, seed=RANDOM_SEED + 1)
        dn_image = tf.keras.applications.densenet.preprocess_input(image)
        # EfficientNetV2L has include_preprocessing=True and receives [0,255].
        return (dn_image, image), label

    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.shuffle(min(len(frame), 4096), seed=RANDOM_SEED, reshuffle_each_iteration=True)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

def build_fusion_model(image_size, num_classes):
    dn_input = tf.keras.Input(shape=(*image_size, 3), name="densenet_preprocessed")
    en_input = tf.keras.Input(shape=(*image_size, 3), name="efficientnet_raw_0_255")

    dn_base = tf.keras.applications.DenseNet201(
        weights="imagenet", include_top=False, input_shape=(*image_size, 3)
    )
    en_base = tf.keras.applications.EfficientNetV2L(
        weights="imagenet", include_top=False, input_shape=(*image_size, 3),
        include_preprocessing=True
    )
    dn_base.trainable = False
    en_base.trainable = False
    if UNFREEZE_LAST_N > 0:
        for base in (dn_base, en_base):
            for layer in base.layers[-UNFREEZE_LAST_N:]:
                if not isinstance(layer, tf.keras.layers.BatchNormalization):
                    layer.trainable = True

    dn_map = dn_base(dn_input, training=False)
    en_map = en_base(en_input, training=False)
    dn_vec = tf.keras.layers.GlobalAveragePooling2D(name="densenet_gap")(dn_map)
    en_vec = tf.keras.layers.GlobalAveragePooling2D(name="efficientnet_gap")(en_map)

    # Expected native pooled dimensions: DenseNet201=1920, EfficientNetV2L=1280.
    concat = tf.keras.layers.Concatenate(name="fusion_concat_3200")([dn_vec, en_vec])
    x = tf.keras.layers.BatchNormalization(name="fusion_batch_norm")(concat)
    x = tf.keras.layers.Dense(512, activation="relu", name="fusion_dense_512")(x)
    x = tf.keras.layers.Dropout(0.2, name="fusion_dropout")(x)
    embedding = tf.keras.layers.Dense(128, activation="relu", name="fusion_embedding_128")(x)
    output = tf.keras.layers.Dense(num_classes, activation="softmax", name="class_output")(embedding)

    model = tf.keras.Model([dn_input, en_input], output, name="DenseNet201_EfficientNetV2L_Fusion")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=3e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    # Static architecture assertion.
    concat_dim = int(model.get_layer("fusion_concat_3200").output.shape[-1])
    embedding_dim = int(model.get_layer("fusion_embedding_128").output.shape[-1])
    if concat_dim != 3200 or embedding_dim != 128:
        raise AssertionError(f"Fusion dimension mismatch: concat={concat_dim}, embedding={embedding_dim}")
    return model

def extract_embeddings(model, frame, image_size):
    ds = make_dataset(frame, image_size, training=False)
    embedder = tf.keras.Model(model.inputs, model.get_layer("fusion_embedding_128").output)
    features = embedder.predict(ds, verbose=0)
    labels = frame["class_name"].map(CLASS_TO_INDEX).to_numpy(dtype=np.int32)
    return features.astype(np.float32), labels, embedder

# ---------------------------------------------------------------------
# 5. REAL GWO SEARCH — VALIDATION SET ONLY, NO TEST-SET ACCESS
# ---------------------------------------------------------------------
def gwo_tune_catboost(X_train, y_train, X_val, y_val, n_agents=GWO_AGENTS, n_iter=GWO_ITERATIONS):
    """
    Actual GWO position update. CNN embeddings are learned on the training split;
    hyperparameters are selected using the independent validation split.
    This is validation tuning, NOT five-fold CV. No BOHB claim is made.
    """
    if n_agents < 3:
        raise ValueError("GWO requires at least 3 agents (alpha, beta, delta).")
    if n_iter < 1:
        raise ValueError("GWO requires at least one iteration.")
    bounds = np.array([[0.01, 0.20], [4.0, 10.0], [1.0, 10.0]], dtype=float)
    rng = np.random.default_rng(RANDOM_SEED)
    positions = rng.uniform(bounds[:, 0], bounds[:, 1], size=(n_agents, 3))
    log = []

    def evaluate(pos):
        lr = float(pos[0])
        depth = int(np.clip(round(pos[1]), 4, 10))
        l2 = float(pos[2])
        clf = CatBoostClassifier(
            iterations=CATBOOST_ITERATIONS, learning_rate=lr, depth=depth,
            l2_leaf_reg=l2, loss_function="MultiClass", random_seed=RANDOM_SEED,
            verbose=False, allow_writing_files=False, thread_count=-1
        )
        clf.fit(X_train, y_train)
        pred = clf.predict(X_val).reshape(-1).astype(int)
        score = f1_score(y_val, pred, average="macro", zero_division=0)
        return 1.0 - float(score), clf

    best_global = None
    for iteration in range(n_iter):
        evaluated = []
        for agent in range(n_agents):
            fitness, _ = evaluate(positions[agent])
            evaluated.append((fitness, positions[agent].copy()))
            log.append({
                "iteration": iteration + 1, "agent_id": agent + 1,
                "learning_rate": float(positions[agent, 0]),
                "depth_continuous": float(positions[agent, 1]),
                "depth_integer": int(np.clip(round(positions[agent, 1]), 4, 10)),
                "l2_leaf_reg": float(positions[agent, 2]),
                "validation_macro_f1": 1.0 - fitness
            })
        evaluated.sort(key=lambda x: x[0])
        alpha, beta, delta = evaluated[:3]
        if best_global is None or alpha[0] < best_global[0]:
            best_global = (alpha[0], alpha[1].copy())

        a = 2.0 - 2.0 * iteration / max(n_iter - 1, 1)
        new_positions = positions.copy()
        for i in range(n_agents):
            for d in range(3):
                # Independent random coefficients for alpha, beta and delta.
                r1_alpha, r2_alpha = rng.random(), rng.random()
                r1_beta,  r2_beta  = rng.random(), rng.random()
                r1_delta, r2_delta = rng.random(), rng.random()
                A1, C1 = 2*a*r1_alpha - a, 2*r2_alpha
                A2, C2 = 2*a*r1_beta  - a, 2*r2_beta
                A3, C3 = 2*a*r1_delta - a, 2*r2_delta
                X1 = alpha[1][d] - A1 * abs(C1 * alpha[1][d] - positions[i, d])
                X2 = beta[1][d]  - A2 * abs(C2 * beta[1][d]  - positions[i, d])
                X3 = delta[1][d] - A3 * abs(C3 * delta[1][d] - positions[i, d])
                new_positions[i, d] = (X1 + X2 + X3) / 3.0
        positions = np.clip(new_positions, bounds[:, 0], bounds[:, 1])

    best = best_global[1]
    params = {
        "learning_rate": float(best[0]),
        "depth": int(np.clip(round(best[1]), 4, 10)),
        "l2_leaf_reg": float(best[2]),
        "iterations": CATBOOST_ITERATIONS
    }
    return params, pd.DataFrame(log)

# ---------------------------------------------------------------------
# 6. SCALING, METRICS, BOOTSTRAP, PLOTS
# ---------------------------------------------------------------------
def fit_scaling_variants(X_train, X_val, X_test):
    variants = {
        "raw": (None, X_train, X_val, X_test),
        "z_score": (StandardScaler(), None, None, None),
        "min_max": (MinMaxScaler(), None, None, None),
        "l2_normalization": (Normalizer(norm="l2"), None, None, None),
    }
    result = {}
    for name, (scaler, *_rest) in variants.items():
        if scaler is None:
            result[name] = (X_train, X_val, X_test, None)
        else:
            tr = scaler.fit_transform(X_train)  # fit on training data only
            va = scaler.transform(X_val)
            te = scaler.transform(X_test)
            result[name] = (tr, va, te, scaler)
    return result

def class_metrics(y_true, y_pred, y_prob):
    rows = []
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(EXPECTED_CLASS_NAMES)))
    y_bin = label_binarize(y_true, classes=np.arange(len(EXPECTED_CLASS_NAMES)))
    for i, name in enumerate(EXPECTED_CLASS_NAMES):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp
        rows.append({
            "class": name,
            "support": int(cm[i, :].sum()),
            "precision": tp/(tp+fp) if tp+fp else np.nan,
            "sensitivity_recall": tp/(tp+fn) if tp+fn else np.nan,
            "specificity": tn/(tn+fp) if tn+fp else np.nan,
            "f1": f1_score(y_true == i, y_pred == i, zero_division=0),
            "auroc_ovr": roc_auc_score(y_bin[:, i], y_prob[:, i]) if len(np.unique(y_bin[:, i])) == 2 else np.nan,
        })
    return pd.DataFrame(rows), cm

def paired_group_bootstrap(y, pred_a, pred_b, groups, iterations=BOOTSTRAP_ITERATIONS):
    """Paired bootstrap by duplicate cluster; rows within each sampled group stay together."""
    groups = np.asarray(groups)
    unique = np.unique(groups)
    group_rows = {g: np.flatnonzero(groups == g) for g in unique}
    rng = np.random.default_rng(RANDOM_SEED)
    acc_a, acc_b, f1_a, f1_b = [], [], [], []
    diffs_acc, diffs_f1 = [], []
    for _ in range(iterations):
        sampled_groups = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([group_rows[g] for g in sampled_groups])
        aa = accuracy_score(y[idx], pred_a[idx])
        ab = accuracy_score(y[idx], pred_b[idx])
        fa = f1_score(y[idx], pred_a[idx], average="macro", zero_division=0)
        fb = f1_score(y[idx], pred_b[idx], average="macro", zero_division=0)
        acc_a.append(aa); acc_b.append(ab); f1_a.append(fa); f1_b.append(fb)
        diffs_acc.append(aa-ab); diffs_f1.append(fa-fb)
    return {
        "iterations": iterations, "seed": RANDOM_SEED, "unique_test_groups": int(len(unique)),
        "model_a_accuracy_ci95": np.percentile(acc_a, [2.5, 97.5]).tolist(),
        "model_a_macro_f1_ci95": np.percentile(f1_a, [2.5, 97.5]).tolist(),
        "paired_accuracy_difference_mean": float(np.mean(diffs_acc)),
        "paired_accuracy_difference_ci95": np.percentile(diffs_acc, [2.5, 97.5]).tolist(),
        "paired_macro_f1_difference_mean": float(np.mean(diffs_f1)),
        "paired_macro_f1_difference_ci95": np.percentile(diffs_f1, [2.5, 97.5]).tolist(),
    }

def paired_group_permutation_pvalue(y, pred_a, pred_b, groups, iterations=PERMUTATION_ITERATIONS):
    """Two-sided paired sign-flip test on per-group accuracy differences."""
    groups = np.asarray(groups)
    deltas = []
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        deltas.append(accuracy_score(y[idx], pred_a[idx]) - accuracy_score(y[idx], pred_b[idx]))
    deltas = np.asarray(deltas, dtype=float)
    observed = abs(deltas.mean())
    rng = np.random.default_rng(RANDOM_SEED + 17)
    signs = rng.choice([-1.0, 1.0], size=(iterations, len(deltas)))
    null_stats = np.abs((signs * deltas).mean(axis=1))
    extreme = int(np.sum(null_stats >= observed))
    return float((extreme + 1) / (iterations + 1))

def save_confusion_and_roc(y_true, y_pred, y_prob, tag):
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(EXPECTED_CLASS_NAMES)))
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=EXPECTED_CLASS_NAMES, yticklabels=EXPECTED_CLASS_NAMES, ax=ax)
    ax.set_title(f"Confusion matrix — {tag} — held-out test set")
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"confusion_matrix_{tag}.png", dpi=300)
    plt.close(fig)

    y_bin = label_binarize(y_true, classes=np.arange(len(EXPECTED_CLASS_NAMES)))
    fig, ax = plt.subplots(figsize=(8, 7))
    for i, name in enumerate(EXPECTED_CLASS_NAMES):
        if len(np.unique(y_bin[:, i])) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr,tpr):.4f})")
    ax.plot([0, 1], [0, 1], "k--", label="Chance")
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title=f"One-vs-rest ROC — {tag} — held-out test set")
    ax.legend(loc="lower right"); ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"roc_curve_{tag}.png", dpi=300)
    plt.close(fig)

def benchmark_model(model, inputs, warmup=20, repetitions=100):
    """Measure synchronized CNN forward-pass latency; report batch and per-image."""
    batch_size = int(inputs[0].shape[0])
    for _ in range(warmup):
        _ = model(inputs, training=False).numpy()
    times = []
    for _ in range(repetitions):
        t0 = time.perf_counter()
        _ = model(inputs, training=False).numpy()  # .numpy() synchronizes result
        times.append((time.perf_counter() - t0) * 1000.0)
    mean_batch_ms = float(np.mean(times))
    return {
        "warmup_iterations": warmup,
        "measured_iterations": repetitions,
        "batch_size": batch_size,
        "mean_ms_per_batch": mean_batch_ms,
        "median_ms_per_batch": float(np.median(times)),
        "p95_ms_per_batch": float(np.percentile(times, 95)),
        "mean_ms_per_image_amortized": mean_batch_ms / max(batch_size, 1),
        "scope": "CNN forward pass only; excludes image decoding, preprocessing outside model, and CatBoost"
    }

def try_flops(model):
    try:
        from keras_flops import get_flops
        return {"value": int(get_flops(model, batch_size=1)), "unit": "FLOPs", "method": "keras-flops"}
    except Exception as e:
        return {"value": None, "unit": "FLOPs", "method": "unavailable; install keras-flops and rerun", "reason": str(e)}


# ---------------------------------------------------------------------
# 7. RUN EXPERIMENTS
# ---------------------------------------------------------------------
def run():
    if RESOLUTIONS != [(64, 64)] or RUN_ALL_RESOLUTIONS:
        raise RuntimeError("Phase 1 is locked to 64x64 only. Do not enable other resolutions in this run.")
    print("PHASE 1: 64x64 ONLY — 128x128 and 224x224 are disabled.")
    print("Loading and validating original images...")
    env = environment_metadata()
    with open(REPORTS_DIR / "environment_metadata.json", "w") as f:
        json.dump(env, f, indent=2)

    data = attach_duplicate_cluster_ids(discover_images(DATASET_ROOT))
    group_summary = validate_group_counts(data)
    split_df, split_summary = make_group_split(data)
    split_df.to_csv(REPORTS_DIR / "exact_duplicate_split_manifest.csv", index=False)
    split_summary.update(group_summary)
    with open(REPORTS_DIR / "split_audit.json", "w") as f:
        json.dump(split_summary, f, indent=2)

    train_df = split_df[split_df.partition == "train"].reset_index(drop=True)
    val_df = split_df[split_df.partition == "val"].reset_index(drop=True)
    test_df = split_df[split_df.partition == "test"].reset_index(drop=True)
    print("Exact-duplicate clusters per partition:", split_summary["groups_per_partition"])
    print("NOTE: These are duplicate clusters, not verified patient groups.")
    print("Image counts:", split_summary["images_per_partition"])
    print("Overlap counts:", split_summary["overlap_counts"])

    resolutions = RESOLUTIONS if RUN_ALL_RESOLUTIONS else [(64, 64)]
    resolution_rows, scaling_rows = [], []
    final_test_predictions = None
    final_model = None
    final_catboost = None
    final_resolution = None

    for image_size in resolutions:
        tag = f"{image_size[0]}x{image_size[1]}"
        print(f"\n=== Training actual model at {tag} ===")
        train_ds = make_dataset(train_df, image_size, training=True)
        val_ds = make_dataset(val_df, image_size, training=False)
        test_ds = make_dataset(test_df, image_size, training=False)

        model = build_fusion_model(image_size, len(EXPECTED_CLASS_NAMES))
        callbacks = [
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True),
            tf.keras.callbacks.ModelCheckpoint(
                str(MODELS_DIR / f"fusion_{tag}.keras"), monitor="val_loss",
                save_best_only=True, save_weights_only=False
            )
        ]
        history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks, verbose=1)
        pd.DataFrame(history.history).to_csv(REPORTS_DIR / f"training_history_{tag}.csv", index=False)
        # Current-run learning curves, not historical or simulated curves.
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(history.history.get("accuracy", []), label="train")
        axes[0].plot(history.history.get("val_accuracy", []), label="validation")
        axes[0].set_title(f"Accuracy — {tag}")
        axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy"); axes[0].legend()
        axes[1].plot(history.history.get("loss", []), label="train")
        axes[1].plot(history.history.get("val_loss", []), label="validation")
        axes[1].set_title(f"Loss — {tag}")
        axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss"); axes[1].legend()
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / f"learning_curves_{tag}.png", dpi=300)
        plt.close(fig)

        # Verify architecture dimensions from the actual built model.
        concat_shape = int(model.get_layer("fusion_concat_3200").output.shape[-1])
        embedding_shape = int(model.get_layer("fusion_embedding_128").output.shape[-1])
        if (concat_shape, embedding_shape) != (3200, 128):
            raise AssertionError("The executed model does not implement 3200 -> 128 fusion.")

        # CNN softmax baseline on actual test images.
        softmax_prob = model.predict(test_ds, verbose=0)
        softmax_pred = np.argmax(softmax_prob, axis=1)
        y_test = test_df["class_name"].map(CLASS_TO_INDEX).to_numpy(dtype=int)

        # Extract deterministic, non-augmented embeddings in dataframe order.
        X_train, y_train, embedder = extract_embeddings(model, train_df, image_size)
        X_val, y_val, _ = extract_embeddings(model, val_df, image_size)
        X_test, y_test_embed, _ = extract_embeddings(model, test_df, image_size)
        if not np.array_equal(y_test, y_test_embed):
            raise AssertionError("Embedding extraction labels do not align with test rows.")

        # GWO uses validation only; test remains untouched until final evaluation.
        best_params, gwo_log = gwo_tune_catboost(X_train, y_train, X_val, y_val)
        gwo_log.to_csv(REPORTS_DIR / f"gwo_convergence_log_{tag}.csv", index=False)
        with open(REPORTS_DIR / f"gwo_best_parameters_{tag}.json", "w") as f:
            json.dump(best_params, f, indent=2)

        variants = fit_scaling_variants(X_train, X_val, X_test)
        for policy, (xtr, xva, xte, scaler) in variants.items():
            clf = CatBoostClassifier(
                iterations=best_params["iterations"],
                learning_rate=best_params["learning_rate"],
                depth=best_params["depth"],
                l2_leaf_reg=best_params["l2_leaf_reg"],
                loss_function="MultiClass", random_seed=RANDOM_SEED,
                verbose=False, allow_writing_files=False, thread_count=-1
            )
            clf.fit(xtr, y_train)
            val_pred = clf.predict(xva).reshape(-1).astype(int)
            test_prob = clf.predict_proba(xte)
            test_pred = np.argmax(test_prob, axis=1)
            scaling_rows.append({
                "resolution": tag, "configuration": policy,
                "fused_dimension": int(X_train.shape[1]),
                "scaler_fit_partition": "train_only" if scaler is not None else "none",
                "validation_accuracy": accuracy_score(y_val, val_pred),
                "validation_macro_f1": f1_score(y_val, val_pred, average="macro", zero_division=0),
                "test_accuracy_descriptive_only": accuracy_score(y_test, test_pred),
                "test_macro_f1_descriptive_only": f1_score(y_test, test_pred, average="macro", zero_division=0)
            })

            # Keep raw feature CatBoost as primary proposed classifier; alternatives are ablations.
            if policy == "raw":
                primary_clf = clf
                primary_pred = test_pred
                primary_prob = test_prob
                primary_val_pred = val_pred

        class_df, cm = class_metrics(y_test, primary_pred, primary_prob)
        class_df.to_csv(REPORTS_DIR / f"class_wise_audit_{tag}.csv", index=False)
        save_confusion_and_roc(y_test, primary_pred, primary_prob, tag)

        resolution_rows.append({
            "resolution": tag,
            "train_images": len(train_df), "validation_images": len(val_df), "test_images": len(test_df),
            "train_exact_duplicate_clusters": train_df.group_id.nunique(),
            "validation_exact_duplicate_clusters": val_df.group_id.nunique(),
            "test_exact_duplicate_clusters": test_df.group_id.nunique(),
            "fusion_concat_dimension": concat_shape,
            "fusion_embedding_dimension": embedding_shape,
            "total_parameters": int(model.count_params()),
            "catboost_test_accuracy": accuracy_score(y_test, primary_pred),
            "catboost_test_macro_f1": f1_score(y_test, primary_pred, average="macro", zero_division=0),
            "softmax_test_accuracy": accuracy_score(y_test, softmax_pred),
            "softmax_test_macro_f1": f1_score(y_test, softmax_pred, average="macro", zero_division=0),
            "flops_profile": try_flops(model)
        })

        if image_size == resolutions[-1]:
            final_model, final_catboost, final_resolution = model, primary_clf, tag
            final_test_predictions = pd.DataFrame({
                "path": test_df["path"].to_numpy(),
                "filename": test_df["filename"].to_numpy(),
                "group_id": test_df["group_id"].to_numpy(),
                "true_label": y_test,
                "softmax_prediction": softmax_pred,
                "catboost_prediction": primary_pred,
            })
            for i, name in enumerate(EXPECTED_CLASS_NAMES):
                final_test_predictions[f"softmax_prob_{name}"] = softmax_prob[:, i]
                final_test_predictions[f"catboost_prob_{name}"] = primary_prob[:, i]
            final_test_predictions.to_csv(REPORTS_DIR / "paired_test_predictions.csv", index=False)

            # Paired exact-duplicate-cluster bootstrap: CatBoost (A) vs CNN softmax (B).
            # If all clusters are singletons, this is effectively image-level,
            # NOT patient-level, and must not be described as patient bootstrap.
            boot = paired_group_bootstrap(
                y_test, primary_pred, softmax_pred, test_df["group_id"].to_numpy()
            )
            pval = paired_group_permutation_pvalue(
                y_test, primary_pred, softmax_pred, test_df["group_id"].to_numpy()
            )
            boot["paired_group_permutation_p_value_accuracy"] = pval
            with open(REPORTS_DIR / "paired_group_bootstrap.json", "w") as f:
                json.dump(boot, f, indent=2)

            # Latency benchmark: actual CNN forward pass; report model-only scope.
            first_batch = next(iter(test_ds))
            inputs = first_batch[0]
            latency = benchmark_model(model, inputs, warmup=20, repetitions=100)
            latency["scope"] = "CNN forward pass only; excludes image decoding and CatBoost"
            latency["parameters"] = int(model.count_params())
            latency["resolution"] = tag
            latency["flops"] = try_flops(model)
            try:
                if tf.config.list_physical_devices("GPU"):
                    tf.config.experimental.reset_memory_stats("GPU:0")
                    _ = model(inputs, training=False).numpy()
                    mem = tf.config.experimental.get_memory_info("GPU:0")
                    latency["gpu_memory_current_bytes"] = int(mem["current"])
                    latency["gpu_memory_peak_bytes"] = int(mem["peak"])
            except Exception as e:
                latency["gpu_memory_measurement_note"] = str(e)
            with open(REPORTS_DIR / "complexity_latency_profile.json", "w") as f:
                json.dump(latency, f, indent=2)
            model.save(MODELS_DIR / f"fusion_{tag}_final.keras")
            primary_clf.save_model(str(MODELS_DIR / f"catboost_{tag}_final.cbm"))

        del train_ds, val_ds, test_ds
        tf.keras.backend.clear_session()
        gc.collect()

    pd.DataFrame(resolution_rows).to_csv(REPORTS_DIR / "resolution_analysis.csv", index=False)
    pd.DataFrame(scaling_rows).to_csv(REPORTS_DIR / "feature_scaling_ablation.csv", index=False)

    # Final evidence summary. No unsupported BOHB claims and no fabricated metrics.
    summary = {
        "dataset": str(DATASET_ROOT),
        "class_names": EXPECTED_CLASS_NAMES,
        "group_split": split_summary,
        "resolution_results": resolution_rows,
        "scaling_ablation_file": "feature_scaling_ablation.csv",
        "primary_test_prediction_file": "paired_test_predictions.csv",
        "bootstrap_file": "paired_group_bootstrap.json",
        "bootstrap_unit": "exact SHA-256 duplicate cluster; not patient group",
        "optimizer": "Grey Wolf Optimizer implemented with position updates; validation-set tuning",
        "bohb": "NOT RUN / no BOHB claim made",
        "important_scope": "All reported empirical metrics are derived from actual dataset/model execution.",
        "grouping_method": GROUPING_METHOD,
        "patient_level_independence_established": False,
        "active_resolution_phase": "64x64_only",
        "leakage_claim_limit": "Only exact byte-identical duplicate clusters are kept within one partition. No patient-level metadata or augmentation lineage was supplied; do not claim patient-level leakage-free validation.",
        "remaining_manual_items": [
            "Obtain patient/source-parent metadata if patient-level independence is required.",
            "Confirm funding and author contributions.",
            "Reconcile manuscript title, abstract, tables, figures and Appendix B.",
            "Do not claim five-fold CNN feature-extraction CV; this script uses a group-isolated validation tuning split."
        ]
    }
    with open(REPORTS_DIR / "reproducibility_package.json", "w") as f:
        json.dump({"environment": env, "summary": summary}, f, indent=2)

    # Evidence archive: only files actually generated in this run.
    archive = OUTPUT_ROOT / "complete_experiment_outputs_phase1.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for base in (REPORTS_DIR, PLOTS_DIR, MODELS_DIR):
            for path in base.rglob("*"):
                if path.is_file():
                    z.write(path, path.relative_to(OUTPUT_ROOT))
    print("\nPhase 1 (64x64 only) completed. Evidence archive:", archive)
    print("IMPORTANT: This run controls exact SHA-256 duplicates only. It does NOT establish patient-level independence.")




# =====================================================================
# TECHNICAL REMEDIATION PHASE — preserves Phase-1 64x64 baseline
# =====================================================================
from sklearn.model_selection import StratifiedGroupKFold
import shutil, subprocess

PHASE1_ROOT = OUTPUT_ROOT  # Standalone workflow: Phase 1 and Phase 2 share this output root
CV_FOLDS = 5
CV_REPEATS = 2
CV_GWO_AGENTS = 3
CV_GWO_ITERATIONS = 2
CV_BOOTSTRAP_ITERATIONS = 5000

# BOHB settings. The supplied historical config is the search anchor, not a
# hard-coded winner. BOHB searches around it and selects values using validation.
BOHB_ITERATIONS = 8
BOHB_MIN_BUDGET = 250
BOHB_MAX_BUDGET = 5000
BOHB_HEAD_EPOCHS = max(3, EPOCHS)
BOHB_SEED = RANDOM_SEED + 700
BOHB_REFERENCE_CONFIG = {
    "learning_rate": 0.001,
    "dropout_rate": 0.3,
    "weight_decay": 1e-5,
    "depth": 6,
    "iterations": 1500,
    "lr_catboost": 0.1,
}


try:
    from hpbandster.core.worker import Worker as _BOHBWorkerBase
except ImportError:
    class _BOHBWorkerBase:
        pass


class CNNCatBoostWorker(_BOHBWorkerBase):
    """BOHB objective for a learned 128-D head over frozen 3,200-D CNN features.

    `learning_rate`, `dropout_rate`, and `weight_decay` control the neural head;
    `depth`, `iterations`, and `lr_catboost` control CatBoost. BOHB's budget is
    the CatBoost iteration resource (capped by the sampled `iterations`).
    """
    def __init__(self, X_train, y_train, X_val, y_val, run_id="cnn_catboost_bohb",
                 nameserver=None, nameserver_port=None, **kwargs):
        if not hasattr(_BOHBWorkerBase, "run"):
            raise ImportError("BOHB requires hpbandster and ConfigSpace. Install with: pip install hpbandster ConfigSpace==0.6.1")
        super().__init__(run_id=run_id, nameserver=nameserver,
                         nameserver_port=nameserver_port, **kwargs)
        self.X_train = np.asarray(X_train, dtype=np.float32)
        self.y_train = np.asarray(y_train, dtype=np.int32)
        self.X_val = np.asarray(X_val, dtype=np.float32)
        self.y_val = np.asarray(y_val, dtype=np.int32)

    def compute(self, config, budget, **kwargs):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(BOHB_SEED)
        inp = tf.keras.Input(shape=(self.X_train.shape[1],), name="bohb_fused_features")
        x = tf.keras.layers.BatchNormalization()(inp)
        x = tf.keras.layers.Dense(512, activation="relu",
            kernel_regularizer=tf.keras.regularizers.l2(float(config["weight_decay"])))(x)
        x = tf.keras.layers.Dropout(float(config["dropout_rate"]))(x)
        emb = tf.keras.layers.Dense(128, activation="relu", name="bohb_embedding_128",
            kernel_regularizer=tf.keras.regularizers.l2(float(config["weight_decay"])))(x)
        out = tf.keras.layers.Dense(len(EXPECTED_CLASS_NAMES), activation="softmax")(emb)
        head = tf.keras.Model(inp, out)
        head.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=float(config["learning_rate"])),
                     loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        head.fit(self.X_train, self.y_train, epochs=BOHB_HEAD_EPOCHS, batch_size=32,
                 verbose=0, validation_data=(self.X_val, self.y_val),
                 callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2,
                                                              restore_best_weights=True)])
        embedder = tf.keras.Model(head.input, head.get_layer("bohb_embedding_128").output)
        ztr = embedder.predict(self.X_train, verbose=0)
        zva = embedder.predict(self.X_val, verbose=0)
        budget_iterations = max(1, min(int(config["iterations"]), int(budget)))
        clf = CatBoostClassifier(
            iterations=budget_iterations, learning_rate=float(config["lr_catboost"]),
            depth=int(config["depth"]), loss_function="MultiClass",
            random_seed=BOHB_SEED, verbose=False, allow_writing_files=False,
            thread_count=-1)
        clf.fit(ztr, self.y_train)
        pred = clf.predict(zva).reshape(-1).astype(int)
        macro_f1 = float(f1_score(self.y_val, pred, average="macro", zero_division=0))
        result = {"loss": 1.0 - macro_f1,
                  "info": {"validation_macro_f1": macro_f1,
                           "catboost_iterations_used": budget_iterations,
                           "budget": int(budget)}}
        del head, embedder, clf
        tf.keras.backend.clear_session()
        gc.collect()
        return result


def run_bohb_search(X_train, y_train, X_val, y_val, output_prefix="bohb"):
    """Run actual hpbandster BOHB; fail clearly rather than silently faking it."""
    try:
        import ConfigSpace as CS
        from ConfigSpace.hyperparameters import UniformFloatHyperparameter, UniformIntegerHyperparameter
        from hpbandster.core.nameserver import NameServer
        from hpbandster.optimizers import BOHB
        from hpbandster.core.worker import Worker
    except ImportError as exc:
        raise ImportError("BOHB dependencies missing. In Colab run: !pip install hpbandster ConfigSpace==0.6.1") from exc

    cs = CS.ConfigurationSpace(seed=BOHB_SEED)
    # Search ranges are centered around the user's previous smoke-test settings.
    cs.add_hyperparameters([
        UniformFloatHyperparameter("learning_rate", lower=1e-4, upper=5e-3, default_value=BOHB_REFERENCE_CONFIG["learning_rate"], log=True),
        UniformFloatHyperparameter("dropout_rate", lower=0.10, upper=0.50, default_value=BOHB_REFERENCE_CONFIG["dropout_rate"]),
        UniformFloatHyperparameter("weight_decay", lower=1e-7, upper=1e-3, default_value=BOHB_REFERENCE_CONFIG["weight_decay"], log=True),
        UniformIntegerHyperparameter("depth", lower=4, upper=10, default_value=BOHB_REFERENCE_CONFIG["depth"]),
        UniformIntegerHyperparameter("iterations", lower=500, upper=5000, default_value=BOHB_REFERENCE_CONFIG["iterations"]),
        UniformFloatHyperparameter("lr_catboost", lower=0.01, upper=0.30, default_value=BOHB_REFERENCE_CONFIG["lr_catboost"], log=True),
    ])
    run_id = f"lc25000_bohb_{int(time.time())}"
    ns = NameServer(run_id=run_id, host="127.0.0.1", port=0)
    host, port = ns.start()
    worker = CNNCatBoostWorker(X_train, y_train, X_val, y_val,
                               run_id=run_id, nameserver=host,
                               nameserver_port=port, id=0)
    worker.run(background=True)
    optimizer = BOHB(configspace=cs, run_id=run_id, nameserver=host,
                     nameserver_port=port, min_budget=BOHB_MIN_BUDGET,
                     max_budget=BOHB_MAX_BUDGET)
    try:
        result = optimizer.run(n_iterations=BOHB_ITERATIONS, min_n_workers=1)
    finally:
        optimizer.shutdown(shutdown_workers=True)
        ns.shutdown()

    incumbent_id = result.get_incumbent_id()
    best_config = result.get_id2config_mapping()[incumbent_id]["config"]
    runs = result.get_all_runs()
    id2config = result.get_id2config_mapping()
    rows = []
    for run in runs:
        row = {"config_id": str(run.config_id), "budget": float(run.budget),
               "loss": float(run.loss) if run.loss is not None else np.nan,
               "validation_macro_f1": (1.0-float(run.loss)) if run.loss is not None else np.nan}
        run_config = id2config.get(run.config_id, {}).get("config", {})
        row.update({f"param_{k}": v for k, v in run_config.items()})
        rows.append(row)
    pd.DataFrame(rows).to_csv(REPORTS_DIR / f"{output_prefix}_trial_history.csv", index=False)
    best_config = {k: (int(v) if k in ("depth", "iterations") else float(v)) for k, v in best_config.items()}
    (REPORTS_DIR / f"{output_prefix}_best_parameters.json").write_text(json.dumps({
        "optimizer": "hpbandster BOHB", "best_config": best_config,
        "reference_smoke_test_config": BOHB_REFERENCE_CONFIG,
        "budget_min": BOHB_MIN_BUDGET, "budget_max": BOHB_MAX_BUDGET,
        "iterations": BOHB_ITERATIONS, "objective": "validation macro-F1",
        "test_set_used_during_search": False,
        "note": "BOHB search parameters are selected from current training/validation data; reference values are not treated as results."
    }, indent=2))
    return best_config, pd.DataFrame(rows)


def fit_bohb_selected_model(X_train, y_train, X_val, y_val, X_test, config):
    """Refit selected BOHB head on train groups, then evaluate the untouched test set."""
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(BOHB_SEED)
    inp = tf.keras.Input(shape=(X_train.shape[1],))
    x = tf.keras.layers.BatchNormalization()(inp)
    x = tf.keras.layers.Dense(512, activation="relu",
        kernel_regularizer=tf.keras.regularizers.l2(config["weight_decay"]))(x)
    x = tf.keras.layers.Dropout(config["dropout_rate"])(x)
    emb = tf.keras.layers.Dense(128, activation="relu", name="bohb_embedding_128",
        kernel_regularizer=tf.keras.regularizers.l2(config["weight_decay"]))(x)
    out = tf.keras.layers.Dense(len(EXPECTED_CLASS_NAMES), activation="softmax")(emb)
    head = tf.keras.Model(inp, out)
    head.compile(optimizer=tf.keras.optimizers.Adam(config["learning_rate"]),
                 loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    head.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=BOHB_HEAD_EPOCHS,
             batch_size=32, verbose=0,
             callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)])
    embedder = tf.keras.Model(head.input, head.get_layer("bohb_embedding_128").output)
    ztr = embedder.predict(X_train, verbose=0); zte = embedder.predict(X_test, verbose=0)
    clf = CatBoostClassifier(iterations=config["iterations"], learning_rate=config["lr_catboost"],
        depth=config["depth"], loss_function="MultiClass", random_seed=BOHB_SEED,
        verbose=False, allow_writing_files=False, thread_count=-1)
    clf.fit(ztr, y_train)
    probs = clf.predict_proba(zte); pred = np.argmax(probs, axis=1)
    head.save(MODELS_DIR / "bohb_selected_fusion_head.keras")
    clf.save_model(str(MODELS_DIR / "bohb_selected_catboost.cbm"))
    return pred, probs, clf


def extract_concat_features(model, frame, image_size):
    """Return the actual 3,200-D DenseNet201(1,920)+EfficientNetV2L(1,280) vector."""
    ds = make_dataset(frame, image_size, training=False)
    extractor = tf.keras.Model(model.inputs, model.get_layer("fusion_concat_3200").output)
    feats = extractor.predict(ds, verbose=0).astype(np.float32)
    labels = frame["class_name"].map(CLASS_TO_INDEX).to_numpy(dtype=np.int32)
    if feats.shape[1] != 3200:
        raise AssertionError(f"Expected 3,200-D fused features; got {feats.shape}")
    return feats, labels


def scale_3200d_train_only(X_train, X_val, X_test):
    """Matched scaling ablation on the original 3,200-D concatenation.

    Block-wise L2 normalizes DenseNet and EfficientNet blocks independently.
    All fitted transformations use training data only.
    """
    out = {"raw": (X_train, X_val, X_test, None)}
    for name, scaler in (("z_score", StandardScaler()), ("min_max", MinMaxScaler())):
        a = scaler.fit_transform(X_train)
        b = scaler.transform(X_val)
        c = scaler.transform(X_test)
        out[name] = (a.astype(np.float32), b.astype(np.float32), c.astype(np.float32), scaler)
    def block_l2(x):
        x = np.asarray(x, dtype=np.float32).copy()
        for lo, hi in ((0, 1920), (1920, 3200)):
            block = x[:, lo:hi]
            norms = np.linalg.norm(block, axis=1, keepdims=True)
            x[:, lo:hi] = block / np.maximum(norms, 1e-12)
        return x
    out["blockwise_l2"] = (block_l2(X_train), block_l2(X_val), block_l2(X_test), "per-block L2")
    return out


def paired_group_bootstrap_detailed(y, pred_a, pred_b, groups, iterations=CV_BOOTSTRAP_ITERATIONS):
    """Paired bootstrap by exact SHA-256 duplicate cluster; never patient-level."""
    y=np.asarray(y); pred_a=np.asarray(pred_a); pred_b=np.asarray(pred_b); groups=np.asarray(groups)
    uniq=np.unique(groups)
    row_map={g:np.flatnonzero(groups==g) for g in uniq}
    rng=np.random.default_rng(RANDOM_SEED+901)
    metrics={k:[] for k in ("a_acc","b_acc","a_f1","b_f1","d_acc","d_f1")}
    for _ in range(iterations):
        draw=rng.choice(uniq,size=len(uniq),replace=True)
        idx=np.concatenate([row_map[g] for g in draw])
        aa=accuracy_score(y[idx],pred_a[idx]); ab=accuracy_score(y[idx],pred_b[idx])
        fa=f1_score(y[idx],pred_a[idx],average="macro",zero_division=0)
        fb=f1_score(y[idx],pred_b[idx],average="macro",zero_division=0)
        vals=(aa,ab,fa,fb,aa-ab,fa-fb)
        for k,v in zip(metrics,vals): metrics[k].append(float(v))
    def ci(v): return [float(x) for x in np.percentile(v,[2.5,97.5])]
    return {
        "resampling_unit":"exact SHA-256 duplicate cluster; not patient/source-parent",
        "iterations":iterations,"seed":RANDOM_SEED+901,"unique_test_clusters":int(len(uniq)),
        "model_a":"CatBoost","model_b":"CNN Softmax",
        "catboost_accuracy_ci95":ci(metrics["a_acc"]),
        "softmax_accuracy_ci95":ci(metrics["b_acc"]),
        "catboost_macro_f1_ci95":ci(metrics["a_f1"]),
        "softmax_macro_f1_ci95":ci(metrics["b_f1"]),
        "accuracy_difference_catboost_minus_softmax_mean":float(np.mean(metrics["d_acc"])),
        "accuracy_difference_ci95":ci(metrics["d_acc"]),
        "macro_f1_difference_catboost_minus_softmax_mean":float(np.mean(metrics["d_f1"])),
        "macro_f1_difference_ci95":ci(metrics["d_f1"]),
    }


def build_fold_head():
    inp=tf.keras.Input(shape=(3200,),name="fold_fused_3200")
    x=tf.keras.layers.BatchNormalization(name="fold_batch_norm")(inp)
    x=tf.keras.layers.Dense(512,activation="relu",name="fold_dense_512")(x)
    x=tf.keras.layers.Dropout(0.2,name="fold_dropout")(x)
    emb=tf.keras.layers.Dense(128,activation="relu",name="fold_embedding_128")(x)
    out=tf.keras.layers.Dense(len(EXPECTED_CLASS_NAMES),activation="softmax",name="fold_softmax")(emb)
    m=tf.keras.Model(inp,out)
    m.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=3e-4),
              loss="sparse_categorical_crossentropy",metrics=["accuracy"])
    return m


def repeated_group_cv_from_frozen_backbone_features(X, y, groups):
    """2x5 duplicate-cluster-aware CV with fold-specific learned fusion heads.

    The two ImageNet CNN backbones remain frozen, matching the primary run.
    Their deterministic 3,200-D outputs are cached once. Every fold independently
    trains its BN/Dense512/Dropout/Dense128/Softmax head. CatBoost GWO is tuned
    only on an inner split of that fold's training groups; the outer fold is
    held out until final fold evaluation. This is NOT patient-level CV.
    """
    X=np.asarray(X,dtype=np.float32); y=np.asarray(y,dtype=np.int32); groups=np.asarray(groups)
    fold_rows=[]; repeat_rows=[]; all_gwo_rows=[]
    for rep in range(CV_REPEATS):
        cv=StratifiedGroupKFold(n_splits=CV_FOLDS,shuffle=True,random_state=RANDOM_SEED+100+rep)
        oof_y=[]; oof_pred=[]; oof_prob=[]; oof_groups=[]; oof_indices=[]
        for fold,(outer_tr,outer_te) in enumerate(cv.split(X,y,groups),start=1):
            outer_groups=np.unique(groups[outer_tr])
            gt=pd.DataFrame({"group":groups[outer_tr],"label":y[outer_tr]}).drop_duplicates("group")
            gtr,gva,_,_=train_test_split(gt.group.to_numpy(),gt.label.to_numpy(),
                test_size=0.18,random_state=RANDOM_SEED+rep*31+fold,stratify=gt.label.to_numpy())
            inner_tr=outer_tr[np.isin(groups[outer_tr],gtr)]
            inner_va=outer_tr[np.isin(groups[outer_tr],gva)]
            tf.keras.utils.set_random_seed(RANDOM_SEED+rep*1000+fold)
            head=build_fold_head()
            head.fit(X[inner_tr],y[inner_tr],validation_data=(X[inner_va],y[inner_va]),
                     epochs=EPOCHS,batch_size=32,verbose=0,
                     callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=2,restore_best_weights=True)])
            emb_model=tf.keras.Model(head.input,head.get_layer("fold_embedding_128").output)
            e_tr=emb_model.predict(X[inner_tr],verbose=0)
            e_va=emb_model.predict(X[inner_va],verbose=0)
            params,glog=gwo_tune_catboost(e_tr,y[inner_tr],e_va,y[inner_va],
                                         n_agents=CV_GWO_AGENTS,n_iter=CV_GWO_ITERATIONS)
            glog = glog.copy(); glog["repeat"] = rep + 1; glog["fold"] = fold
            all_gwo_rows.append(glog)
            # Refit fold-specific head on all outer-training groups, then train CatBoost.
            del head,emb_model; tf.keras.backend.clear_session(); gc.collect()
            tf.keras.utils.set_random_seed(RANDOM_SEED+rep*2000+fold)
            final_head=build_fold_head()
            final_head.fit(X[outer_tr],y[outer_tr],epochs=EPOCHS,batch_size=32,verbose=0)
            final_emb=tf.keras.Model(final_head.input,final_head.get_layer("fold_embedding_128").output)
            ztr=final_emb.predict(X[outer_tr],verbose=0)
            zte=final_emb.predict(X[outer_te],verbose=0)
            cb=CatBoostClassifier(iterations=params["iterations"],learning_rate=params["learning_rate"],
                depth=params["depth"],l2_leaf_reg=params["l2_leaf_reg"],loss_function="MultiClass",
                random_seed=RANDOM_SEED+rep*100+fold,verbose=False,allow_writing_files=False,thread_count=-1)
            cb.fit(ztr,y[outer_tr]); prob=cb.predict_proba(zte); pred=np.argmax(prob,axis=1)
            fold_rows.append({"repeat":rep+1,"fold":fold,"outer_train_images":int(len(outer_tr)),
                "outer_test_images":int(len(outer_te)),"outer_train_duplicate_clusters":int(len(np.unique(groups[outer_tr]))),
                "outer_test_duplicate_clusters":int(len(np.unique(groups[outer_te]))),
                "accuracy":float(accuracy_score(y[outer_te],pred)),
                "macro_f1":float(f1_score(y[outer_te],pred,average="macro",zero_division=0)),
                "gwo_agents":CV_GWO_AGENTS,"gwo_iterations":CV_GWO_ITERATIONS,
                "gwo_best_learning_rate":float(params["learning_rate"]),"gwo_best_depth":int(params["depth"]),
                "gwo_best_l2_leaf_reg":float(params["l2_leaf_reg"]),
                "inner_validation_only_for_gwo":True,"backbones":"frozen ImageNet DenseNet201 + EfficientNetV2L"})
            oof_y.extend(y[outer_te].tolist()); oof_pred.extend(pred.tolist()); oof_prob.extend(prob.tolist())
            oof_groups.extend(groups[outer_te].tolist()); oof_indices.extend(outer_te.tolist())
            del final_head,final_emb,cb; tf.keras.backend.clear_session(); gc.collect()
        oof_table=pd.DataFrame({"row_index_in_frozen_manifest":oof_indices,"group_id":oof_groups,
            "true_label":oof_y,"catboost_prediction":oof_pred})
        probs=np.asarray(oof_prob)
        for ci,cname in enumerate(EXPECTED_CLASS_NAMES): oof_table[f"prob_{cname}"]=probs[:,ci]
        oof_table.to_csv(REPORTS_DIR/f"repeated_group_cv_repeat_{rep+1}_oof_predictions.csv",index=False)
        repeat_rows.append({"repeat":rep+1,"accuracy":float(accuracy_score(oof_y,oof_pred)),
            "macro_f1":float(f1_score(oof_y,oof_pred,average="macro",zero_division=0)),
            "images":int(len(oof_y)),"unique_exact_duplicate_clusters":int(len(np.unique(oof_groups)))})
    pd.DataFrame(fold_rows).to_csv(REPORTS_DIR/"repeated_group_cv_fold_results.csv",index=False)
    pd.DataFrame(repeat_rows).to_csv(REPORTS_DIR/"repeated_group_cv_summary.csv",index=False)
    if all_gwo_rows:
        pd.concat(all_gwo_rows,ignore_index=True).to_csv(REPORTS_DIR/"repeated_group_cv_gwo_search_log.csv",index=False)
    return pd.DataFrame(fold_rows),pd.DataFrame(repeat_rows)


def hash_model_weights(model):
    h=hashlib.sha256()
    for layer in model.layers:
        if isinstance(layer,tf.keras.Model):
            h.update(layer.name.encode())
            for w in layer.get_weights(): h.update(np.asarray(w).tobytes())
    return h.hexdigest()


def full_pipeline_latency(model, frame, image_size, catboost_model, repetitions=2):
    """Wall-clock image decode/resize + CNN embedding + CatBoost prediction."""
    ds=make_dataset(frame,image_size,training=False)
    embedder=tf.keras.Model(model.inputs,model.get_layer("fusion_embedding_128").output)
    totals=[]; decode_ms=[]; cnn_ms=[]; cb_ms=[]; n_images=0
    gpu_name="GPU:0" if tf.config.list_physical_devices("GPU") else None
    try:
        if gpu_name: tf.config.experimental.reset_memory_stats(gpu_name)
    except Exception: pass
    try:
        import psutil
        rss_before=int(psutil.Process().memory_info().rss)
    except Exception: rss_before=None
    for rep in range(repetitions):
        it=iter(ds); total_start=time.perf_counter(); count=0
        while True:
            t0=time.perf_counter()
            try: bx,_=next(it)
            except StopIteration: break
            t1=time.perf_counter()
            z=embedder(bx,training=False).numpy()
            t2=time.perf_counter()
            _=catboost_model.predict_proba(z)
            t3=time.perf_counter()
            decode_ms.append((t1-t0)*1000); cnn_ms.append((t2-t1)*1000); cb_ms.append((t3-t2)*1000)
            count+=int(bx[0].shape[0])
        totals.append((time.perf_counter()-total_start)*1000); n_images=count
    try:
        import psutil
        rss_after=int(psutil.Process().memory_info().rss)
    except Exception: rss_after=None
    gpu_mem=None
    try:
        if gpu_name: gpu_mem=tf.config.experimental.get_memory_info(gpu_name)
    except Exception: pass
    return {"scope":"end-to-end: tf.data image read/decode/resize + CNN 128-D embedding + CatBoost predict_proba",
        "resolution":f"{image_size[0]}x{image_size[1]}","repetitions":repetitions,"images_per_pass":n_images,
        "total_ms_mean":float(np.mean(totals)),"total_ms_median":float(np.median(totals)),
        "end_to_end_ms_per_image":float(np.mean(totals)/max(n_images,1)),
        "decode_resize_ms_per_batch_mean":float(np.mean(decode_ms)),
        "cnn_embedding_ms_per_batch_mean":float(np.mean(cnn_ms)),
        "catboost_ms_per_batch_mean":float(np.mean(cb_ms)),
        "batch_count_per_pass":int(len(decode_ms)//repetitions),
        "process_rss_before_bytes":rss_before,"process_rss_after_bytes":rss_after,
        "gpu_memory_current_bytes":int(gpu_mem["current"]) if gpu_mem else None,
        "gpu_memory_peak_bytes":int(gpu_mem["peak"]) if gpu_mem else None}


def verify_frozen_split(split_df):
    p=PHASE1_ROOT/"reports"/"exact_duplicate_split_manifest.csv"
    if not p.is_file(): raise FileNotFoundError(f"Phase-1 split manifest not found: {p}")
    old=pd.read_csv(p,usecols=["path","sha256","partition"])
    new=split_df[["path","sha256","partition"]].copy()
    old=old.sort_values("path").reset_index(drop=True); new=new.sort_values("path").reset_index(drop=True)
    if not old.equals(new): raise AssertionError("Recomputed split differs from frozen Phase-1 split. Stop; do not compare resolutions.")
    return True


def run_resolution_and_optimization():
    print("Resolution and optimization experiments: reusing the frozen 64x64 split; training 128x128 and 224x224.")
    env=environment_metadata()
    data=attach_duplicate_cluster_ids(discover_images(DATASET_ROOT))
    split_df,split_summary=make_group_split(data)
    verify_frozen_split(split_df)
    split_df.to_csv(REPORTS_DIR/"frozen_phase1_split_manifest.csv",index=False)
    train_df=split_df[split_df.partition=="train"].reset_index(drop=True)
    val_df=split_df[split_df.partition=="val"].reset_index(drop=True)
    test_df=split_df[split_df.partition=="test"].reset_index(drop=True)
    y_test=test_df.class_name.map(CLASS_TO_INDEX).to_numpy(dtype=int)

    # Load the already-trained 64x64 baseline; do not overwrite Phase 1.
    p64=PHASE1_ROOT/"models"/"fusion_64x64_final.keras"
    if not p64.is_file(): raise FileNotFoundError(f"64x64 Phase-1 checkpoint missing: {p64}")
    model64=tf.keras.models.load_model(p64,compile=False)
    params64=json.loads((PHASE1_ROOT/"reports"/"gwo_best_parameters_64x64.json").read_text())
    cb64=CatBoostClassifier(); cb64.load_model(str(PHASE1_ROOT/"models"/"catboost_64x64_final.cbm"))

    # Re-run 64x64 3,200-D ablation using the preserved checkpoint and frozen split.
    Xtr3200,ytr=extract_concat_features(model64,train_df,(64,64))
    Xva3200,yva=extract_concat_features(model64,val_df,(64,64))
    Xte3200,yte=extract_concat_features(model64,test_df,(64,64))
    if not np.array_equal(yte,y_test): raise AssertionError("64x64 feature labels misaligned.")

    # Separate BOHB optimization track on the 3,200-D frozen-backbone features.
    # BOHB sees only training and validation partitions; test is held out until refit.
    bohb_params, bohb_history = run_bohb_search(Xtr3200, ytr, Xva3200, yva, output_prefix="bohb_64x64")
    bohb_pred, bohb_prob, bohb_model = fit_bohb_selected_model(
        Xtr3200, ytr, Xva3200, yva, Xte3200, bohb_params)
    bohb_result = {
        "resolution": "64x64", "optimizer": "BOHB",
        "test_accuracy": float(accuracy_score(yte, bohb_pred)),
        "test_macro_f1": float(f1_score(yte, bohb_pred, average="macro", zero_division=0)),
        "test_macro_auroc_ovr": float(roc_auc_score(
            label_binarize(yte, classes=np.arange(len(EXPECTED_CLASS_NAMES))),
            bohb_prob, average="macro")) if len(np.unique(yte)) == len(EXPECTED_CLASS_NAMES) else None,
        "test_set_used_during_search": False,
        "input_representation": "3,200-D concatenated frozen DenseNet201 + EfficientNetV2L features",
        "learned_embedding_dimension": 128,
        "best_parameters": bohb_params,
    }
    (REPORTS_DIR / "bohb_64x64_test_evaluation.json").write_text(json.dumps(bohb_result, indent=2))
    del bohb_model

    scale_rows=[]
    for policy,(a,b,c,scaler) in scale_3200d_train_only(Xtr3200,Xva3200,Xte3200).items():
        cb=CatBoostClassifier(iterations=params64["iterations"],learning_rate=params64["learning_rate"],
            depth=params64["depth"],l2_leaf_reg=params64["l2_leaf_reg"],loss_function="MultiClass",
            random_seed=RANDOM_SEED,verbose=False,allow_writing_files=False,thread_count=-1)
        cb.fit(a,ytr); vp=cb.predict(b).reshape(-1).astype(int); tp=cb.predict(c).reshape(-1).astype(int)
        scale_rows.append({"resolution":"64x64","representation":"original_3200D_concat",
            "configuration":policy,"fused_dimension":3200,"scaler_fit_partition":"train_only" if scaler is not None else "none",
            "validation_accuracy":float(accuracy_score(yva,vp)),"validation_macro_f1":float(f1_score(yva,vp,average="macro",zero_division=0)),
            "test_accuracy_descriptive_only":float(accuracy_score(yte,tp)),"test_macro_f1_descriptive_only":float(f1_score(yte,tp,average="macro",zero_division=0)),
            "catboost_params_source":"Phase-1 GWO validation-selected parameters; held constant across scaling variants"})
        cb.save_model(str(MODELS_DIR/f"catboost_64x64_3200d_{policy}.cbm"))
    pd.DataFrame(scale_rows).to_csv(REPORTS_DIR/"feature_scaling_ablation_3200d.csv",index=False)

    # Repeated 2x5 grouped CV: fold-specific learned heads, inner-fold GWO.
    Xall=np.concatenate([Xtr3200,Xva3200,Xte3200],axis=0)
    all_df=pd.concat([train_df,val_df,test_df],ignore_index=True)
    yall=all_df.class_name.map(CLASS_TO_INDEX).to_numpy(dtype=np.int32)
    groups=all_df.group_id.to_numpy()
    cv_fold,cv_summary=repeated_group_cv_from_frozen_backbone_features(Xall,yall,groups)

    # Resolution sensitivity: same split, same model architecture, optimizer, batch and epochs.
    resolution_rows=[]
    base64=pd.read_csv(PHASE1_ROOT/"reports"/"resolution_analysis.csv")
    if len(base64)!=1 or str(base64.iloc[0]["resolution"])!="64x64":
        raise ValueError("Unexpected Phase-1 64x64 baseline report.")
    resolution_rows.append(base64.iloc[0].to_dict())
    # Carry forward the original 64x64 figures/class metrics without modifying Phase 1.
    for fname in ("learning_curves_64x64.png","confusion_matrix_64x64.png","roc_curve_64x64.png"):
        source_plot=PHASE1_ROOT/"plots"/fname
        if source_plot.is_file(): shutil.copy2(source_plot,PLOTS_DIR/fname)
    source_class=PHASE1_ROOT/"reports"/"class_wise_audit_64x64.csv"
    if source_class.is_file(): shutil.copy2(source_class,REPORTS_DIR/"class_wise_audit_64x64.csv")
    (REPORTS_DIR/"figure_provenance_64x64.json").write_text(json.dumps({
        "resolution":"64x64","evaluation_partition":"held-out test","test_images":int(len(test_df)),
        "model":"DenseNet201 + EfficientNetV2L fusion embedding + CatBoost",
        "source":"frozen Phase-1 64x64 run; copied without modification",
        "split_manifest":"frozen_phase1_split_manifest.csv","seed":RANDOM_SEED,
        "training_epochs_configured":EPOCHS,"batch_size":BATCH_SIZE,
        "figures":["confusion_matrix_64x64.png","roc_curve_64x64.png","learning_curves_64x64.png"]},indent=2))
    e2e_rows=[]
    # 64x64 end-to-end timing and weight provenance.
    e2e64=full_pipeline_latency(model64,test_df,(64,64),cb64,repetitions=2); e2e_rows.append(e2e64)
    for size in ((128,128),(224,224)):
        tag=f"{size[0]}x{size[1]}"
        print(f"\n=== Controlled resolution run: {tag} ===")
        train_ds=make_dataset(train_df,size,training=True)
        val_ds=make_dataset(val_df,size,training=False)
        test_ds=make_dataset(test_df,size,training=False)
        tf.keras.utils.set_random_seed(RANDOM_SEED)
        model=build_fusion_model(size,len(EXPECTED_CLASS_NAMES))
        hist=model.fit(train_ds,validation_data=val_ds,epochs=EPOCHS,verbose=1,
            callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=2,restore_best_weights=True),
                      tf.keras.callbacks.ModelCheckpoint(str(MODELS_DIR/f"fusion_{tag}_best.keras"),monitor="val_loss",save_best_only=True)])
        pd.DataFrame(hist.history).to_csv(REPORTS_DIR/f"training_history_{tag}.csv",index=False)
        # High-resolution figure provenance: exact split, sample counts, model and epoch details.
        fig,ax=plt.subplots(1,2,figsize=(12,4))
        ax[0].plot(hist.history.get("accuracy",[]),label="train"); ax[0].plot(hist.history.get("val_accuracy",[]),label="validation")
        ax[0].set(title=f"Accuracy — {tag}",xlabel="Epoch",ylabel="Accuracy"); ax[0].legend()
        ax[1].plot(hist.history.get("loss",[]),label="train"); ax[1].plot(hist.history.get("val_loss",[]),label="validation")
        ax[1].set(title=f"Loss — {tag}",xlabel="Epoch",ylabel="Loss"); ax[1].legend()
        fig.tight_layout(); fig.savefig(PLOTS_DIR/f"learning_curves_{tag}.png",dpi=300); plt.close(fig)
        concat_dim=int(model.get_layer("fusion_concat_3200").output.shape[-1]); emb_dim=int(model.get_layer("fusion_embedding_128").output.shape[-1])
        if (concat_dim,emb_dim)!=(3200,128): raise AssertionError("Fusion architecture dimension changed.")
        softprob=model.predict(test_ds,verbose=0); softpred=np.argmax(softprob,axis=1)
        Xtr,yt,_=extract_embeddings(model,train_df,size); Xv,yv,_=extract_embeddings(model,val_df,size); Xt,yt2,_=extract_embeddings(model,test_df,size)
        if not np.array_equal(yt2,y_test): raise AssertionError("Test label order mismatch.")
        params,glog=gwo_tune_catboost(Xtr,yt,Xv,yv)
        glog.to_csv(REPORTS_DIR/f"gwo_convergence_log_{tag}.csv",index=False)
        (REPORTS_DIR/f"gwo_best_parameters_{tag}.json").write_text(json.dumps(params,indent=2))
        raw=CatBoostClassifier(iterations=params["iterations"],learning_rate=params["learning_rate"],depth=params["depth"],
            l2_leaf_reg=params["l2_leaf_reg"],loss_function="MultiClass",random_seed=RANDOM_SEED,
            verbose=False,allow_writing_files=False,thread_count=-1)
        raw.fit(Xtr,yt); prob=raw.predict_proba(Xt); pred=np.argmax(prob,axis=1)
        cls,_=class_metrics(y_test,pred,prob); cls.to_csv(REPORTS_DIR/f"class_wise_audit_{tag}.csv",index=False)
        save_confusion_and_roc(y_test,pred,prob,tag)
        (REPORTS_DIR/f"figure_provenance_{tag}.json").write_text(json.dumps({
            "resolution":tag,"evaluation_partition":"held-out test","test_images":int(len(test_df)),
            "model":"DenseNet201 + EfficientNetV2L fusion embedding + CatBoost",
            "split_manifest":"frozen_phase1_split_manifest.csv","seed":RANDOM_SEED,
            "training_epochs_configured":EPOCHS,"batch_size":BATCH_SIZE,
            "figures":[f"confusion_matrix_{tag}.png",f"roc_curve_{tag}.png",f"learning_curves_{tag}.png"]},indent=2))
        resolution_rows.append({"resolution":tag,"train_images":len(train_df),"validation_images":len(val_df),"test_images":len(test_df),
            "train_exact_duplicate_clusters":int(train_df.group_id.nunique()),"validation_exact_duplicate_clusters":int(val_df.group_id.nunique()),
            "test_exact_duplicate_clusters":int(test_df.group_id.nunique()),"fusion_concat_dimension":concat_dim,"fusion_embedding_dimension":emb_dim,
            "total_parameters":int(model.count_params()),"catboost_test_accuracy":float(accuracy_score(y_test,pred)),
            "catboost_test_macro_f1":float(f1_score(y_test,pred,average="macro",zero_division=0)),
            "softmax_test_accuracy":float(accuracy_score(y_test,softpred)),
            "softmax_test_macro_f1":float(f1_score(y_test,softpred,average="macro",zero_division=0)),"flops_profile":try_flops(model)})
        raw.save_model(str(MODELS_DIR/f"catboost_{tag}_final.cbm")); model.save(str(MODELS_DIR/f"fusion_{tag}_final.keras"))
        e2e_rows.append(full_pipeline_latency(model,test_df,size,raw,repetitions=2))
        del model,raw,train_ds,val_ds,test_ds; tf.keras.backend.clear_session(); gc.collect()

    pd.DataFrame(resolution_rows).to_csv(REPORTS_DIR/"resolution_sensitivity_64_128_224.csv",index=False)
    pd.DataFrame(e2e_rows).to_csv(REPORTS_DIR/"end_to_end_latency_all_resolutions.csv",index=False)

    # Improve the paired 64x64 bootstrap report with clearly named model CIs.
    pfile=PHASE1_ROOT/"reports"/"paired_test_predictions.csv"
    pp=pd.read_csv(pfile)
    y=pp.true_label.to_numpy(); pa=pp.catboost_prediction.to_numpy(); pb=pp.softmax_prediction.to_numpy(); gg=pp.group_id.to_numpy()
    detailed=paired_group_bootstrap_detailed(y,pa,pb,gg)
    detailed["paired_sign_flip_permutation_p_value_accuracy"]=paired_group_permutation_pvalue(y,pa,pb,gg)
    (REPORTS_DIR/"paired_group_bootstrap_detailed.json").write_text(json.dumps(detailed,indent=2))

    # Expanded reproducibility: data manifest hash, frozen-backbone hashes, hardware and software.
    data_manifest_hash=hashlib.sha256(pd.util.hash_pandas_object(split_df[["path","sha256","partition"]],index=False).values.tobytes()).hexdigest()
    weight_hashes={"densenet201_and_efficientnetv2l_frozen_weights_sha256":hash_model_weights(model64),
                   "pretrained_weight_source":"Keras Applications ImageNet weights; backbones frozen (UNFREEZE_LAST_N=0)"}
    try:
        git_commit=subprocess.check_output(["git","rev-parse","HEAD"],stderr=subprocess.DEVNULL,text=True).strip()
    except Exception: git_commit=None
    try:
        import psutil
        ram_total=int(psutil.virtual_memory().total); ram_available=int(psutil.virtual_memory().available)
    except Exception: ram_total=ram_available=None
    hardware={"cpu_count":os.cpu_count(),"gpu_devices":[d.name for d in tf.config.list_physical_devices("GPU")],
              "system_ram_total_bytes":ram_total,"system_ram_available_bytes_at_capture":ram_available}
    try:
        script_path=Path(__file__)
        script_sha=sha256_file(script_path) if script_path.is_file() else None
    except Exception: script_sha=None
    repro={"created_utc":datetime.now(timezone.utc).isoformat(),"python":sys.version,"platform":platform.platform(),
        "tensorflow":tf.__version__,"numpy":np.__version__,"pandas":pd.__version__,"scikit_learn":__import__("sklearn").__version__,
        "catboost":__import__("catboost").__version__,"seed":RANDOM_SEED,"batch_size":BATCH_SIZE,"epochs":EPOCHS,
        "optimizer":"Adam","learning_rate":3e-4,"early_stopping":{"monitor":"val_loss","patience":2,"restore_best_weights":True},
        "dataset_root":str(DATASET_ROOT),"dataset_image_count":int(len(split_df)),"dataset_split_manifest_sha256":data_manifest_hash,
        "dataset_access_date":"not supplied; execution timestamp recorded instead","pretrained_weights":weight_hashes,
        "hardware":hardware,"git_commit":git_commit,"script_sha256":script_sha,
        "grouping":"SHA-256 exact duplicate clusters only; not patient groups"}
    (REPORTS_DIR/"reproducibility_package_expanded.json").write_text(json.dumps(repro,indent=2))
    (REPORTS_DIR/"gwo_protocol.json").write_text(json.dumps({"optimizer":"Grey Wolf Optimizer","objective":"validation macro-F1",
        "search_space":{"learning_rate":[0.01,0.20],"depth":[4,10],"l2_leaf_reg":[1.0,10.0]},
        "agents":GWO_AGENTS,"iterations":GWO_ITERATIONS,"catboost_iterations":CATBOOST_ITERATIONS,"seed":RANDOM_SEED,
        "test_set_access_during_search":False,"BOHB":{"implemented":True,"budget_range":[BOHB_MIN_BUDGET,BOHB_MAX_BUDGET],"trials":BOHB_ITERATIONS,"objective":"validation macro-F1","reference_config":BOHB_REFERENCE_CONFIG}},indent=2))

    # Archive only files actually produced in this remediation run.
    archive=OUTPUT_ROOT/"complete_experiment_outputs.zip"
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for base in (REPORTS_DIR,PLOTS_DIR,MODELS_DIR):
            for p in base.rglob("*"):
                if p.is_file(): z.write(p,p.relative_to(OUTPUT_ROOT))
    print("\nALL EXPERIMENTS COMPLETE")
    print("BOHB selected parameters:", (REPORTS_DIR/"bohb_64x64_best_parameters.json"))
    print("Evidence archive:",archive)
    print("Patient-level independence remains UNVERIFIED; no patient IDs were inferred.")


if __name__ == "__main__":
    # Complete standalone sequence: create the frozen 64x64 baseline first,
    # then reuse its exact split/checkpoints for 128x128 and 224x224 remediation.
    run()
    run_resolution_and_optimization()
