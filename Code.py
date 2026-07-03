from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


# =========================
# Configuration
# =========================

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

DATA_PATH = r"C:\Users\soman\OneDrive\Desktop\filename_please.csv"
OUTPUT_DIR = Path(r"C:\Users\soman\OneDrive\Desktop\mtl5_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Choose the classification label.
# "Shape_Class" -> Cuboid / Cylindrical / Spherical / Irregular / Ring
# "Object_Name"  -> 10 object categories
CLASS_COLUMN = "Shape_Class"

# Feature columns: 15 angles + 5 pressures
ANGLE_FEATURES = [
    f"{finger}_{joint}_deg"
    for finger in ["Thumb", "Index", "Middle", "Ring", "Little"]
    for joint in ["MCP", "PIP", "DIP"]
]
PRESSURE_FEATURES = [f"{finger}_Pressure_kPa" for finger in ["Thumb", "Index", "Middle", "Ring", "Little"]]
FEATURE_COLUMNS = ANGLE_FEATURES + PRESSURE_FEATURES

# Training settings
TEST_SIZE = 0.20
N_SPLITS = 5
BATCH_SIZE = 32
EPOCHS = 120
PATIENCE = 15
LOSS_WEIGHTS = {"class_out": 1.0, "reg_out": 1.0}

# SHAP settings
SHAP_BACKGROUND_SIZE = 50
SHAP_EXPLAIN_SIZE = 25

# If you want reproducible KFold shuffling
KFOLD_RANDOM_STATE = 42


# =========================
# Utilities
# =========================

def set_global_determinism(seed: int = 42) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


set_global_determinism(SEED)


@dataclass
class FoldMetrics:
    model_type: str
    fold: int
    train_loss: float
    val_loss: float
    val_class_accuracy: float
    val_class_precision_macro: float
    val_class_recall_macro: float
    val_class_f1_macro: float
    val_reg_mae: float
    val_reg_rmse: float
    val_reg_r2: float


@dataclass
class TestMetrics:
    model_type: str
    test_loss: float
    test_class_accuracy: float
    test_class_precision_macro: float
    test_class_recall_macro: float
    test_class_f1_macro: float
    test_reg_mae: float
    test_reg_rmse: float
    test_reg_r2: float


# -------------------------
# Target preparation
# -------------------------

def parse_numeric_from_string(s: str) -> float | None:
    """Extract the first float number from a string."""
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return None
    match = re.search(r"[-+]?(?:\d*\.\d+|\d+)", str(s))
    if match:
        return float(match.group())
    return None


def build_regression_target(df: pd.DataFrame) -> pd.Series:
    """Create a numeric size target in cm from the dataset.

    Priority:
    1. If a numeric size column already exists, use it.
    2. Otherwise, infer from Dimensions_cm using lookup rules.
    """
    lookup = {
        "Block_10cm3": 2.15,
        "Block_2_5cm3": 1.36,
        "Block_5cm3": 1.71,
        "Block_7_5cm3": 1.96,
        "Cricket_Ball": 7.20,
        "Stone": 6.00,
        "Pour_Water": 6.00,
        "Tube_2_25cm": 2.25,
        "Tube_1cm": 1.00,
        "Washer_Bolt": 3.00,
    }

    sizes = []
    for _, row in df.iterrows():
        obj = str(row.get("Object_Name", ""))
        dim = row.get("Dimensions_cm", None)

        val = None
        if obj in lookup:
            val = lookup[obj]
        if val is None:
            val = parse_numeric_from_string(dim)
        if val is None:
            val = 0.0

        sizes.append(float(val))

    return pd.Series(sizes, index=df.index, name="Size_Value_cm")


# -------------------------
# Data loading / preprocessing
# -------------------------

def load_and_prepare_data(
    csv_path: str,
    class_column: str = CLASS_COLUMN,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, LabelEncoder, pd.Series]:
    df = pd.read_csv(csv_path)

    missing_features = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing_features:
        raise ValueError(f"Missing expected sensor columns: {missing_features}")

    if class_column not in df.columns:
        raise ValueError(f"Classification column '{class_column}' not found in dataset.")

    # Classification label
    y_class_raw = df[class_column].astype(str).values
    le = LabelEncoder()
    y_class = le.fit_transform(y_class_raw)

    # Regression label
    y_reg = build_regression_target(df).values.astype(np.float32)

    X = df[FEATURE_COLUMNS].values.astype(np.float32)
    return df, X, y_class, le, pd.Series(y_reg, index=df.index, name="Size_Value_cm")


# -------------------------
# Model builders
# -------------------------

def build_mtl_model(model_type: str, input_shape: Tuple[int, int], num_classes: int) -> tf.keras.Model:
    """Build a shared-backbone MTL model with classification and regression heads."""
    inputs = tf.keras.Input(shape=input_shape, name="sensor_input")

    if model_type == "CNN":
        x = tf.keras.layers.Conv1D(32, kernel_size=3, padding="same", activation="relu")(inputs)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.MaxPooling1D(pool_size=2)(x)
        x = tf.keras.layers.Conv1D(64, kernel_size=3, padding="same", activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.MaxPooling1D(pool_size=2)(x)
        x = tf.keras.layers.Conv1D(128, kernel_size=3, padding="same", activation="relu")(x)
        x = tf.keras.layers.GlobalAveragePooling1D()(x)

    elif model_type == "RNN":
        x = tf.keras.layers.SimpleRNN(64, return_sequences=True)(inputs)
        x = tf.keras.layers.Dropout(0.2)(x)
        x = tf.keras.layers.SimpleRNN(64, return_sequences=False)(x)
        x = tf.keras.layers.Dense(64, activation="relu")(x)

    elif model_type == "LSTM":
        x = tf.keras.layers.LSTM(64, return_sequences=True)(inputs)
        x = tf.keras.layers.Dropout(0.2)(x)
        x = tf.keras.layers.LSTM(64, return_sequences=False)(x)
        x = tf.keras.layers.Dense(64, activation="relu")(x)

    else:
        raise ValueError("model_type must be one of: CNN, RNN, LSTM")

    # Shared dense block
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    x = tf.keras.layers.Dense(32, activation="relu")(x)

    # Heads
    class_out = tf.keras.layers.Dense(num_classes, activation="softmax", name="class_out")(x)
    reg_out = tf.keras.layers.Dense(1, activation="linear", name="reg_out")(x)

    model = tf.keras.Model(inputs=inputs, outputs=[class_out, reg_out], name=f"MTL_{model_type}")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss={"class_out": "sparse_categorical_crossentropy", "reg_out": "mse"},
        loss_weights=LOSS_WEIGHTS,
        metrics={
            "class_out": ["accuracy"],
            "reg_out": [tf.keras.metrics.MeanAbsoluteError(name="mae")],
        },
    )
    return model


# -------------------------
# Training / evaluation helpers
# -------------------------

def make_sequences(X: np.ndarray) -> np.ndarray:
    """Reshape tabular features to (samples, timesteps, channels=1)."""
    return X.reshape((X.shape[0], X.shape[1], 1))


def compute_reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse,
        "r2": float(r2_score(y_true, y_pred)),
    }


def compute_class_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def fit_with_cv(
    model_type: str,
    X_train: np.ndarray,
    y_train_class: np.ndarray,
    y_train_reg: np.ndarray,
    num_classes: int,
    output_dir: Path,
) -> pd.DataFrame:
    """Run K-fold CV on the training set only and return fold metrics."""
    kf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=KFOLD_RANDOM_STATE)
    fold_rows: List[FoldMetrics] = []

    for fold, (idx_tr, idx_val) in enumerate(kf.split(X_train, y_train_class), start=1):
        print(f"\n[{model_type}] Fold {fold}/{N_SPLITS}")

        X_tr, X_val = X_train[idx_tr], X_train[idx_val]
        yc_tr, yc_val = y_train_class[idx_tr], y_train_class[idx_val]
        yr_tr, yr_val = y_train_reg[idx_tr], y_train_reg[idx_val]

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_val_s = scaler.transform(X_val)

        X_tr_seq = make_sequences(X_tr_s)
        X_val_seq = make_sequences(X_val_s)

        model = build_mtl_model(model_type, input_shape=(X_train.shape[1], 1), num_classes=num_classes)

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=PATIENCE,
                restore_best_weights=True,
            )
        ]

        history = model.fit(
            X_tr_seq,
            {"class_out": yc_tr, "reg_out": yr_tr},
            validation_data=(X_val_seq, {"class_out": yc_val, "reg_out": yr_val}),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            verbose=0,
            callbacks=callbacks,
        )

        y_val_class_prob, y_val_reg_pred = model.predict(X_val_seq, verbose=0)
        y_val_class_pred = np.argmax(y_val_class_prob, axis=1)
        y_val_reg_pred = y_val_reg_pred.reshape(-1)

        class_metrics = compute_class_metrics(yc_val, y_val_class_pred)
        reg_metrics = compute_reg_metrics(yr_val, y_val_reg_pred)

        fold_metrics = FoldMetrics(
            model_type=model_type,
            fold=fold,
            train_loss=float(np.min(history.history["loss"])),
            val_loss=float(np.min(history.history["val_loss"])),
            val_class_accuracy=class_metrics["accuracy"],
            val_class_precision_macro=class_metrics["precision_macro"],
            val_class_recall_macro=class_metrics["recall_macro"],
            val_class_f1_macro=class_metrics["f1_macro"],
            val_reg_mae=reg_metrics["mae"],
            val_reg_rmse=reg_metrics["rmse"],
            val_reg_r2=reg_metrics["r2"],
        )
        fold_rows.append(fold_metrics)

        pd.DataFrame(history.history).to_csv(output_dir / f"{model_type}_fold{fold}_history.csv", index=False)

        print(
            f"Fold {fold} | Acc={fold_metrics.val_class_accuracy:.4f} | "
            f"F1={fold_metrics.val_class_f1_macro:.4f} | RMSE={fold_metrics.val_reg_rmse:.4f} | "
            f"R2={fold_metrics.val_reg_r2:.4f}"
        )

    fold_df = pd.DataFrame([asdict(x) for x in fold_rows])
    fold_df.to_csv(output_dir / f"{model_type}_fold_metrics.csv", index=False)
    return fold_df


def train_final_model(
    model_type: str,
    X_train: np.ndarray,
    y_train_class: np.ndarray,
    y_train_reg: np.ndarray,
    num_classes: int,
) -> Tuple[tf.keras.Model, StandardScaler]:
    """Train a final model on the full training split and return the fitted scaler."""
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_train_seq = make_sequences(X_train_s)

    model = build_mtl_model(model_type, input_shape=(X_train.shape[1], 1), num_classes=num_classes)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="loss",
            patience=PATIENCE,
            restore_best_weights=True,
        )
    ]
    model.fit(
        X_train_seq,
        {"class_out": y_train_class, "reg_out": y_train_reg},
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=0,
        callbacks=callbacks,
    )
    return model, scaler


def evaluate_model(
    model_type: str,
    model: tf.keras.Model,
    scaler: StandardScaler,
    X_test: np.ndarray,
    y_test_class: np.ndarray,
    y_test_reg: np.ndarray,
    output_dir: Path,
    label_encoder: LabelEncoder,
) -> TestMetrics:
    X_test_s = scaler.transform(X_test)
    X_test_seq = make_sequences(X_test_s)

    y_test_class_prob, y_test_reg_pred = model.predict(X_test_seq, verbose=0)
    y_test_class_pred = np.argmax(y_test_class_prob, axis=1)
    y_test_reg_pred = y_test_reg_pred.reshape(-1)

    class_metrics = compute_class_metrics(y_test_class, y_test_class_pred)
    reg_metrics = compute_reg_metrics(y_test_reg, y_test_reg_pred)

    eval_result = model.evaluate(
        X_test_seq,
        {"class_out": y_test_class, "reg_out": y_test_reg},
        verbose=0,
        return_dict=True,
    )

    pred_df = pd.DataFrame(
        {
            "y_true_class": label_encoder.inverse_transform(y_test_class),
            "y_pred_class": label_encoder.inverse_transform(y_test_class_pred),
            "y_true_reg": y_test_reg,
            "y_pred_reg": y_test_reg_pred,
        }
    )
    pred_df.to_csv(output_dir / f"{model_type}_test_predictions.csv", index=False)

    report = classification_report(
        y_test_class,
        y_test_class_pred,
        target_names=list(label_encoder.classes_),
        zero_division=0,
    )
    with open(output_dir / f"{model_type}_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report)

    test_metrics = TestMetrics(
        model_type=model_type,
        test_loss=float(eval_result["loss"]),
        test_class_accuracy=class_metrics["accuracy"],
        test_class_precision_macro=class_metrics["precision_macro"],
        test_class_recall_macro=class_metrics["recall_macro"],
        test_class_f1_macro=class_metrics["f1_macro"],
        test_reg_mae=reg_metrics["mae"],
        test_reg_rmse=reg_metrics["rmse"],
        test_reg_r2=reg_metrics["r2"],
    )

    with open(output_dir / f"{model_type}_test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(asdict(test_metrics), f, indent=2)

    return test_metrics


# -------------------------
# SHAP helpers
# -------------------------

def _sanitize_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_")


def _wrap_predict_fn_class(model: tf.keras.Model, scaler: StandardScaler):
    @tf.function(reduce_retracing=True)
    def _predict_tensor(x):
        return model(x, training=False)[0]

    def predict_fn(X: np.ndarray) -> np.ndarray:
        Xs = scaler.transform(X)
        Xseq = make_sequences(Xs).astype(np.float32)
        return _predict_tensor(tf.convert_to_tensor(Xseq)).numpy()

    return predict_fn


def _wrap_predict_fn_reg(model: tf.keras.Model, scaler: StandardScaler):
    @tf.function(reduce_retracing=True)
    def _predict_tensor(x):
        return model(x, training=False)[1]

    def predict_fn(X: np.ndarray) -> np.ndarray:
        Xs = scaler.transform(X)
        Xseq = make_sequences(Xs).astype(np.float32)
        return _predict_tensor(tf.convert_to_tensor(Xseq)).numpy().reshape(-1, 1)

    return predict_fn


def _to_explanation(shap_vals: np.ndarray, X_ref: np.ndarray, feature_names: List[str]) -> shap.Explanation:
    shap_vals = np.asarray(shap_vals)
    X_ref = np.asarray(X_ref)

    if shap_vals.ndim != 2:
        raise ValueError(f"Expected 2D SHAP values, got shape {shap_vals.shape}")

    return shap.Explanation(
        values=shap_vals,
        base_values=np.zeros(X_ref.shape[0], dtype=float),
        data=X_ref,
        feature_names=feature_names,
    )


def _save_beeswarm_and_bar(
    shap_vals: np.ndarray,
    X_ref: np.ndarray,
    feature_names: List[str],
    title_prefix: str,
    file_prefix: str,
    output_dir: Path,
    max_display: int = 20,
) -> None:
    exp = _to_explanation(shap_vals, X_ref, feature_names)

    plt.figure(figsize=(11, 7))
    shap.plots.beeswarm(
        exp,
        max_display=max_display,
        show=False,
        color_bar=True,
    )
    plt.title(f"{title_prefix} - Beeswarm", fontsize=14)
    plt.tight_layout()
    plt.savefig(output_dir / f"{file_prefix}_beeswarm.png", dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(11, 7))
    shap.plots.bar(
        exp,
        max_display=max_display,
        show=False,
    )
    plt.title(f"{title_prefix} - Bar", fontsize=14)
    plt.tight_layout()
    plt.savefig(output_dir / f"{file_prefix}_bar.png", dpi=300, bbox_inches="tight")
    plt.close()


def _normalize_classification_shap_values(class_shap_values, n_classes: int):
    """
    Normalize SHAP classification output to a list of 2D arrays, one per class.

    Handles:
    - list of 2D arrays
    - 3D array shaped (samples, features, classes)
    - 2D array fallback for binary classification
    """
    if isinstance(class_shap_values, list):
        return [np.asarray(v) for v in class_shap_values]

    arr = np.asarray(class_shap_values)

    if arr.ndim == 3:
        return [arr[:, :, i] for i in range(arr.shape[2])]

    if arr.ndim == 2 and n_classes == 2:
        return [-arr, arr]

    if arr.ndim == 2 and n_classes == 1:
        return [arr]

    raise ValueError(f"Unexpected classification SHAP shape: {arr.shape}")


def _stratified_sample_indices(y: np.ndarray, n_samples: int) -> np.ndarray:
    y = np.asarray(y)
    unique_classes = np.unique(y)
    per_class = max(1, n_samples // len(unique_classes))

    indices = []
    for c in unique_classes:
        class_idx = np.where(y == c)[0]
        take = min(per_class, len(class_idx))
        indices.extend(np.random.choice(class_idx, size=take, replace=False).tolist())

    if len(indices) < n_samples:
        remaining = np.setdiff1d(np.arange(len(y)), np.array(indices, dtype=int), assume_unique=False)
        extra = min(n_samples - len(indices), len(remaining))
        if extra > 0:
            indices.extend(np.random.choice(remaining, size=extra, replace=False).tolist())

    return np.array(indices[:n_samples], dtype=int)


def create_shap_plots(
    model_type: str,
    model: tf.keras.Model,
    scaler: StandardScaler,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train_class: np.ndarray,
    feature_names: List[str],
    output_dir: Path,
    label_encoder: LabelEncoder,
) -> None:
    """
    Create SHAP plots for:
    - classification head: one beeswarm + one bar plot per class
    - regression head: one beeswarm + one bar plot
    """
    shap_dir = output_dir / "shap"
    shap_dir.mkdir(parents=True, exist_ok=True)

    bg_size = min(SHAP_BACKGROUND_SIZE, len(X_train))
    ex_size = min(SHAP_EXPLAIN_SIZE, len(X_test))

    if bg_size < 2 or ex_size < 1:
        print(f"[{model_type}] Not enough samples for SHAP.")
        return

    bg_idx = _stratified_sample_indices(y_train_class, bg_size)
    if len(bg_idx) < bg_size:
        bg_idx = np.random.choice(len(X_train), size=bg_size, replace=False)

    ex_idx = np.random.choice(len(X_test), size=ex_size, replace=False)

    X_bg = X_train[bg_idx]
    X_ex = X_test[ex_idx]

    # --------------------
    # Classification SHAP
    # --------------------
    print(f"Creating SHAP classification explanation for {model_type}...")
    class_predict_fn = _wrap_predict_fn_class(model, scaler)
    class_explainer = shap.KernelExplainer(class_predict_fn, X_bg)
    class_shap_values = class_explainer.shap_values(X_ex, nsamples=100)

    class_names = list(label_encoder.classes_)
    shap_by_class = _normalize_classification_shap_values(class_shap_values, len(class_names))
    n_classes_to_plot = min(len(shap_by_class), len(class_names))

    for class_idx in range(n_classes_to_plot):
        class_name = _sanitize_name(class_names[class_idx])
        title_prefix = f"{model_type} - SHAP (Classification head) - Class: {class_names[class_idx]}"
        file_prefix = f"{model_type}_shap_class_{class_idx}_{class_name}"

        _save_beeswarm_and_bar(
            shap_vals=shap_by_class[class_idx],
            X_ref=X_ex,
            feature_names=feature_names,
            title_prefix=title_prefix,
            file_prefix=file_prefix,
            output_dir=shap_dir,
            max_display=min(20, len(feature_names)),
        )

    # --------------------
    # Regression SHAP
    # --------------------
    print(f"Creating SHAP regression explanation for {model_type}...")
    reg_predict_fn = _wrap_predict_fn_reg(model, scaler)
    reg_explainer = shap.KernelExplainer(reg_predict_fn, X_bg)
    reg_shap_values = reg_explainer.shap_values(X_ex, nsamples=100)

    if isinstance(reg_shap_values, list):
        reg_shap_vals = np.asarray(reg_shap_values[0])
    else:
        reg_shap_vals = np.asarray(reg_shap_values)

    # Handle shapes like (samples, features, 1)
    if reg_shap_vals.ndim == 3 and reg_shap_vals.shape[-1] == 1:
        reg_shap_vals = np.squeeze(reg_shap_vals, axis=-1)

    if reg_shap_vals.ndim != 2:
        raise ValueError(f"Unexpected regression SHAP shape: {reg_shap_vals.shape}")

    _save_beeswarm_and_bar(
        shap_vals=reg_shap_vals,
        X_ref=X_ex,
        feature_names=feature_names,
        title_prefix=f"{model_type} - SHAP (Regression head)",
        file_prefix=f"{model_type}_shap_reg",
        output_dir=shap_dir,
        max_display=min(20, len(feature_names)),
    )

    plt.close("all")


# -------------------------
# Main experiment
# -------------------------

def run_experiment():
    df, X, y_class, le, y_reg_series = load_and_prepare_data(DATA_PATH, CLASS_COLUMN)

    print("Dataset shape:", df.shape)
    print("Classification classes:", list(le.classes_))
    print("Features used:", FEATURE_COLUMNS)

    X_train, X_test, y_train_class, y_test_class, y_train_reg, y_test_reg = train_test_split(
        X,
        y_class,
        y_reg_series.values.astype(np.float32),
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=y_class,
    )

    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")

    all_fold_metrics = []
    all_test_metrics = []

    for model_type in ["CNN", "RNN", "LSTM"]:
        model_out = OUTPUT_DIR / model_type
        model_out.mkdir(parents=True, exist_ok=True)

        # 1) Cross-validation on the training split
        fold_df = fit_with_cv(
            model_type=model_type,
            X_train=X_train,
            y_train_class=y_train_class,
            y_train_reg=y_train_reg,
            num_classes=len(le.classes_),
            output_dir=model_out,
        )
        all_fold_metrics.append(fold_df)

        # 2) Final model on the full training split
        final_model, scaler = train_final_model(
            model_type=model_type,
            X_train=X_train,
            y_train_class=y_train_class,
            y_train_reg=y_train_reg,
            num_classes=len(le.classes_),
        )

        final_model.save(model_out / f"{model_type}_final_model.keras")

        # 3) Held-out test evaluation
        test_metrics = evaluate_model(
            model_type=model_type,
            model=final_model,
            scaler=scaler,
            X_test=X_test,
            y_test_class=y_test_class,
            y_test_reg=y_test_reg,
            output_dir=model_out,
            label_encoder=le,
        )
        all_test_metrics.append(asdict(test_metrics))

        # 4) SHAP plots
        create_shap_plots(
            model_type=model_type,
            model=final_model,
            scaler=scaler,
            X_train=X_train,
            X_test=X_test,
            y_train_class=y_train_class,
            feature_names=FEATURE_COLUMNS,
            output_dir=model_out,
            label_encoder=le,
        )

    # Save combined summaries
    fold_summary = pd.concat(all_fold_metrics, ignore_index=True)
    fold_summary.to_csv(OUTPUT_DIR / "all_models_fold_metrics.csv", index=False)

    test_summary = pd.DataFrame(all_test_metrics)
    test_summary.to_csv(OUTPUT_DIR / "all_models_test_metrics.csv", index=False)

    print("\n=========================")
    print("FOLD-WISE METRICS SUMMARY")
    print("=========================")
    print(fold_summary)

    print("\n=========================")
    print("TEST METRICS SUMMARY")
    print("=========================")
    print(test_summary)


if __name__ == "__main__":
    run_experiment()