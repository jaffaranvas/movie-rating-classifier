"""
Movie Rating Classifier - training & evaluation script
======================================================

Turns the continuous `Audience_Rating` into 3 balanced classes (Low / Medium / High)
with pd.qcut, then compares KNN, Decision Tree and Random Forest using a leak-free
scikit-learn Pipeline + ColumnTransformer.

Usage (Windows PowerShell):
    python train_and_eval.py
    python train_and_eval.py --data "C:\\path\\to\\movie_preference_dataset.csv"

Data lookup order:
    1. --data argument
    2. MOVIE_DATA_PATH environment variable
    3. movie_preference_dataset.csv next to this script
    4. The default Downloads path used when this project was created

Everything the Streamlit app needs is saved to ./artifacts/.
"""

import argparse
import json
import os
import re
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
APP_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = APP_DIR / "artifacts"
MODEL_DIR = ARTIFACT_DIR / "models"

DEFAULT_DATA_PATH = (
    r"C:\Users\fayas\Downloads\movie-prediction-analysis (4)"
    r"\movie-prediction-analysis (2)\movie-prediction-analysis"
    r"\movie_preference_dataset.csv"
)
DATA_FILE_NAME = "movie_preference_dataset.csv"

CLASS_LABELS = ["Low", "Medium", "High"]
RANDOM_STATE = 42
TARGET_CLASS_COL = "Rating_Class"


# --------------------------------------------------------------------------- #
# Helpers: locating and loading data
# --------------------------------------------------------------------------- #
def _norm(name):
    """Lower-case a column name and strip everything except letters/digits."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def resolve_data_path(cli_path=None):
    """Return the first existing dataset path from the lookup order above."""
    candidates = [
        cli_path,
        os.environ.get("MOVIE_DATA_PATH"),
        APP_DIR / DATA_FILE_NAME,
        DEFAULT_DATA_PATH,
    ]
    for cand in candidates:
        if cand and Path(cand).is_file():
            return Path(cand)
    raise FileNotFoundError(
        "Could not find the dataset. Copy movie_preference_dataset.csv into "
        f"{APP_DIR} or run:\n  python train_and_eval.py --data \"C:\\path\\to\\file.csv\""
    )


def load_raw(path):
    """Read a CSV, falling back to latin-1 if UTF-8 fails."""
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1")


# --------------------------------------------------------------------------- #
# Helpers: column detection (robust to slightly different column names)
# --------------------------------------------------------------------------- #
def find_target_column(df):
    """Find the continuous audience rating column, tolerating naming variants."""
    norm_map = {c: _norm(c) for c in df.columns}
    for col, n in norm_map.items():          # exact: Audience_Rating, audience rating...
        if n == "audiencerating":
            return col
    for col, n in norm_map.items():          # fuzzy: contains audience + rating
        if "audience" in n and "rating" in n:
            return col
    for col, n in norm_map.items():          # last resort: any rating column
        if "rating" in n:
            return col
    raise ValueError(f"No rating column found. Columns are: {list(df.columns)}")


def find_leakage_columns(df, target_col):
    """
    Columns that must NOT be features: any other rating/score column, plus any
    numeric column almost perfectly correlated with the target.
    """
    leaks = []
    target = pd.to_numeric(df[target_col], errors="coerce")
    for col in df.columns:
        if col == target_col:
            continue
        n = _norm(col)
        if "rating" in n or n in {"score", "audiencescore", "avgscore"}:
            leaks.append(col)
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            corr = df[col].corr(target)
            if pd.notna(corr) and abs(corr) > 0.999:
                leaks.append(col)
    return leaks


def find_identifier_columns(df):
    """Detect ID / free-text columns (unique per row) that carry no signal."""
    ids = []
    n_rows = len(df)
    for col in df.columns:
        n = _norm(col)
        nunique = df[col].nunique(dropna=True)
        name_is_id = n in {"id", "movieid", "userid", "index", "unnamed0"} or n.endswith("id")
        is_text = df[col].dtype == object
        if name_is_id and nunique > 0.9 * n_rows:
            ids.append(col)
        elif is_text and nunique > 50 and nunique > 0.5 * n_rows:
            ids.append(col)  # e.g. movie titles
    return ids


# --------------------------------------------------------------------------- #
# Step 1: cleaning + target creation
# --------------------------------------------------------------------------- #
def prepare_dataset(df_raw, verbose=True):
    """
    Clean the data, build the 3-class target and return (df_clean, X, y, info).
    Cleaning here is limited to row-level operations (whitespace, duplicates,
    missing target). Missing *feature* values are imputed inside the pipeline so
    the imputer is fit on training data only (no leakage).
    """
    df = df_raw.copy()
    df.columns = [str(c).strip() for c in df.columns]
    n_raw = len(df)

    # Strip whitespace in text cells and treat empty strings as missing.
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip().replace(
            {"": np.nan, "nan": np.nan, "NaN": np.nan, "None": np.nan, "NULL": np.nan})

    # Convert text columns that are really numbers (e.g. "7.5").
    for col in df.select_dtypes(include="object").columns:
        converted = pd.to_numeric(df[col], errors="coerce")
        non_null = df[col].notna().sum()
        if non_null > 0 and converted.notna().sum() >= 0.9 * non_null:
            df[col] = converted

    df = df.dropna(axis=1, how="all")          # fully empty columns
    df = df.drop_duplicates().reset_index(drop=True)
    n_dupes = n_raw - len(df)

    # Target: continuous rating -> 3 balanced classes.
    target_col = find_target_column(df)
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df = df.dropna(subset=[target_col]).reset_index(drop=True)

    try:
        df[TARGET_CLASS_COL] = pd.qcut(df[target_col], q=3, labels=CLASS_LABELS)
    except ValueError:
        # Many tied ratings can make quantile edges collide; rank first to break ties.
        df[TARGET_CLASS_COL] = pd.qcut(df[target_col].rank(method="first"),
                                       q=3, labels=CLASS_LABELS)
    df[TARGET_CLASS_COL] = df[TARGET_CLASS_COL].astype(str)
    bin_edges = df[target_col].quantile([0, 1 / 3, 2 / 3, 1]).round(4).tolist()

    # Features: drop target, leakage and identifier columns.
    leak_cols = [c for c in find_leakage_columns(df, target_col) if c != TARGET_CLASS_COL]
    id_cols = find_identifier_columns(df.drop(columns=[TARGET_CLASS_COL]))
    drop_cols = set([target_col, TARGET_CLASS_COL] + leak_cols + id_cols)
    X = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()
    y = df[TARGET_CLASS_COL]

    # Booleans behave like categories.
    for col in X.select_dtypes(include="bool").columns:
        X[col] = X[col].astype(str)

    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    info = {
        "target_col": target_col,
        "target_class_col": TARGET_CLASS_COL,
        "leakage_columns_dropped": leak_cols,
        "identifier_columns_dropped": id_cols,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "bin_edges": bin_edges,
        "rows_raw": int(n_raw),
        "duplicates_removed": int(n_dupes),
        "rows_clean": int(len(df)),
    }
    if verbose:
        print(f"Raw rows: {n_raw} | duplicates removed: {n_dupes} | clean rows: {len(df)}")
        print(f"Target column      : {target_col}")
        print(f"Class bin edges    : {bin_edges}")
        print(f"Leakage cols dropped: {leak_cols or 'none besides target'}")
        print(f"ID cols dropped     : {id_cols or 'none'}")
        print(f"Numeric features    : {numeric_cols}")
        print(f"Categorical features: {categorical_cols}")
        print("Class distribution:\n" + y.value_counts().reindex(CLASS_LABELS).to_string())
    return df, X, y, info


# --------------------------------------------------------------------------- #
# Step 2: pipeline construction
# --------------------------------------------------------------------------- #
def build_preprocessor(numeric_cols, categorical_cols):
    """StandardScaler for numeric, OneHotEncoder for categorical (+ safe imputers)."""
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    transformers = []
    if numeric_cols:
        transformers.append(("num", numeric_pipe, numeric_cols))
    if categorical_cols:
        transformers.append(("cat", categorical_pipe, categorical_cols))
    return ColumnTransformer(transformers)


def build_models():
    """The three classifiers being compared."""
    return {
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE,
                                                n_jobs=-1),
    }


# --------------------------------------------------------------------------- #
# Step 3: evaluation helpers
# --------------------------------------------------------------------------- #
def _clean_feature_name(name):
    return name.replace("num__", "").replace("cat__", "")


def feature_importances(rf_pipeline, numeric_cols, categorical_cols):
    """Per-encoded-feature and per-original-column importances from the Random Forest."""
    prep = rf_pipeline.named_steps["prep"]
    names = [_clean_feature_name(n) for n in prep.get_feature_names_out()]
    values = rf_pipeline.named_steps["clf"].feature_importances_
    detailed = (pd.DataFrame({"feature": names, "importance": values})
                .sort_values("importance", ascending=False).reset_index(drop=True))

    def original_column(feat):
        if feat in numeric_cols:
            return feat
        matches = [c for c in categorical_cols if feat.startswith(c + "_")]
        return max(matches, key=len) if matches else feat

    detailed["column"] = detailed["feature"].map(original_column)
    grouped = (detailed.groupby("column", as_index=False)["importance"].sum()
               .sort_values("importance", ascending=False).reset_index(drop=True))
    return detailed[["feature", "importance"]], grouped


def run_training(data_path=None, df_raw=None, verbose=True):
    """Full workflow: prepare data, train, evaluate, save artifacts. Returns results dict."""
    if df_raw is None:
        path = resolve_data_path(data_path)
        if verbose:
            print(f"Loading dataset: {path}")
        df_raw = load_raw(path)
    df_clean, X, y, info = prepare_dataset(df_raw, verbose=verbose)

    # 80/20 stratified split.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    rows, confusions, fitted, cv_scores = [], {}, {}, {}
    for name, clf in build_models().items():
        pipe = Pipeline([("prep", build_preprocessor(info["numeric_cols"],
                                                      info["categorical_cols"])),
                         ("clf", clf)])
        pipe.fit(X_train, y_train)
        pred_tr, pred_te = pipe.predict(X_train), pipe.predict(X_test)

        # 5-fold CV on the whole dataset with a fresh clone (preprocessing re-fit per fold).
        scores = cross_val_score(clone(pipe), X, y, cv=cv, scoring="accuracy")
        cv_scores[name] = scores.tolist()
        rows.append({
            "Model": name,
            "Train Accuracy": accuracy_score(y_train, pred_tr),
            "Test Accuracy": accuracy_score(y_test, pred_te),
            "Precision": precision_score(y_test, pred_te, average="weighted", zero_division=0),
            "Recall": recall_score(y_test, pred_te, average="weighted", zero_division=0),
            "F1 (weighted)": f1_score(y_test, pred_te, average="weighted", zero_division=0),
            "CV Accuracy (mean)": scores.mean(),
            "CV Accuracy (std)": scores.std(),
        })
        confusions[name] = confusion_matrix(y_test, pred_te, labels=CLASS_LABELS).tolist()
        fitted[name] = pipe

    metrics = pd.DataFrame(rows).round(4)
    detailed_imp, grouped_imp = feature_importances(
        fitted["Random Forest"], info["numeric_cols"], info["categorical_cols"])

    # Metadata the Streamlit app uses to build the prediction form dynamically.
    feature_meta = {}
    for col in info["numeric_cols"]:
        s = X[col].dropna()
        feature_meta[col] = {
            "type": "numeric",
            "min": float(s.min()), "max": float(s.max()), "median": float(s.median()),
            "is_int": bool(np.allclose(s, s.round())),
        }
    for col in info["categorical_cols"]:
        cats = sorted(X[col].dropna().astype(str).unique().tolist())
        feature_meta[col] = {"type": "categorical", "categories": cats[:200]}

    best = metrics.sort_values("Test Accuracy", ascending=False).iloc[0]
    results = {
        "info": info,
        "feature_columns": X.columns.tolist(),
        "feature_meta": feature_meta,
        "class_labels": CLASS_LABELS,
        "class_distribution": y.value_counts().reindex(CLASS_LABELS).astype(int).to_dict(),
        "metrics": metrics.to_dict(orient="records"),
        "confusion_matrices": confusions,
        "cv_scores": cv_scores,
        "importance_grouped": grouped_imp.to_dict(orient="records"),
        "importance_detailed": detailed_imp.head(40).to_dict(orient="records"),
        "best_model": best["Model"],
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
    }

    # Save artifacts.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, pipe in fitted.items():
        joblib.dump(pipe, MODEL_DIR / f"{name.replace(' ', '_').lower()}.joblib")
    with open(ARTIFACT_DIR / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    metrics.to_csv(ARTIFACT_DIR / "model_comparison.csv", index=False)
    grouped_imp.to_csv(ARTIFACT_DIR / "feature_importance.csv", index=False)
    df_clean.to_csv(ARTIFACT_DIR / "clean_data.csv", index=False)

    if verbose:
        print_report(results, metrics, grouped_imp)
        print(f"\nArtifacts saved to: {ARTIFACT_DIR}")
    return results


def print_report(results, metrics, grouped_imp):
    """Console summary of metrics, confusion matrices and key factors."""
    print("\n" + "=" * 70)
    print("MODEL COMPARISON (80/20 stratified split, 5-fold stratified CV)")
    print("=" * 70)
    print(metrics.to_string(index=False))
    for name, cm in results["confusion_matrices"].items():
        print(f"\nConfusion matrix - {name}  (rows = actual, cols = predicted)")
        print(pd.DataFrame(cm, index=CLASS_LABELS, columns=CLASS_LABELS).to_string())
    print("\nTop factors (Random Forest importance, summed per original column):")
    print(grouped_imp.head(8).round(4).to_string(index=False))
    print(f"\nBest model by test accuracy: {results['best_model']}")


# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description="Train & evaluate movie rating classifiers")
    parser.add_argument("--data", help="Path to movie_preference_dataset.csv")
    args = parser.parse_args()
    try:
        run_training(data_path=args.data)
    except (FileNotFoundError, ValueError) as err:
        print(f"ERROR: {err}")
        sys.exit(1)


if __name__ == "__main__":
    main()
