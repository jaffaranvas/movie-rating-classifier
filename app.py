"""
Movie Rating Classifier - Streamlit app
=======================================
Run from PowerShell:
    pip install -r requirements.txt
    python train_and_eval.py        # optional: the app trains automatically if needed
    streamlit run app.py
"""

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import train_and_eval as te

st.set_page_config(page_title="Movie Rating Classifier", page_icon="🎬", layout="wide")

MODEL_FILES = {name: te.MODEL_DIR / f"{name.replace(' ', '_').lower()}.joblib"
               for name in ["KNN", "Decision Tree", "Random Forest"]}
LABELS = te.CLASS_LABELS


# --------------------------------------------------------------------------- #
# Loading / training
# --------------------------------------------------------------------------- #
def artifacts_ready():
    return (te.ARTIFACT_DIR / "results.json").is_file() and all(p.is_file() for p in MODEL_FILES.values())


@st.cache_resource(show_spinner=False)
def load_artifacts(_stamp):
    """Load results + fitted pipelines. `_stamp` busts the cache after retraining."""
    with open(te.ARTIFACT_DIR / "results.json", encoding="utf-8") as f:
        results = json.load(f)
    models = {name: joblib.load(path) for name, path in MODEL_FILES.items()}
    return results, models


def ensure_trained():
    """Train automatically on first launch if artifacts are missing."""
    if artifacts_ready():
        return True
    try:
        with st.spinner("No trained models found - training now (about a minute)..."):
            te.run_training(verbose=False)
        return True
    except FileNotFoundError as err:
        st.error(str(err))
        st.info("Upload the dataset CSV below to train the models.")
        up = st.file_uploader("movie_preference_dataset.csv", type="csv", key="first_upload")
        if up is not None:
            with st.spinner("Training..."):
                te.run_training(df_raw=pd.read_csv(up), verbose=False)
            st.rerun()
        return False


def predict_with_proba(pipe, frame):
    """Predict classes and return probabilities ordered Low, Medium, High."""
    pred = pipe.predict(frame)
    proba = pd.DataFrame(pipe.predict_proba(frame), columns=pipe.classes_)
    return pred, proba.reindex(columns=LABELS, fill_value=0.0)


# --------------------------------------------------------------------------- #
# Plot helpers
# --------------------------------------------------------------------------- #
def plot_confusion(cm, title):
    fig, ax = plt.subplots(figsize=(4, 3.4))
    cm = np.array(cm)
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    return fig


def plot_importance(df, title, top=15):
    top_df = df.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh(top_df.iloc[:, 0], top_df["importance"], color="#4C78A8")
    ax.set_xlabel("Importance")
    ax.set_title(title)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
st.title("🎬 Movie Rating Classifier")
st.caption("Predicts whether a movie's audience rating is Low, Medium or High "
           "(3 balanced classes built with quantile binning).")

if not ensure_trained():
    st.stop()

stamp = (te.ARTIFACT_DIR / "results.json").stat().st_mtime
results, models = load_artifacts(stamp)
info = results["info"]
metrics_df = pd.DataFrame(results["metrics"])

tab_predict, tab_compare, tab_graphs, tab_data = st.tabs(
    ["🔮 Predict", "📊 Model Comparison", "📈 Graphs", "🗂️ Dataset"])

# ------------------------------ Predict ------------------------------------ #
with tab_predict:
    st.subheader("Predict a movie's rating class")
    model_name = st.selectbox("Model", list(models), index=list(models).index(results["best_model"]))
    edges = info["bin_edges"]
    st.caption(f"Class definitions on **{info['target_col']}**: Low <= {edges[1]:.2f} < "
               f"Medium <= {edges[2]:.2f} < High")

    inputs = {}
    cols = st.columns(3)
    for i, col in enumerate(results["feature_columns"]):
        meta = results["feature_meta"][col]
        with cols[i % 3]:
            label = col.replace("_", " ")
            if meta["type"] == "numeric":
                if meta["is_int"]:
                    lo, hi, med = int(meta["min"]), int(meta["max"]), int(round(meta["median"]))
                    inputs[col] = st.number_input(label, min_value=lo, max_value=hi, value=med, step=1, key=col)
                else:
                    inputs[col] = st.number_input(label, min_value=float(meta["min"]),
                                                  max_value=float(meta["max"]),
                                                  value=float(meta["median"]), key=col)
            else:
                inputs[col] = st.selectbox(label, meta["categories"], key=col)

    if st.button("Predict", type="primary"):
        row = pd.DataFrame([inputs])[results["feature_columns"]]
        pred, proba = predict_with_proba(models[model_name], row)
        c1, c2 = st.columns([1, 2])
        c1.metric("Predicted class", pred[0])
        c1.metric("Confidence", f"{proba.iloc[0].max():.1%}")
        c2.write("**Class probabilities**")
        c2.bar_chart(proba.T.rename(columns={0: "Probability"}))

        # Show what all three models say, side by side.
        compare = []
        for name, pipe in models.items():
            p, pr = predict_with_proba(pipe, row)
            compare.append({"Model": name, "Prediction": p[0], **{k: f"{pr.iloc[0][k]:.1%}" for k in LABELS}})
        st.write("**All models**")
        st.dataframe(pd.DataFrame(compare), hide_index=True)

# --------------------------- Model comparison ------------------------------ #
with tab_compare:
    st.subheader("Model comparison")
    st.caption(f"80/20 stratified split (train={results['n_train']}, test={results['n_test']}), "
               "random_state=42. Cross-validation uses 5-fold stratified splits on all data.")
    st.dataframe(metrics_df, hide_index=True)
    st.success(f"Best model by test accuracy: **{results['best_model']}**")

    st.write("**5-fold CV accuracy per fold**")
    st.dataframe(pd.DataFrame(results["cv_scores"], index=[f"Fold {i}" for i in range(1, 6)]).round(4))

    fig, ax = plt.subplots(figsize=(7, 3.5))
    x = np.arange(len(metrics_df))
    ax.bar(x - 0.2, metrics_df["Train Accuracy"], 0.2, label="Train")
    ax.bar(x, metrics_df["Test Accuracy"], 0.2, label="Test")
    ax.bar(x + 0.2, metrics_df["CV Accuracy (mean)"], 0.2, label="5-fold CV")
    ax.set_xticks(x, metrics_df["Model"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig)
    st.caption("A large gap between train and test accuracy signals overfitting.")

# -------------------------------- Graphs ----------------------------------- #
with tab_graphs:
    st.subheader("Class distribution")
    dist = pd.Series(results["class_distribution"]).reindex(LABELS)
    st.bar_chart(dist)

    st.subheader("Confusion matrices (test set)")
    cm_cols = st.columns(3)
    for col, (name, cm) in zip(cm_cols, results["confusion_matrices"].items()):
        col.pyplot(plot_confusion(cm, name))

    st.subheader("Feature importance (Random Forest)")
    grouped = pd.DataFrame(results["importance_grouped"])
    detailed = pd.DataFrame(results["importance_detailed"])
    g1, g2 = st.columns(2)
    g1.pyplot(plot_importance(grouped, "By original column"))
    g2.pyplot(plot_importance(detailed, "By encoded feature"))
    top3 = ", ".join(grouped["column"].head(3))
    st.info(f"Key factors: **{top3}** have the largest influence on the predicted rating class.")

# ------------------------------- Dataset ----------------------------------- #
with tab_data:
    st.subheader("Cleaned dataset preview")
    clean = pd.read_csv(te.ARTIFACT_DIR / "clean_data.csv")
    st.write(f"{info['rows_clean']} rows after cleaning "
             f"({info['duplicates_removed']} duplicates removed).")
    st.write(f"Excluded from features: `{info['target_col']}`"
             + "".join(f", `{c}`" for c in info["leakage_columns_dropped"] + info["identifier_columns_dropped"]))
    st.dataframe(clean.head(50))

    st.subheader("Optional: upload your own CSV")
    upload = st.file_uploader("Upload a CSV", type="csv", key="upload")
    if upload is not None:
        up_df = pd.read_csv(upload)
        st.dataframe(up_df.head(20))
        action = st.radio("What would you like to do?",
                          ["Predict classes with the current model", "Retrain all models on this CSV"])
        if action.startswith("Predict"):
            batch_model = st.selectbox("Model", list(models), key="batch_model")
            feats = results["feature_columns"]
            up_df.columns = [str(c).strip() for c in up_df.columns]
            missing = [c for c in feats if c not in up_df.columns]
            if len(missing) == len(feats):
                st.error("None of the model's feature columns were found in this file.")
            else:
                if missing:
                    st.warning(f"Missing columns will be imputed: {missing}")
                frame = up_df.reindex(columns=feats)
                for c in results["info"]["numeric_cols"]:
                    frame[c] = pd.to_numeric(frame[c], errors="coerce")
                pred, proba = predict_with_proba(models[batch_model], frame)
                out = up_df.copy()
                out["Predicted_Class"] = pred
                out = pd.concat([out, proba.add_prefix("P_")], axis=1)
                st.dataframe(out.head(100))
                st.download_button("Download predictions", out.to_csv(index=False).encode("utf-8"),
                                   "predictions.csv", "text/csv")
        elif st.button("Retrain", type="primary"):
            try:
                with st.spinner("Retraining..."):
                    te.run_training(df_raw=up_df, verbose=False)
                st.cache_resource.clear()
                st.rerun()
            except Exception as err:  # show a friendly message instead of a traceback
                st.error(f"Could not train on this file: {err}")
