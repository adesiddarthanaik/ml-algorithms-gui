"""
ML Algorithms GUI - main app.

Run with:
    streamlit run app.py
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report,
    mean_squared_error, mean_absolute_error, r2_score,
    silhouette_score, adjusted_rand_score,
)

import helpers
import models


st.set_page_config(page_title="ML Algorithms GUI", layout="wide")

st.title("Machine Learning Algorithms — GUI")
st.write(
    "A small interface to try out classification, regression and clustering models. "
    "Pick a task on the sidebar, choose a dataset and an algorithm, set the parameters, "
    "and hit **Run**."
)

# -------- Sidebar: pick task and dataset --------

st.sidebar.header("1. Task")
task = st.sidebar.selectbox("What do you want to do?",
                            ["Classification", "Regression", "Clustering"])

st.sidebar.header("2. Dataset")
source = st.sidebar.radio("Source", ["Built-in", "Upload CSV"], horizontal=True)

X, y, target_names = None, None, None

if source == "Built-in":
    if task == "Classification":
        ds = st.sidebar.selectbox("Dataset", ["Iris", "Wine", "Breast Cancer"])
        X, y, target_names = helpers.load_classification_dataset(ds)
    elif task == "Regression":
        ds = st.sidebar.selectbox("Dataset", ["California Housing", "Diabetes"])
        X, y = helpers.load_regression_dataset(ds)
    else:
        ds = st.sidebar.selectbox("Dataset",
                                  ["Blobs (synthetic)", "Iris (no labels)"])
        X, y = helpers.load_clustering_dataset(ds)
else:
    up = st.sidebar.file_uploader("CSV file", type=["csv"])
    if up is not None:
        df = pd.read_csv(up)
        if task != "Clustering":
            target_col = st.sidebar.selectbox("Target column", df.columns)
            X = df.drop(columns=[target_col]).select_dtypes(include=np.number)
            y = df[target_col]
            if X.shape[1] == 0:
                st.sidebar.error("No numeric feature columns found.")
                X = None
        else:
            X = df.select_dtypes(include=np.number)
            if X.shape[1] == 0:
                st.sidebar.error("No numeric columns to cluster on.")
                X = None

if X is None:
    st.info("Pick a dataset to get started.")
    st.stop()

# Drop any rows with NaN to keep things simple
if X.isna().any().any() or (y is not None and pd.Series(y).isna().any()):
    mask = X.notna().all(axis=1)
    if y is not None:
        mask = mask & pd.Series(y).notna().values
    X = X[mask].reset_index(drop=True)
    if y is not None:
        y = pd.Series(y)[mask].reset_index(drop=True).values
    st.warning("Some rows had missing values and were dropped.")


# -------- Data preview --------

st.subheader("Dataset")
c1, c2 = st.columns([1, 3])
with c1:
    st.write(f"**Rows:** {X.shape[0]}")
    st.write(f"**Features:** {X.shape[1]}")
    if task == "Classification":
        st.write(f"**Classes:** {len(set(y))}")
with c2:
    st.dataframe(X.head(), height=180)


# -------- Sidebar: model + options --------

st.sidebar.header("3. Model")
if task == "Classification":
    model_dict = models.CLASSIFIERS
elif task == "Regression":
    model_dict = models.REGRESSORS
else:
    model_dict = models.CLUSTERERS

model_name = st.sidebar.selectbox("Algorithm", list(model_dict.keys()))
ModelCls, param_fn = model_dict[model_name]

st.sidebar.markdown("**Hyperparameters**")
params = param_fn()

st.sidebar.header("4. Options")
scale = st.sidebar.checkbox("Scale features (StandardScaler)", value=False)

if task != "Clustering":
    test_size = st.sidebar.slider("Test set size", 0.1, 0.5, 0.2, step=0.05)
    cv_folds = st.sidebar.slider("CV folds", 2, 10, 5)
    seed = int(st.sidebar.number_input("Random seed", value=42, step=1))

run_btn = st.sidebar.button("Run", type="primary", use_container_width=True)


# -------- Run --------

if run_btn:
    # Apply scaling if asked
    if scale:
        scaler = StandardScaler()
        X_use = pd.DataFrame(scaler.fit_transform(X),
                             columns=X.columns, index=X.index)
    else:
        X_use = X.copy()

    # ---- Classification ----
    if task == "Classification":
        X_train, X_test, y_train, y_test = train_test_split(
            X_use, y, test_size=test_size, random_state=seed, stratify=y
        )
        model = ModelCls(**params)

        with st.spinner("Training..."):
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            cv = cross_val_score(model, X_use, y, cv=cv_folds, n_jobs=-1)

        st.subheader("Results")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy",  f"{accuracy_score(y_test, y_pred):.3f}")
        m2.metric("Precision", f"{precision_score(y_test, y_pred, average='weighted', zero_division=0):.3f}")
        m3.metric("Recall",    f"{recall_score(y_test, y_pred, average='weighted', zero_division=0):.3f}")
        m4.metric("F1 score",  f"{f1_score(y_test, y_pred, average='weighted', zero_division=0):.3f}")

        st.write(f"**{cv_folds}-fold CV accuracy:**  "
                 f"{cv.mean():.3f}  ±  {cv.std():.3f}")

        col1, col2 = st.columns(2)
        with col1:
            st.pyplot(helpers.plot_confusion_matrix(y_test, y_pred, target_names))
        with col2:
            roc = helpers.plot_roc(model, X_test, y_test)
            if roc is not None:
                st.pyplot(roc)
            else:
                st.caption("ROC curve is shown only for binary classification.")

        fi = helpers.plot_feature_importance(model, X.columns)
        if fi is not None:
            st.pyplot(fi)

        with st.expander("Full classification report"):
            st.text(classification_report(y_test, y_pred, zero_division=0))

    # ---- Regression ----
    elif task == "Regression":
        X_train, X_test, y_train, y_test = train_test_split(
            X_use, y, test_size=test_size, random_state=seed
        )
        model = ModelCls(**params)

        with st.spinner("Training..."):
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            cv = cross_val_score(model, X_use, y, cv=cv_folds,
                                 scoring="r2", n_jobs=-1)

        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

        st.subheader("Results")
        m1, m2, m3 = st.columns(3)
        m1.metric("R²",   f"{r2_score(y_test, y_pred):.3f}")
        m2.metric("RMSE", f"{rmse:.3f}")
        m3.metric("MAE",  f"{mean_absolute_error(y_test, y_pred):.3f}")

        st.write(f"**{cv_folds}-fold CV R²:**  "
                 f"{cv.mean():.3f}  ±  {cv.std():.3f}")

        col1, col2 = st.columns(2)
        with col1:
            st.pyplot(helpers.plot_pred_vs_actual(np.asarray(y_test), y_pred))
        with col2:
            st.pyplot(helpers.plot_residuals(np.asarray(y_test), y_pred))

        fi = helpers.plot_feature_importance(model, X.columns)
        if fi is not None:
            st.pyplot(fi)

    # ---- Clustering ----
    else:
        model = ModelCls(**params)
        with st.spinner("Clustering..."):
            labels = model.fit_predict(X_use)

        n_noise = int(np.sum(labels == -1))
        n_clusters = len(set(labels)) - (1 if n_noise > 0 else 0)

        st.subheader("Results")
        m1, m2, m3 = st.columns(3)
        m1.metric("Clusters found", n_clusters)
        m2.metric("Noise points", n_noise)
        if n_clusters > 1:
            mask = labels != -1
            try:
                sil = silhouette_score(np.asarray(X_use)[mask], labels[mask])
                m3.metric("Silhouette", f"{sil:.3f}")
            except Exception:
                pass

        if y is not None:
            st.write(f"**Adjusted Rand Index** (vs ground-truth labels): "
                     f"{adjusted_rand_score(y, labels):.3f}")

        col1, col2 = st.columns(2)
        with col1:
            st.pyplot(helpers.plot_clusters(X_use, labels))
        with col2:
            if model_name == "K-Means" and len(X_use) >= 10:
                st.pyplot(helpers.plot_elbow(X_use))


# -------- About --------

with st.expander("About this app"):
    st.markdown(
        """
A small lab project demonstrating a GUI for machine learning algorithms.

**What's included**
- *Classification:* Logistic Regression, K-NN, Decision Tree, Random Forest, SVM
- *Regression:* Linear, Ridge, K-NN, Decision Tree, Random Forest
- *Clustering:* K-Means, DBSCAN

**Performance options**
- Optional feature scaling (StandardScaler)
- Adjustable train/test split
- k-fold cross-validation (mean ± std reported)
- Random seed for reproducibility

See `README.md` for setup notes and a longer write-up.
        """
    )
