"""
Helper functions for loading datasets and making plots.
Kept separate from app.py just to keep things readable.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import (
    load_iris, load_wine, load_breast_cancer,
    fetch_california_housing, load_diabetes,
    make_blobs,
)
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans


# ----- Dataset loaders -----

def load_classification_dataset(name):
    if name == "Iris":
        d = load_iris(as_frame=True)
    elif name == "Wine":
        d = load_wine(as_frame=True)
    elif name == "Breast Cancer":
        d = load_breast_cancer(as_frame=True)
    else:
        raise ValueError(name)
    return d.data, d.target, list(d.target_names)


def load_regression_dataset(name):
    if name == "California Housing":
        d = fetch_california_housing(as_frame=True)
    elif name == "Diabetes":
        d = load_diabetes(as_frame=True)
    else:
        raise ValueError(name)
    return d.data, d.target


def load_clustering_dataset(name):
    if name == "Blobs (synthetic)":
        X, y = make_blobs(n_samples=300, centers=4, cluster_std=1.0, random_state=42)
        return pd.DataFrame(X, columns=["x1", "x2"]), y
    elif name == "Iris (no labels)":
        d = load_iris(as_frame=True)
        return d.data, d.target  # y returned only for evaluation, not used by the model
    else:
        raise ValueError(name)


# ----- Plot helpers -----

def plot_confusion_matrix(y_true, y_pred, labels=None):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax, cbar=False)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    return fig


def plot_roc(model, X_test, y_test):
    """Returns a ROC curve figure for binary classifiers, or None otherwise."""
    if not hasattr(model, "predict_proba"):
        return None
    proba = model.predict_proba(X_test)
    if proba.shape[1] != 2:
        return None
    fpr, tpr, _ = roc_curve(y_test, proba[:, 1])
    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    ax.plot(fpr, tpr, label=f"AUC = {auc(fpr, tpr):.3f}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_feature_importance(model, feature_names):
    """Only works for tree-based models with feature_importances_."""
    if not hasattr(model, "feature_importances_"):
        return None
    imp = pd.Series(model.feature_importances_, index=feature_names).sort_values()
    fig, ax = plt.subplots(figsize=(6, max(3, 0.3 * len(feature_names))))
    imp.plot(kind="barh", ax=ax, color="steelblue")
    ax.set_title("Feature Importance")
    fig.tight_layout()
    return fig


def plot_pred_vs_actual(y_true, y_pred):
    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    ax.scatter(y_true, y_pred, alpha=0.5, edgecolor="none")
    lo = min(np.min(y_true), np.min(y_pred))
    hi = max(np.max(y_true), np.max(y_pred))
    ax.plot([lo, hi], [lo, hi], "r--", alpha=0.7)
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title("Predicted vs Actual")
    fig.tight_layout()
    return fig


def plot_residuals(y_true, y_pred):
    res = np.array(y_true) - np.array(y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    ax.scatter(y_pred, res, alpha=0.5, edgecolor="none")
    ax.axhline(0, color="red", linestyle="--", alpha=0.7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Residual")
    ax.set_title("Residual Plot")
    fig.tight_layout()
    return fig


def plot_clusters(X, labels):
    """Scatter of clusters. Uses PCA if more than 2 features."""
    X_arr = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)
    if X_arr.shape[1] > 2:
        X_2d = PCA(n_components=2).fit_transform(X_arr)
        xlab, ylab = "PC1", "PC2"
    else:
        X_2d = X_arr
        xlab, ylab = "x1", "x2"

    fig, ax = plt.subplots(figsize=(5, 4))
    sc = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=labels, cmap="viridis",
                    alpha=0.75, edgecolor="none", s=25)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.set_title("Clusters")
    plt.colorbar(sc, ax=ax, label="Cluster")
    fig.tight_layout()
    return fig


def plot_elbow(X, k_min=2, k_max=10):
    inertias = []
    ks = list(range(k_min, k_max + 1))
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        km.fit(X)
        inertias.append(km.inertia_)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(ks, inertias, marker="o")
    ax.set_xlabel("k")
    ax.set_ylabel("Inertia (within-cluster SSE)")
    ax.set_title("Elbow Method")
    fig.tight_layout()
    return fig
