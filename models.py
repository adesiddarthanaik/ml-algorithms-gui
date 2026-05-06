"""
Models and their hyperparameter widgets.

Each entry in the dictionaries below is:
    "Display name": (estimator_class, widget_function)

The widget function uses Streamlit controls and returns a kwargs dict
that gets passed to the estimator constructor.
"""

import streamlit as st

from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC
from sklearn.cluster import KMeans, DBSCAN


# ---------- Classification ----------

def _logreg_params():
    C = st.slider("C  (inverse of regularization strength)", 0.01, 10.0, 1.0)
    max_iter = st.slider("Max iterations", 100, 2000, 500, step=100)
    return {"C": C, "max_iter": max_iter}


def _knn_clf_params():
    n = st.slider("Number of neighbors (k)", 1, 30, 5)
    weights = st.selectbox("Weighting", ["uniform", "distance"])
    metric = st.selectbox("Distance metric", ["minkowski", "euclidean", "manhattan"])
    return {"n_neighbors": n, "weights": weights, "metric": metric}


def _dt_clf_params():
    md = st.slider("Max depth", 1, 30, 5)
    criterion = st.selectbox("Split criterion", ["gini", "entropy"])
    min_split = st.slider("Min samples to split", 2, 20, 2)
    return {"max_depth": md, "criterion": criterion,
            "min_samples_split": min_split, "random_state": 42}


def _rf_clf_params():
    n = st.slider("Number of trees", 10, 300, 100, step=10)
    md = st.slider("Max depth", 2, 30, 10)
    return {"n_estimators": n, "max_depth": md, "random_state": 42, "n_jobs": -1}


def _svm_params():
    C = st.slider("C", 0.01, 10.0, 1.0)
    kernel = st.selectbox("Kernel", ["rbf", "linear", "poly"])
    gamma = st.selectbox("Gamma", ["scale", "auto"])
    return {"C": C, "kernel": kernel, "gamma": gamma,
            "probability": True, "random_state": 42}


CLASSIFIERS = {
    "Logistic Regression":   (LogisticRegression,       _logreg_params),
    "K-Nearest Neighbors":   (KNeighborsClassifier,     _knn_clf_params),
    "Decision Tree":         (DecisionTreeClassifier,   _dt_clf_params),
    "Random Forest":         (RandomForestClassifier,   _rf_clf_params),
    "Support Vector Machine":(SVC,                      _svm_params),
}


# ---------- Regression ----------

def _linreg_params():
    fit_int = st.checkbox("Fit intercept", value=True)
    return {"fit_intercept": fit_int}


def _ridge_params():
    alpha = st.slider("Alpha (regularization)", 0.01, 10.0, 1.0)
    return {"alpha": alpha, "random_state": 42}


def _knn_reg_params():
    n = st.slider("Number of neighbors", 1, 30, 5)
    weights = st.selectbox("Weighting", ["uniform", "distance"])
    return {"n_neighbors": n, "weights": weights}


def _dt_reg_params():
    md = st.slider("Max depth", 1, 30, 5)
    min_split = st.slider("Min samples to split", 2, 20, 2)
    return {"max_depth": md, "min_samples_split": min_split, "random_state": 42}


def _rf_reg_params():
    n = st.slider("Number of trees", 10, 300, 100, step=10)
    md = st.slider("Max depth", 2, 30, 10)
    return {"n_estimators": n, "max_depth": md, "random_state": 42, "n_jobs": -1}


REGRESSORS = {
    "Linear Regression":   (LinearRegression,        _linreg_params),
    "Ridge Regression":    (Ridge,                   _ridge_params),
    "K-Nearest Neighbors": (KNeighborsRegressor,     _knn_reg_params),
    "Decision Tree":       (DecisionTreeRegressor,   _dt_reg_params),
    "Random Forest":       (RandomForestRegressor,   _rf_reg_params),
}


# ---------- Clustering ----------

def _kmeans_params():
    k = st.slider("Number of clusters (k)", 2, 10, 3)
    init = st.selectbox("Init method", ["k-means++", "random"])
    return {"n_clusters": k, "init": init, "n_init": 10, "random_state": 42}


def _dbscan_params():
    eps = st.slider("eps  (neighbourhood radius)", 0.05, 5.0, 0.5)
    min_samples = st.slider("Min samples", 2, 20, 5)
    return {"eps": eps, "min_samples": min_samples}


CLUSTERERS = {
    "K-Means": (KMeans,  _kmeans_params),
    "DBSCAN":  (DBSCAN,  _dbscan_params),
}
