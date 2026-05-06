# Machine Learning Algorithms — GUI

A small Streamlit app to try out classification, regression and clustering algorithms on a few standard datasets (or your own CSV). Built as a lab project.

## What it does

You pick a task, a dataset, and an algorithm from the sidebar, adjust the hyperparameters, and run it. The app shows the metrics and the relevant plots.

## Algorithms

**Classification**
- Logistic Regression
- K-Nearest Neighbors
- Decision Tree
- Random Forest
- Support Vector Machine

**Regression**
- Linear Regression
- Ridge Regression
- K-Nearest Neighbors
- Decision Tree
- Random Forest

**Clustering**
- K-Means
- DBSCAN

## Datasets

- Built-in (from scikit-learn): Iris, Wine, Breast Cancer, California Housing, Diabetes, Blobs (synthetic).
- You can also upload a CSV. For supervised tasks you select the target column from the sidebar; non-numeric feature columns are dropped to keep things simple.

## Plots

- *Classification:* confusion matrix, ROC curve (binary only), feature importance (tree models).
- *Regression:* predicted-vs-actual, residual plot, feature importance (tree models).
- *Clustering:* 2D scatter (PCA-projected if more than two features), elbow curve for K-Means.

## Performance options

These are the four extras exposed in the sidebar:
1. **Feature scaling** — toggles a `StandardScaler` over the features. Matters for distance-based methods (K-NN, SVM, K-Means) and for regularised linear models.
2. **Train/test split** — adjustable test fraction.
3. **k-fold cross-validation** — runs alongside the held-out evaluation; the app reports mean ± std so you get a sense of variance.
4. **Random seed** — fixed seed everywhere so results are reproducible.

## How to run

```
pip install -r requirements.txt
streamlit run app.py
```

Then open the URL it prints (usually http://localhost:8501).

## Files

```
ml_lab/
├── app.py            # main Streamlit app
├── models.py         # algorithm registry + parameter widgets
├── helpers.py        # dataset loaders + plot functions
├── requirements.txt
└── README.md
```

## Notes

- ROC and feature-importance plots only show up where they actually make sense (binary targets, tree-based models). The app falls back to a small caption when they don't.
- For DBSCAN, `eps` is sensitive to the scale of features — turning on the scaling option usually helps.
- The CV score gives a more honest read on generalisation than a single test split, especially on small datasets like Iris.
- Cross-validation is run on the whole dataset (not just the train split) since CV does its own internal splitting.

## Mapping to the evaluation criteria

| Criterion | Where to look |
|---|---|
| Quality and usability of GUI | `app.py` — sidebar-driven workflow, sectioned layout, sensible defaults |
| Number and relevance of parameters | `models.py` — each algorithm exposes 2–4 of its most-used hyperparameters |
| Effective graphical representation | `helpers.py` — confusion matrix, ROC, feature importance, predicted-vs-actual, residuals, cluster scatter, elbow |
| Performance enhancements | scaling, CV, train/test control, seed (sidebar "Options" section) |
| Documentation | this README + the in-app *About* expander |
