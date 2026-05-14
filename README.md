# LPE-FESS: Linguistic-Profile Enriched Feature Extraction and Selection Scheme

![Python](https://img.shields.io/badge/Python-3.8%2B-blue) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange) ![License](https://img.shields.io/badge/License-MIT-green)

## Overview

This repository contains the code for a machine learning pipeline designed to detect and classify social media bots (or a related classification task) using Twitter user data. The pipeline covers the full workflow — from raw feature extraction through feature selection to final model training and evaluation.

The code is organized into three Jupyter notebooks, each representing a distinct stage of the pipeline.

---

## Repository Structure

```
├── Feature_Extraction_LPE_FESS.ipynb   # Stage 1: Feature extraction
├── Feature_Selection_LPE_FESS.ipynb    # Stage 2: Feature selection
├── Ml_Training_LPE_FESS.ipynb          # Stage 3: ML model training & evaluation
└── README.md
```

---

## Notebooks Description

### 1. `Feature_Extraction_LPE_FESS.ipynb` — Feature Extraction

This notebook handles the extraction of features from raw Twitter data. It processes two types of input:

- **User Profile Metadata** — Extracts structured features from Twitter user profile attributes such as follower/following counts, account age, profile description, verification status, etc.
- **Textual Data (Tweets)** — Applies natural language processing (NLP) techniques to extract features from the content of user tweets, such as word frequencies, sentiment scores, linguistic patterns, or embedding-based representations.

**Output:** A feature matrix (dataset) ready for downstream selection and modeling.

---

### 2. `Feature_Selection_LPE_FESS.ipynb` — Feature Selection
 
This notebook takes the extracted feature set and applies a comprehensive multi-metric statistical analysis to identify the most informative and discriminative features for distinguishing bots from humans. Each feature is scored and ranked using seven complementary metrics:
 
| Metric | Description |
|---|---|
| **F-Score** (`f_classif`) | ANOVA F-test measuring variance between classes vs. within classes |
| **Mutual Information** | Non-linear dependency between each feature and the target label |
| **Point-Biserial Correlation** | Correlation between each continuous feature and the binary class label |
| **Fisher Discriminant Ratio (FDR)** | Ratio of between-class to within-class variance |
| **Cohen's d** | Effect size measuring the standardized mean difference between bot and human distributions |
| **Bhattacharyya Distance** | Statistical distance measuring the overlap between two class distributions |
| **Symmetric KL Divergence** | Information-theoretic divergence between class probability distributions (estimated via KDE) |
 
Each metric is normalized to a [0, 1] range and averaged into a single **Combined Score** per feature. Features are then assigned to one of three tiers:
 
| Tier | Combined Score | Action |
|---|---|---|
| 🟢 Keep | ≥ 0.5 | Highly discriminative — retain for modeling |
| 🟡 Investigate | 0.2 – 0.5 | Moderate signal — review manually |
| 🔴 Drop | < 0.2 | Low discriminative power — discard |
 
Cohen's d effect size is also labelled per feature as: **Large** (d ≥ 0.8), **Medium** (0.5 ≤ d < 0.8), **Small** (0.2 ≤ d < 0.5), or **Negligible** (d < 0.2).
 
**Output:** A ranked feature table with Combined Scores, tier labels, and effect sizes — used to select the final feature subset for model training.
 
---


### 3. `Ml_Training_LPE_FESS.ipynb` — ML Model Training & Evaluation
 
This notebook loads the feature dataset, preprocesses it, trains multiple ML classifiers, evaluates them, and generates SHAP explainability plots for the best-performing model.
 
#### Data Splitting
The dataset is split into **80% training / 20% test** using stratified sampling to preserve the class distribution across both sets.
 
#### Preprocessing Pipeline
All statistics are computed **exclusively on the training set** and then applied to the test set to prevent data leakage:
 
| Step | Operation | Details |
|---|---|---|
| **Winsorization** | Clip outliers to [1st, 99th] percentile | Applied to high-skew columns (e.g., `followers_count`, `statuses_count`) |
| **Log Transform** | `log1p` applied to skewed features | Reduces the effect of extreme values |
| **Median Imputation** | Fill missing values with train-set medians | Train medians applied to test set |
| **Zero-Variance Drop** | Remove constant features | Variance computed on train set only |
| **Standard Scaling** | Zero mean, unit variance | `StandardScaler` fit on train, transform applied to both sets |
 
#### Class Imbalance Handling
The imbalance ratio (majority / minority class) is computed from the training set and passed as `scale_pos_weight` to gradient boosting models. Other models use `class_weight="balanced"`.
 
#### Models Trained
 
| # | Model | Key Settings |
|---|---|---|
| 1 | **LightGBM** | `n_estimators=500`, `learning_rate=0.05`, `scale_pos_weight` |
| 2 | **Extra Trees** | `n_estimators=500`, `class_weight="balanced"` |
| 3 | **XGBoost** | `n_estimators=500`, `eval_metric="aucpr"`, `scale_pos_weight` |
| 4 | **AdaBoost** | `n_estimators=200`, base estimator = Decision Tree (depth=2) |
| 5 | **Decision Tree** | `max_depth=10`, `class_weight="balanced"` |
| 6 | **K-Nearest Neighbors** | `n_neighbors=7`, distance-weighted, Euclidean metric |
| 7 | **SVM (Linear)** | `LinearSVC` wrapped in `CalibratedClassifierCV` for probability output |
| 8 | **Logistic Regression** | `solver="lbfgs"`, `class_weight="balanced"` |
 
#### Evaluation Protocol
Each model is evaluated in two stages:
 
**Stage 1 — Stratified 5-Fold Cross-Validation** (on training data only):
- Metrics: PR-AUC (mean ± std) and ROC-AUC (mean ± std)
**Stage 2 — Held-Out Test Set Evaluation** (after final fit on full training data):
- Threshold tuning via the Precision-Recall curve (threshold that maximises Bot-F1)
- Metrics reported: PR-AUC, ROC-AUC, MCC, Bot-F1, Accuracy, Macro-Precision, Macro-Recall, Macro-F1
- Full confusion matrix (TN, FP, FN, TP)
#### SHAP Explainability (Best Model Only)
After identifying the best model by Test Bot-F1, four SHAP visualizations are generated:
 
| Plot | Description |
|---|---|
| `shap_bar_*.png` | Mean \|SHAP\| bar chart — global feature importance (top 20) |
| `shap_beeswarm_*.png` | Beeswarm dot plot — feature impact direction and magnitude |
| `shap_waterfall_*.png` | Waterfall plot — explanation for the most confident bot prediction |
| `shap_dependence_*.png` | Dependence plot — top feature vs. interaction with 2nd most important feature |
 
The explainer type is selected automatically based on the model family (TreeExplainer, LinearExplainer, or KernelExplainer).
 
**Output:** Per-model CV and test scores, a ranked summary table, confusion matrices, and four SHAP plots saved as PNG files.
 

---

## Requirements

Install the required Python packages using:

```bash
pip install -r requirements.txt
```

**Key dependencies:**

| Package | Purpose |
|---|---|
| `pandas` | Data manipulation |
| `numpy` | Numerical computation |
| `scikit-learn` | ML models & feature selection |
| `nltk` / `spacy` | NLP & text processing |
| `matplotlib` / `seaborn` | Visualization |
| `xgboost` | Gradient boosting models |
| `jupyter` | Running the notebooks |

> **Note:** Update the `requirements.txt` file with exact version numbers from your environment (`pip freeze > requirements.txt`).

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.


---
