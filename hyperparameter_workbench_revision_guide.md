# Hyperparameter Workbench — Complete Revision Guide

A unified, one-call `GridSearchCV` tuning helper (`hyperparameter_workbench.py`) designed to eliminate boilerplate across all supervised ML notebooks while exposing **Train vs. CV overfitting diagnostics** out of the box.

---

## 1. Supported Models (`model_name`)

| `model_name` | Estimator | Default `scoring` | Scaling Behavior |
| :--- | :--- | :--- | :--- |
| `"dt_clf"` | `DecisionTreeClassifier` | `"accuracy"` | Not needed (tree-based) |
| `"dt_reg"` | `DecisionTreeRegressor` | `"r2"` | Not needed (tree-based) |
| `"logreg"` | `LogisticRegression` | `"accuracy"` | Scale `X_train` / `X_test` or use a `Pipeline` |
| `"sgd_reg"` | `SGDRegressor` | `"r2"` | Scale `X_train` / `X_test` or use a `Pipeline` |
| `"knn_clf"` | `KNeighborsClassifier` | `"accuracy"` | Scale `X_train` / `X_test` or use a `Pipeline` |
| `"knn_reg"` | `KNeighborsRegressor` | `"r2"` | Scale `X_train` / `X_test` or use a `Pipeline` |
| `"gnb"` | `GaussianNB` | `"accuracy"` | Optional |
| `"mnb"` | `MultinomialNB` | `"accuracy"` | Non-negative counts/features |
| `"svc"` | `Pipeline(StandardScaler + SVC)` | `"f1_macro"` | **Built-in `StandardScaler` inside CV folds (Zero Leakage)** |
| `"svr"` | `Pipeline(StandardScaler + SVR)` | `"r2"` | **Built-in `StandardScaler` inside CV folds (Zero Leakage)** |

---

## 2. Leaderboard Scoring Columns — Exact Meaning

When `cv=5`, `GridSearchCV` splits `X_train` into **5 folds**. In each of the 5 rounds, it trains on 4 folds and validates on 1 unseen fold:

| Column | Meaning | How to Interpret |
| :--- | :--- | :--- |
| **`mean_train_score`** | Average score across the 5 **training** splits | Shows how well the model fits/memorizes the training data. |
| **`mean_test_score` (CV Score)** | Average score across the 5 **unseen validation** splits | **Most important metric** — estimates real-world generalization on unseen data. |
| **`std_test_score`** | Standard deviation across the 5 validation scores | **Low** ($\le 0.02$) = stable across splits; **High** ($\ge 0.06$) = unstable / sensitive to split. |
| **`overfit_gap`** | `mean_train_score - mean_test_score` | Measures memorization vs. generalization (see table below). |

### Fit Diagnosis Cheat Sheet

| `mean_train_score` | `mean_test_score` | `overfit_gap` | Diagnosis | What to Do |
| :--- | :--- | :--- | :--- | :--- |
| High | High | Small ($\le 0.03$) | **Good Fit** | Best candidate to evaluate on `X_test`. |
| Very High ($\approx 1.0$) | Lower | Large ($> 0.07$) | **Overfitting** | Add regularization (lower `C`, shallower `max_depth`, larger `min_samples_leaf`). |
| Low | Low | Small | **Underfitting** | Increase model complexity (higher `C`, `rbf` kernel, deeper tree, better features). |

---

## 3. Does It Work the Same for Every Model & Category?

- **Concept is 100% the same** across every model (`DecisionTree`, `SVC`, `KNN`, `LogisticRegression`, `Naive Bayes`, `Linear/SGD Regression`).
- **Only the `scoring` metric changes by task type:**
  - **Binary Classification:** `scoring="f1"` (or `"accuracy"`, `"roc_auc"`)
  - **Multi-Class Classification:** `scoring="f1_macro"` (or `"f1_weighted"`, `"accuracy"`)
  - **Regression:** `scoring="r2"` (or `"neg_root_mean_squared_error"`)

---

## 4. Practical Usage Examples

### General Revision Template (All Parameters Explained)
```python
from hyperparameter_workbench import HyperparameterWorkbench

hp = HyperparameterWorkbench(
    # random_state=42,               # Default: 42 -> reproducible CV & model seed
    # cv=5,                          # Default: 5  -> number of cross-validation folds
)

best_params, leaderboard = hp.tune(
    model_name="svc",                # Options: "dt_clf", "dt_reg", "logreg", "sgd_reg", "knn_clf", "knn_reg", "gnb", "mnb", "svc", "svr"
    X_train=X_train,                 # Training features
    y_train=y_train,                 # Training target (1D array)
    # scoring=None,                  # Default: None -> auto ("accuracy"/"f1_macro" for clf, "r2" for reg); pass "f1" / "f1_macro" / "r2"

    # --- Decision Tree Toggles ("dt_clf", "dt_reg") ---
    # tune_depth=True,               # Default: True  -> max_depth
    # tune_samples_split=True,       # Default: True  -> min_samples_split
    # tune_samples_leaf=True,        # Default: True  -> min_samples_leaf
    # tune_ccp_alpha=False,          # Default: False -> post-pruning ccp_alpha
    # tune_criterion=False,          # Default: False -> gini/entropy or squared_error/friedman_mse

    # --- Linear / SVM Regularization ("logreg", "sgd_reg", "svc", "svr") ---
    # tune_regularization=True,      # Default: True  -> C (logreg/svc/svr) or alpha/eta0 (sgd_reg)

    # --- KNN Toggles ("knn_clf", "knn_reg") ---
    # tune_neighbors=True,           # Default: True  -> n_neighbors, weights, p

    # --- Naive Bayes Toggles ("gnb", "mnb") ---
    # tune_smoothing=True,           # Default: True  -> var_smoothing (gnb) or alpha (mnb)

    # --- SVM Toggles ("svc", "svr") ---
    # tune_kernel=True,              # Default: True  -> ["linear", "rbf", "poly"]
    # tune_gamma=True,               # Default: True  -> ["scale", "auto", 0.01, 0.1, 1]

    # --- Override & Output ---
    # custom_grid=None,              # Default: None  -> dict to override/add specific params
    # top_n=5,                       # Default: 5     -> number of top combinations in leaderboard
)

final_model = hp.best_estimator_     # Fitted best model (already a Pipeline for "svc"/"svr")
y_pred = final_model.predict(X_test)

# --- Inspect Results ---
print("Best Params:", best_params)
leaderboard                          # Last line in Jupyter renders the Top-N table cleanly
```

### Example 1: Support Vector Classifier (`svc` — Built-in `StandardScaler` Pipeline)
```python
from hyperparameter_workbench import HyperparameterWorkbench

hp = HyperparameterWorkbench(random_state=42, cv=5)

best_params, leaderboard = hp.tune(
    model_name="svc",
    X_train=X_train,           # Pass raw unscaled X_train — Pipeline scales inside each CV fold!
    y_train=y_train,           # 1D integer array (0, 1, 2...)
    scoring="f1_macro",        # Use "f1" for binary, "f1_macro" for multiclass
    tune_kernel=True,          # ["linear", "rbf", "poly"]
    tune_regularization=True,  # C: [0.1, 1, 10, 100]
    tune_gamma=True,           # ["scale", "auto", 0.01, 0.1, 1]
    top_n=5,
)

final_model = hp.best_estimator_   # Already a fitted Pipeline(StandardScaler + SVC)
y_pred = final_model.predict(X_test)

print("Best Params:", best_params)
leaderboard
```

### Example 2: Support Vector Regressor (`svr` — Built-in `StandardScaler` Pipeline)
```python
best_params, leaderboard = hp.tune(
    model_name="svr",
    X_train=X_train,           # Raw unscaled X_train — Pipeline scales inside each CV fold!
    y_train=y_train,           # Continuous target
    scoring="r2",
    tune_kernel=True,          # ["linear", "rbf", "poly"]
    tune_regularization=True,  # C: [0.1, 1, 10, 100]
    tune_gamma=True,           # ["scale", "auto", 0.01, 0.1, 1]
    top_n=5,
)

final_model = hp.best_estimator_
y_pred = final_model.predict(X_test)

print("Best Params:", best_params)
leaderboard
```

### Example 3: Decision Tree Classifier (`dt_clf`) & Regressor (`dt_reg`)
```python
# Classifier (Binary: scoring="f1", Multiclass: scoring="f1_macro")
best_params, leaderboard = hp.tune(
    model_name="dt_clf",       # Change to "dt_reg" with scoring="r2" for Regression
    X_train=X_train,           # No scaling needed for trees
    y_train=y_train,
    scoring="f1",
    tune_depth=True,
    tune_samples_split=True,
    tune_samples_leaf=True,
    tune_ccp_alpha=False,
    tune_criterion=False,
    top_n=5,
)

final_model = hp.best_estimator_
y_pred = final_model.predict(X_test)

print("Best Params:", best_params)
leaderboard
```

### Example 4: Logistic Regression (`logreg`)
```python
# Scale X_train and X_test first (fit on train only)
best_params, leaderboard = hp.tune(
    model_name="logreg",
    X_train=X_train_scaled,
    y_train=y_train,
    scoring="f1",              # Use "f1_macro" for multiclass
    tune_regularization=True,  # C: [0.01, 0.1, 1.0, 10.0, 50.0]
    top_n=5,
)

final_model = hp.best_estimator_
y_pred = final_model.predict(X_test_scaled)

print("Best Params:", best_params)
leaderboard
```

### Example 5: SGD Linear Regressor (`sgd_reg`)
```python
# Scale X_train and X_test first (fit on train only)
best_params, leaderboard = hp.tune(
    model_name="sgd_reg",
    X_train=X_train_scaled,
    y_train=y_train,
    scoring="r2",
    tune_regularization=True,  # alpha & eta0
    top_n=5,
)

final_model = hp.best_estimator_
y_pred = final_model.predict(X_test_scaled)

print("Best Params:", best_params)
leaderboard
```

### Example 6: KNN Classifier (`knn_clf`) & Regressor (`knn_reg`)
```python
# Scale X_train and X_test first (fit on train only)
best_params, leaderboard = hp.tune(
    model_name="knn_clf",      # Change to "knn_reg" with scoring="r2" for Regression
    X_train=X_train_scaled,
    y_train=y_train,
    scoring="f1_macro",        # Or "f1" for binary, "accuracy"
    tune_neighbors=True,       # n_neighbors, weights, p (Manhattan vs Euclidean)
    top_n=5,
)

final_model = hp.best_estimator_
y_pred = final_model.predict(X_test_scaled)

print("Best Params:", best_params)
leaderboard
```

### Example 7: Naive Bayes — Gaussian (`gnb`) & Multinomial (`mnb`)
```python
# GaussianNB (continuous features)
best_params, leaderboard = hp.tune(
    model_name="gnb",          # Change to "mnb" for non-negative count/TF-IDF features
    X_train=X_train,
    y_train=y_train,
    scoring="f1",              # Or "f1_macro" / "accuracy"
    tune_smoothing=True,       # var_smoothing (gnb) or alpha (mnb)
    top_n=5,
)

final_model = hp.best_estimator_
y_pred = final_model.predict(X_test)

print("Best Params:", best_params)
leaderboard
```

### Example 8: Custom Grid Override (`custom_grid`)
```python
best_params, leaderboard = hp.tune(
    model_name="svc",
    X_train=X_train,
    y_train=y_train,
    scoring="f1_macro",
    custom_grid={"svc__C": [0.5, 1, 5], "svc__kernel": ["rbf"]},
)

print("Best Params:", best_params)
leaderboard
```
