# Generalized Data Preprocessing Workbench — Complete Revision Guide

A modular, reusable 3-stage preprocessing architecture built for Kaggle `.csv` datasets and in-memory `pandas.DataFrame` objects in JupyterLab or Python scripts. It converts any raw dataset into a 100% numeric, standardized `data.csv` file (plus `dataset_metadata.json`) ready for supervised ML algorithms (`LinearRegression`, `LogisticRegression`, `SVC`, `GaussianNB`, `KNeighborsClassifier`, etc.).

---

## 1. Workbench Folder Structure

Keep all 4 `.py` scripts in the same directory as your Jupyter notebooks:

```text
Data_preprocessing_unit/
├── data_intention.py           # Scenario 1: Intention, Audit & Real-World Pruning
├── data_cleaner.py             # Scenario 2: Missing Values, Deduplication & Memory Optimization
├── data_featurizer_scaler.py   # Scenario 3: Feature Engineering, Encoding & Scaling
├── auto_workbench.py           # Master Orchestrator (Runs Scenario 1 -> 2 -> 3 in 1 line)
└── workbench.ipynb             # Your execution notebook
```

---

## 2. Architecture & Flow Overview

```text
[Raw Kaggle CSV / In-Memory DataFrame]
       │
       ▼
┌─────────────────────────────────────────────────────────────┐
│ SCENARIO 1: data_intention.py (DataIntentionWorkbench)      │
│ • Structural audit & semantic role classification           │
│ • Auto-detects target & flags IDs / constant noise columns  │
│ • Drops missing target rows & biased/irrelevant columns     │
└─────────────────────────────────────────────────────────────┘
       │  (df_stage1)
       ▼
┌─────────────────────────────────────────────────────────────┐
│ SCENARIO 2: data_cleaner.py (DataCleanerWorkbench)          │
│ • Drops exact duplicates & rows/cols >50% missing           │
│ • Imputes nulls: Median (skewed), Mean (normal), Mode (cat) │
│ • Minimizes numeric memory (float64 -> float32/int)         │
│ • Orders cols: [Numeric] -> [Categorical] -> [Target]       │
│ • Exports: clean_{filename}.csv                             │
└─────────────────────────────────────────────────────────────┘
       │  (clean_{filename}.csv)
       ▼
┌─────────────────────────────────────────────────────────────┐
│ SCENARIO 3: data_featurizer_scaler.py                       │
│ • Domain interaction features + log1p on heavy skew         │
│ • Target label encoding (0, 1, ...)                         │
│ • Binary (0/1) & One-Hot Encoding (drop_first=True)         │
│ • Optional Scaling (Standard / MinMax / Robust)             │
│ • Exports: ready_{filename}.csv, data.csv & metadata.json   │
└─────────────────────────────────────────────────────────────┘
       │  (data.csv with target='target' + dataset_metadata.json)
       ▼
[Model Notebooks: SVM | KNN | Naive Bayes | Logistic | Linear]
```

---

## 3. Detailed Breakdown of Each Scenario

### Scenario 1: Intention, Data & Manipulation (`data_intention.py`)
* **Purpose:** Apply domain judgment and target clarity *before* any mathematical imputation.
* **Key Methods:**
  * `evaluate_and_describe()`: Profiles dtypes, missingness %, unique counts, semantic roles, and suggests likely target columns.
  * `judge_real_world_impact(target_col, positive_label)`: Ranks numeric features by absolute correlation $|r|$ with the target.
  * `auto_prune(extra_cols_to_drop, extra_reason)`: Drops rows where the target is `NaN`, deletes auto-flagged ID/constant columns, and removes domain-excluded features (e.g., `Gender` for fairness).
  * `real_world_sense_summary()`: Prints the audit trail of removed columns and returns `df_stage1`.

---

### Scenario 2: Data Cleaning & Standardization (`data_cleaner.py`)
* **Purpose:** Maintain strict cleaning order so statistical metrics (`Mean`/`Median`) are never distorted by duplicates or empty rows.
* **Key Methods (Executed in Sequence):**
  1. `drop_heavy_missing_and_duplicates(col_missing_thresh=0.50, row_missing_thresh=0.50)`: Removes duplicate rows first, then drops columns or datapoints missing >50% of values.
  2. `fit_and_fill_nulls(custom_strategies, skew_threshold=1.0)`:
     * **Median** when $|\text{skew}| > 1.0$ (protects against outliers).
     * **Mean** when $|\text{skew}| \le 1.0$.
     * **Mode** for categorical or discrete columns (`unique <= 10`).
  3. `minimize_numeric_values(decimal_places=4, clip_outliers=False)`: Converts whole-number floats (e.g., `51.0`) into compact integers (`int16`/`int32`) and downcasts `float64` $\rightarrow$ `float32` to cut memory footprint.
  4. `resize_and_maintain_order(save_csv=True)`: Resets index `0..N-1`, orders columns (`Numeric` $\rightarrow$ `Categorical` $\rightarrow$ `Target`), and saves `clean_{filename}.csv`.

---

### Scenario 3: Feature Engineering, Encoding & Scaling (`data_featurizer_scaler.py`)
* **Purpose:** Convert `clean_{filename}.csv` into a 100% numeric matrix with zero strings and zero nulls.
* **Key Methods:**
  1. `engineer_features(custom_features, auto_log_skewed=True)`: Adds domain formulas and applies $\log(1 + x)$ (`np.log1p`) to heavily skewed non-negative continuous columns (`skew > 1.5`).
  2. `encode_target(positive_label)`: Maps text targets (e.g., `'No'` $\rightarrow$ `0`, `'Yes'` $\rightarrow$ `1`) cleanly before feature encoding.
  3. `encode_categorical_features(drop_first=True)`:
     * **2 unique values** $\rightarrow$ Binary `0 / 1`.
     * **3 to 15 unique values** $\rightarrow$ One-Hot Encoding (`pd.get_dummies`).
     * **>15 unique values** $\rightarrow$ Frequency Encoding.
  4. `scale_features(method="standard", scale_binary=False)`: Scales continuous columns using `StandardScaler`, `MinMaxScaler`, or `RobustScaler` while keeping binary `0/1` flags intact.

---

## 4. Scaling Guide: When to Scale in Scenario 3 vs. Model Notebooks?

| Workflow Choice | How to Configure `preprocess_dataset(...)` | Best Used When |
| :--- | :--- | :--- |
| **Option A: Scale inside Model Notebooks (Recommended)** | `scale_features=False` *(Default)* | You use `train_test_split` followed by `StandardScaler()` inside `model_knn.ipynb` and `model_logistic_regression.ipynb`, while keeping unscaled features for `GaussianNB` / `LinearRegression`. Prevents any train/test leakage. |
| **Option B: Scale inside Scenario 3** | `scale_features=True, scaler_method="standard"` | You want `data.csv` pre-scaled immediately and will **not** call `StandardScaler()` again in your model notebooks. |

### Which Scaler to Choose (`scaler_method`)?
* **`"standard"` (`StandardScaler`):** Centers data to mean $\mu = 0$ and std $\sigma = 1$. Best for **Logistic Regression, Linear Regression, SVM**.
* **`"minmax"` (`MinMaxScaler`):** Compresses values into $[0, 1]$. Best for **KNN** and bounded distance calculations.
* **`"robust"` (`RobustScaler`):** Uses median and IQR. Best when datasets have **heavy outliers**.

---

## 5. Practical Examples in JupyterLab

### Example 1: One-Line Automatic Mode (Any New Kaggle CSV)
```python
%load_ext autoreload
%autoreload 2

from auto_workbench import preprocess_dataset

# Automatically detects target, drops ID/noise, cleans, encodes, and exports 'data.csv'
df_ready = preprocess_dataset("employee_turnover (1).csv")
```

### Example 2: Custom Domain Control (`loan_approval_data.csv`)
```python
from auto_workbench import preprocess_dataset

loan_features = {
    "Total_Income": lambda df: df["Applicant_Income"] + df["Coapplicant_Income"],
    "Loan_to_Income": lambda df: df["Loan_Amount"] / (df["Applicant_Income"] + df["Coapplicant_Income"] + 1.0),
    "Collateral_Coverage": lambda df: df["Collateral_Value"] / (df["Loan_Amount"] + 1.0)
}

df_ready = preprocess_dataset(
    data_source="loan_approval_data.csv",  # Or pass an in-memory pd.DataFrame + dataset_name="..."
    target_col="Loan_Approved",
    positive_label="Yes",
    extra_drop_cols=["Gender"],
    custom_features=loan_features,
    scale_features=False  # Model notebooks handle StandardScaler after train_test_split
)
```

### Example 3: Step-by-Step Manual Inspection Mode (Generalized Revision Template)
```python
from data_intention import DataIntentionWorkbench
from data_cleaner import DataCleanerWorkbench
from data_featurizer_scaler import DataFeaturizerScalerWorkbench

# Intention, Audit & Real-World Pruning
wb1 = DataIntentionWorkbench(
    data_source="your_dataset.csv",  # CSV path OR in-memory pd.DataFrame (e.g., sns.load_dataset("iris"))
    # dataset_name="dataset.csv",      # Default: "dataset.csv" (used when data_source is a DataFrame)
)
# (Optional): prints full profile table before selecting target
# wb1.evaluate_and_describe()

wb1.judge_real_world_impact(
    # target_col=None,               # Default: None -> auto-picks top suggested/last column (or pass "target_col_name")
    # positive_label=None,           # Default: None -> for binary text target, set e.g. "Yes" to map it to 1
)
wb1.auto_prune(
    # extra_cols_to_drop=None,       # Default: None -> pass list e.g. ["col1", "col2"] for domain/fairness exclusion
    # extra_reason="Domain exclusion", # Default: "Domain exclusion" -> reason logged in audit trail
)
df_stage1 = wb1.real_world_sense_summary()

# Cleaning, Imputation & Numeric Minimization
wb2 = DataCleanerWorkbench(
    df=df_stage1,                    # Cleaned Stage-1 DataFrame
    target_col=wb1.target,           # Default: None -> pass detected target name from Stage 1
    source_filepath=wb1.filepath,    # Default: "dataset.csv" -> used to name clean_{filename}.csv
)
wb2.drop_heavy_missing_and_duplicates(
    # col_missing_thresh=0.50,       # Default: 0.50 -> drops feature columns with >50% missing values
    # row_missing_thresh=0.50,       # Default: 0.50 -> drops rows with >50% missing feature values
)
wb2.fit_and_fill_nulls(
    # custom_strategies=None,        # Default: None -> override per col e.g. {"col_a": "median", "col_b": "mode"}
    # skew_threshold=1.0,            # Default: 1.0  -> |skew| > 1.0 uses Median, <= 1.0 uses Mean (Mode for cat/<=10 unique)
)
wb2.minimize_numeric_values(
    # decimal_places=4,              # Default: 4     -> rounds floats before float32 downcast
    # clip_outliers=False,           # Default: False -> True clips 1st–99th percentile on continuous cols (>10 unique)
)
df_stage2 = wb2.resize_and_maintain_order(
    # save_csv=True,                 # Default: True -> exports clean_{filename}.csv
    # output_dir=".",                # Default: "."  -> folder to save clean CSV
)

# Feature Engineering, Encoding & Scaling
wb3 = DataFeaturizerScalerWorkbench(
    filepath=wb2.clean_filepath,     # Path to clean_{filename}.csv from Stage 2
    target_col=wb1.target,           # Target column name
)
wb3.engineer_features(
    # custom_features=None,          # Default: None -> dict of {"new_col": lambda df: ...}
    # auto_log_skewed=True,          # Default: True -> applies np.log1p to non-negative cols (>15 unique) with skew > skew_thresh
    # skew_thresh=1.5,               # Default: 1.5  -> skewness cutoff for auto log1p
)
wb3.encode_target(
    # positive_label=None,           # Default: None -> alphabetical 0,1,2... (or set binary positive class e.g. "Yes" -> 1)
)
wb3.encode_categorical_features(
    # drop_first=True,               # Default: True -> drops first dummy col in One-Hot Encoding (avoids multicollinearity)
    # max_ohe_cardinality=15,        # Default: 15   -> 2=Binary, 3..15=OHE, >15=Frequency Encoding
)

# Scaling (Keep commented out if scaling inside model Pipeline after train_test_split — recommended for SVM/KNN!)

# wb3.scale_features(
#     method="standard",             # Default: "standard" -> options: "standard", "minmax", "robust"
#     scale_binary=False,            # Default: False      -> True scales 0/1 binary cols too
# )

df_ready = wb3.export_ready_dataset(
    # save_csv=True,                 # Default: True -> exports ready_{filename}.csv
    # output_dir=".",                # Default: "."  -> folder to save ready CSV
)
```

---

## 6. Universal Loader for All Model Notebooks

Because `auto_workbench.py` always saves `data.csv` with the target column renamed to `"target"` (and `dataset_metadata.json` with `class_names`, `task_type`, and `recommended_scoring`), use this **leakage-free pattern** across `svc_model.ipynb`, `model_knn.ipynb`, `model_navies_bays.ipynb`, `model_logistic_regression.ipynb`, and `model_linear_regression.ipynb`:

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# 1. Universal Load
train_df = pd.read_csv("data.csv")
X = train_df.drop(columns=["target"])
y = train_df["target"]

# 2. Split (use stratify=y for classification)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Leakage-free Pipeline (scales inside CV folds & on train only)
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", SVC(random_state=42)),  # Skip StandardScaler for GaussianNB / Trees
])
```