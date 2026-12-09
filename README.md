# ⚡ Modular ML Preprocessing Workbench

A reusable, 3-stage Python preprocessing engine that turns raw CSVs or Pandas DataFrames into clean, leakage-free numeric matrices in one line of code—complete with automatic ML task detection and model routing.

## Why This Exists
Writing `fillna()`, `get_dummies()`, and `StandardScaler()` from scratch in every notebook wastes time and risks silent data leakage. This workbench separates **domain pruning**, **statistical cleaning**, and **feature encoding** into modular stages while keeping scaling leakage-free for downstream `train_test_split` pipelines.

## Architecture
```text
Raw CSV / DataFrame
       │
       ▼
[1. DataIntentionWorkbench]        ──► Auto-detects target, prunes IDs, constants & missing targets
       │
       ▼
[2. DataCleanerWorkbench]          ──► Drops >50% nulls, imputes via Median/Mean/Mode, optimizes memory
       │
       ▼
[3. DataFeaturizerScalerWorkbench] ──► Log1p skew transforms, target/categorical encoding, optional scaling
       │
       ▼
Standardized `data.csv` + Task & Model Routing (Binary / Multiclass / Regression)
```

---

## Project Structure

```text
ml-preprocessing-workbench/
├── workbench/
│   ├── __init__.py
│   ├── data_intention.py           # Stage 1: Audit, target detection & domain pruning
│   ├── data_cleaner.py             # Stage 2: Dedup, skew-aware imputation & memory optimization
│   ├── data_featurizer_scaler.py   # Stage 3: Feature engineering, encoding & optional scaling
│   └── auto_workbench.py           # 1-line Master Orchestrator + Task Router
├── examples/
│   └── quickstart_iris.py          # Zero-setup runnable demo using Seaborn's iris dataset
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation

```bash
git clone https://github.com/parthongit89/ml-preprocessing-workbench.git
cd ml-preprocessing-workbench
pip install -r requirements.txt
```

---

## Quickstart

### 1. Run the Zero-Setup Iris Demo
```bash
python examples/quickstart_iris.py
```

### 2. One-Line Orchestrator (`auto_workbench.py`)
```python
from workbench import preprocess_dataset

# From any CSV file (or pass an in-memory pd.DataFrame + dataset_name="...")
df_ready = preprocess_dataset(
    data_source="your_dataset.csv",
    target_col=None,        # Auto-detects target if omitted
    scale_features=False,   # Recommended: scale inside sklearn Pipeline after train_test_split
)
```

### 3. Manual 3-Stage Mode (Step-by-Step Control)
```python
from workbench import (
    DataIntentionWorkbench,
    DataCleanerWorkbench,
    DataFeaturizerScalerWorkbench,
)

# Stage 1: Intention, Audit & Pruning
wb1 = DataIntentionWorkbench("your_dataset.csv")
wb1.judge_real_world_impact(target_col=None, positive_label=None)
wb1.auto_prune(extra_cols_to_drop=None)
df_stage1 = wb1.real_world_sense_summary()

# Stage 2: Cleaning, Imputation & Numeric Minimization
wb2 = DataCleanerWorkbench(df_stage1, target_col=wb1.target, source_filepath=wb1.filepath)
wb2.drop_heavy_missing_and_duplicates()
wb2.fit_and_fill_nulls()
wb2.minimize_numeric_values()
df_stage2 = wb2.resize_and_maintain_order(save_csv=True)

# Stage 3: Feature Engineering & Encoding
wb3 = DataFeaturizerScalerWorkbench(wb2.clean_filepath, target_col=wb1.target)
wb3.engineer_features(auto_log_skewed=True)
wb3.encode_target(positive_label=None)
wb3.encode_categorical_features(drop_first=True)
df_ready = wb3.export_ready_dataset(save_csv=True)
```

---

## Zero-Leakage Downstream Modeling

Because `scale_features=False` by default, `data.csv` stays unscaled so you can fit `StandardScaler()` strictly on `X_train` inside a Scikit-Learn `Pipeline`:

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

df = pd.read_csv("data.csv")
X = df.drop(columns=["target"])
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("svc", SVC(random_state=42)),
])
pipe.fit(X_train, y_train)
```
