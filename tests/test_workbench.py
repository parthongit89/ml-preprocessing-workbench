import json
import os
import sys

import numpy as np
import pandas as pd
import pytest
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Ensure repo root is importable when running `pytest`
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from workbench import (
    DataCleanerWorkbench,
    DataFeaturizerScalerWorkbench,
    DataIntentionWorkbench,
    HyperparameterWorkbench,
    detect_ml_task_and_models,
    preprocess_dataset,
)


def _sample_dirty_df() -> pd.DataFrame:
    """Create a small synthetic mixed-type DataFrame with IDs, constants, nulls, and duplicates."""
    df = pd.DataFrame(
        {
            "customer_id": [101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 110],
            "constant_col": ["x"] * 11,
            "age": [22, 25, np.nan, 30, 35, 28, 40, 29, 31, 33, 33],
            "income": [1000, 1200, 1500, 2000, 50000, np.nan, 1800, 1900, 2100, 2200, 2200],
            "city": ["A", "B", "A", "C", "B", "A", np.nan, "C", "B", "A", "A"],
            "purchased": ["No", "Yes", "No", "Yes", "Yes", "No", "Yes", "No", "Yes", "No", "No"],
        }
    )
    return df


def test_stage1_intention_prunes_ids_constants_and_missing_targets():
    df = _sample_dirty_df()
    df.loc[0, "purchased"] = np.nan

    wb1 = DataIntentionWorkbench(df, dataset_name="sample.csv")
    wb1.judge_real_world_impact(target_col="purchased", positive_label="Yes")
    wb1.auto_prune()
    df_stage1 = wb1.real_world_sense_summary()

    assert "customer_id" not in df_stage1.columns
    assert "constant_col" not in df_stage1.columns
    assert df_stage1["purchased"].isna().sum() == 0
    assert len(df_stage1) == 10


def test_stage2_cleaner_deduplicates_imputes_and_orders(tmp_path):
    df = _sample_dirty_df()
    wb1 = DataIntentionWorkbench(df, dataset_name="sample.csv")
    wb1.judge_real_world_impact(target_col="purchased", positive_label="Yes")
    wb1.auto_prune()
    df_stage1 = wb1.real_world_sense_summary()

    wb2 = DataCleanerWorkbench(df_stage1, target_col=wb1.target, source_filepath=wb1.filepath)
    wb2.drop_heavy_missing_and_duplicates()
    wb2.fit_and_fill_nulls()
    wb2.minimize_numeric_values(decimal_places=4, clip_outliers=False)
    df_stage2 = wb2.resize_and_maintain_order(save_csv=True, output_dir=str(tmp_path))

    assert len(df_stage2) == 10  # 1 duplicate row removed
    assert df_stage2.isna().sum().sum() == 0
    assert df_stage2.columns[-1] == "purchased"
    assert os.path.exists(wb2.clean_filepath)


def test_stage3_featurizer_outputs_numeric_matrix(tmp_path):
    df = _sample_dirty_df()
    df_ready = preprocess_dataset(
        data_source=df,
        target_col="purchased",
        positive_label="Yes",
        scale_features=False,
        export_as_data_csv=True,
        output_dir=str(tmp_path),
        dataset_name="sample",
    )

    assert "target" in df_ready.columns
    assert df_ready.columns[-1] == "target"
    assert df_ready.isna().sum().sum() == 0
    assert all(pd.api.types.is_numeric_dtype(df_ready[c]) for c in df_ready.columns)
    assert set(df_ready["target"].unique()).issubset({0, 1})
    assert os.path.exists(os.path.join(tmp_path, "data.csv"))
    assert os.path.exists(os.path.join(tmp_path, "dataset_metadata.json"))


def test_auto_workbench_iris_multiclass_and_zero_leakage_svc(tmp_path):
    iris_df = sns.load_dataset("iris")
    df_ready = preprocess_dataset(
        data_source=iris_df,
        target_col="species",
        scale_features=False,
        export_as_data_csv=True,
        output_dir=str(tmp_path),
        dataset_name="iris",
    )

    assert df_ready.shape == (149, 5)
    assert list(df_ready.columns) == [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
        "target",
    ]

    with open(os.path.join(tmp_path, "dataset_metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["recommended_scoring"] == "f1_macro"
    assert meta["class_names"] == ["setosa", "versicolor", "virginica"]

    X = df_ready.drop(columns=["target"])
    y = df_ready["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipe = Pipeline([("scaler", StandardScaler()), ("svc", SVC(random_state=42))])
    pipe.fit(X_train, y_train)
    assert pipe.score(X_test, y_test) >= 0.90


def test_task_router_detects_binary_multiclass_and_regression():
    task_bin, _, score_bin = detect_ml_task_and_models(pd.Series([0, 1, 0, 1]))
    task_multi, _, score_multi = detect_ml_task_and_models(pd.Series([0, 1, 2, 0, 1, 2]))
    task_reg, _, score_reg = detect_ml_task_and_models(pd.Series(np.linspace(0.1, 99.9, 50)))

    assert "BINARY" in task_bin and score_bin == "f1"
    assert "MULTI-CLASS" in task_multi and score_multi == "f1_macro"
    assert "REGRESSION" in task_reg and score_reg == "r2"


def test_hyperparameter_workbench_svc():
    iris_df = sns.load_dataset("iris")
    X = iris_df.drop(columns=["species"])
    y = iris_df["species"].astype("category").cat.codes
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    hp = HyperparameterWorkbench(random_state=42, cv=3)
    best_params, leaderboard = hp.tune(
        model_name="svc",
        X_train=X_train,
        y_train=y_train,
        scoring="f1_macro",
        custom_grid={"svc__C": [1], "svc__kernel": ["linear"], "svc__gamma": ["scale"]},
        top_n=1,
    )

    assert best_params["svc__kernel"] == "linear"
    assert leaderboard.loc[0, "mean_test_score"] >= 0.90
