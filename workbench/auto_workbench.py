import json
import os
import pandas as pd

try:
    from data_intention import DataIntentionWorkbench
    from data_cleaner import DataCleanerWorkbench
    from data_featurizer_scaler import DataFeaturizerScalerWorkbench
except ImportError:
    from .data_intention import DataIntentionWorkbench
    from .data_cleaner import DataCleanerWorkbench
    from .data_featurizer_scaler import DataFeaturizerScalerWorkbench


def detect_ml_task_and_models(y_series: pd.Series) -> tuple[str, list, str]:
    """
    Analyzes the final encoded target column 'y' and determines whether the
    dataset is Binary Classification, Multi-Class Classification, or Regression,
    then recommends matching model notebooks and the default scoring metric.
    """
    unique_count = int(y_series.nunique(dropna=True))
    is_integer_like = (y_series % 1 == 0).all()

    if is_integer_like and unique_count == 2:
        task_type = "BINARY CLASSIFICATION (2 Classes: 0, 1)"
        recommended_models = [
            "model_logistic_regression.ipynb",
            "model_svm.ipynb",
            "model_knn.ipynb",
            "model_navies_bays.ipynb",
        ]
        recommended_scoring = "f1"
    elif is_integer_like and 2 < unique_count <= 15:
        task_type = f"MULTI-CLASS CLASSIFICATION ({unique_count} Classes)"
        recommended_models = [
            "model_svm.ipynb",
            "model_knn.ipynb",
            "model_navies_bays.ipynb",
            "model_logistic_regression.ipynb (multinomial)",
        ]
        recommended_scoring = "f1_macro"
    else:
        task_type = f"REGRESSION (Continuous Numeric Target | {unique_count} Unique Values)"
        recommended_models = [
            "model_linear_regression.ipynb (and KNeighborsRegressor)"
        ]
        recommended_scoring = "r2"

    return task_type, recommended_models, recommended_scoring


def preprocess_dataset(
    data_source,
    target_col: str = None,
    positive_label=None,
    extra_drop_cols: list = None,
    custom_features: dict = None,
    scale_features: bool = False,
    scaler_method: str = "standard",
    export_as_data_csv: bool = True,
    output_dir: str = ".",
    dataset_name: str = None,
) -> pd.DataFrame:
    """
    Universal Preprocessing Pipeline (Scenario 1 -> Scenario 2 -> Scenario 3)
    ------------------------------------------------------------------------
    Accepts either a CSV filepath or an in-memory pandas DataFrame, produces a
    100% numeric, cleaned, encoded dataset with target column named 'target',
    saves it directly as 'data.csv' (plus 'dataset_metadata.json'), and routes
    the ML task type and scoring metric.
    """
    os.makedirs(output_dir, exist_ok=True)

    if isinstance(data_source, pd.DataFrame):
        source_name = dataset_name or "dataframe_dataset.csv"
        if not source_name.lower().endswith(".csv"):
            source_name = f"{source_name}.csv"
        pipeline_label = f"In-memory DataFrame ({source_name})"
    else:
        source_name = str(data_source)
        pipeline_label = source_name

    print("#" * 70)
    print(f"PREPROCESSING PIPELINE STARTED FOR: {pipeline_label}")
    print("#" * 70)

    # --- SCENARIO 1: Intention, Evaluation & Real-World Pruning ---
    wb1 = DataIntentionWorkbench(data_source, dataset_name=source_name)
    wb1.judge_real_world_impact(target_col=target_col, positive_label=positive_label)
    wb1.auto_prune(extra_cols_to_drop=extra_drop_cols, extra_reason="Domain/Fairness exclusion")
    df_stage1 = wb1.real_world_sense_summary()
    detected_target = wb1.target

    # --- SCENARIO 2: Cleaning, Imputation & Numeric Minimization ---
    wb2 = DataCleanerWorkbench(df_stage1, target_col=detected_target, source_filepath=source_name)
    wb2.drop_heavy_missing_and_duplicates(col_missing_thresh=0.50, row_missing_thresh=0.50)
    wb2.fit_and_fill_nulls()
    wb2.minimize_numeric_values(decimal_places=4, clip_outliers=False)
    wb2.resize_and_maintain_order(save_csv=True, output_dir=output_dir)

    # --- SCENARIO 3: Feature Engineering, Encoding & Format Standardization ---
    wb3 = DataFeaturizerScalerWorkbench(wb2.clean_filepath, target_col=detected_target)
    wb3.engineer_features(custom_features=custom_features, auto_log_skewed=True)
    wb3.encode_target(positive_label=positive_label)
    wb3.encode_categorical_features(drop_first=True)

    if scale_features:
        wb3.scale_features(method=scaler_method, scale_binary=False)
    else:
        print("[STEP 4 - SCALING] Skipped (Your model notebooks handle StandardScaler after train_test_split).")

    df_ready = wb3.export_ready_dataset(save_csv=False)

    # Ensure integer target dtype if discrete classes (prevents 'Unknown label type: continuous')
    if (df_ready[detected_target] % 1 == 0).all():
        df_ready[detected_target] = df_ready[detected_target].astype(int)

    # Standardize target column name to 'target' for all model notebooks
    if detected_target != "target":
        df_ready = df_ready.rename(columns={detected_target: "target"})
        print(f"[STANDARDIZED] Target column '{detected_target}' -> 'target'")

    # Detect ML Task Type, Recommended Models & Scoring Metric
    task_type, recommended_models, recommended_scoring = detect_ml_task_and_models(df_ready["target"])

    # Save named ready file + universal 'data.csv'
    base_name = os.path.basename(source_name)
    ready_named_path = os.path.join(output_dir, f"ready_{base_name}")
    df_ready.to_csv(ready_named_path, index=False)

    if wb3.target_mapping:
        class_names = [
            label for label, _ in sorted(wb3.target_mapping.items(), key=lambda kv: kv[1])
        ]
    else:
        class_names = [str(v) for v in sorted(df_ready["target"].unique().tolist())]

    if export_as_data_csv:
        universal_path = os.path.join(output_dir, "data.csv")
        df_ready.to_csv(universal_path, index=False)

        metadata_path = os.path.join(output_dir, "dataset_metadata.json")
        metadata = {
            "original_target": detected_target,
            "task_type": task_type,
            "recommended_scoring": recommended_scoring,
            "target_mapping": wb3.target_mapping,
            "class_names": class_names,
            "feature_names": [c for c in df_ready.columns if c != "target"],
            "n_rows": int(df_ready.shape[0]),
            "n_features": int(df_ready.shape[1] - 1),
        }
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    print("\n" + "=" * 70)
    print("FINAL WORKBENCH VERDICT & MODEL ROUTING")
    print("=" * 70)
    print(f"  Original Target Name : '{detected_target}' (Renamed to 'target')")
    print(f"  Detected ML Task     : {task_type}")
    print(f"  Recommended Scoring  : {recommended_scoring}")
    print(f"  Class Labels         : {class_names}")
    print(f"  Target Distribution  : {df_ready['target'].value_counts().head(5).to_dict()}")
    print("  Recommended Notebooks:")
    for model_nb in recommended_models:
        print(f"     -> {model_nb}")
    print(f"  Saved Ready File     : {ready_named_path}")
    if export_as_data_csv:
        print(f"  Saved Universal File : {universal_path} (Ready for X = df.drop(columns=['target']), y = df['target'])")
        print(f"  Saved Metadata File  : {metadata_path}")
    print("=" * 70)

    return df_ready
