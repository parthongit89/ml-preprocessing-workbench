import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler


class DataFeaturizerScalerWorkbench:
    """
    Scenario 3: Feature Engineering, Encoding & Scaling Workbench
    ------------------------------------------------------------
    Converts clean_{file_name}.csv into a 100% numeric, model-ready matrix:
      1. Domain interaction features + automatic log1p transform on heavy skew
      2. Separate Target Label Encoding (preserves target integrity)
      3. Smart Feature Encoding (Binary 0/1 + One-Hot Encoding for multi-class)
      4. Feature Scaling (StandardScaler / MinMaxScaler / RobustScaler)
      5. Final numeric audit & export to ready_{file_name}.csv (Target at last col)
    """

    def __init__(self, filepath: str, target_col: str):
        self.filepath = filepath
        self.df = pd.read_csv(filepath)
        if target_col not in self.df.columns:
            raise ValueError(f"Target '{target_col}' not found in '{filepath}'. Columns: {list(self.df.columns)}")

        self.target = target_col
        self.target_mapping = {}
        self.binary_mappings = {}
        self.ohe_columns = []
        self.scaler = None
        self.scaled_cols = []
        self.ready_filepath = None

        print(f"[INIT FEATURIZER] Loaded '{filepath}' | Shape: {self.df.shape[0]} rows x {self.df.shape[1]} columns")

    def engineer_features(self, custom_features: dict = None, auto_log_skewed: bool = True, skew_thresh: float = 1.5):
        """
        Step 1: Creates new domain features and optionally log-transforms heavily skewed continuous columns.
        - custom_features: dict of {new_col_name: callable(df)}
        - auto_log_skewed: applies log1p to non-negative continuous features with skew > skew_thresh
        """
        custom_features = custom_features or {}
        created = []

        for new_col, func in custom_features.items():
            self.df[new_col] = func(self.df)
            created.append(new_col)

        if created:
            print(f"[STEP 1A - CUSTOM FEATURES] Created {len(created)} features: {created}")

        log_transformed = []
        if auto_log_skewed:
            feature_cols = [c for c in self.df.columns if c != self.target]
            for col in feature_cols:
                if pd.api.types.is_numeric_dtype(self.df[col]) and self.df[col].nunique() > 15:
                    if (self.df[col] >= 0).all() and self.df[col].skew() > skew_thresh:
                        self.df[col] = np.log1p(self.df[col])
                        log_transformed.append(col)

        if log_transformed:
            print(f"[STEP 1B - SKEW LOG1P] Applied log1p transform to skewed columns: {log_transformed}")
        else:
            print("[STEP 1B - SKEW LOG1P] No continuous columns exceeded skew threshold.")

    def encode_target(self, positive_label=None):
        """
        Step 2: Encodes target variable cleanly into integer labels (0, 1, ...)
        and stores the exact class mapping.
        """
        y_series = self.df[self.target]

        if not pd.api.types.is_numeric_dtype(y_series):
            unique_vals = sorted(y_series.dropna().unique().tolist())
            if positive_label is not None and len(unique_vals) == 2:
                neg_label = [v for v in unique_vals if v != positive_label][0]
                self.target_mapping = {neg_label: 0, positive_label: 1}
            else:
                self.target_mapping = {val: idx for idx, val in enumerate(unique_vals)}

            self.df[self.target] = y_series.map(self.target_mapping).astype(int)
            print(f"[STEP 2 - TARGET ENCODED] '{self.target}' mapped -> {self.target_mapping}")
        else:
            # Ensure integer class labels if discrete numeric
            if (y_series % 1 == 0).all():
                self.df[self.target] = y_series.astype(int)
            print(f"[STEP 2 - TARGET VERIFIED] '{self.target}' is already numeric (dtype: {self.df[self.target].dtype}).")

    def encode_categorical_features(self, drop_first: bool = True, max_ohe_cardinality: int = 15):
        """
        Step 3: Converts all non-numeric feature columns into numbers:
          - 2 unique values -> Binary 0/1 mapping
          - 3..max_ohe_cardinality unique values -> One-Hot Encoding (pd.get_dummies)
          - >max_ohe_cardinality -> Frequency encoding
        """
        feature_cols = [c for c in self.df.columns if c != self.target]
        cat_cols = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(self.df[c])]

        if not cat_cols:
            print("[STEP 3 - ENCODING] No categorical columns found to encode.")
            return

        binary_cols = []
        ohe_candidates = []
        freq_cols = []

        for col in cat_cols:
            n_unique = self.df[col].nunique(dropna=True)
            if n_unique == 2:
                vals = sorted(self.df[col].unique().tolist())
                mapping = {vals[0]: 0, vals[1]: 1}
                self.binary_mappings[col] = mapping
                self.df[col] = self.df[col].map(mapping).astype(int)
                binary_cols.append(col)
            elif 2 < n_unique <= max_ohe_cardinality:
                ohe_candidates.append(col)
            else:
                freq_map = self.df[col].value_counts(normalize=True).to_dict()
                self.df[col] = self.df[col].map(freq_map).astype(np.float32)
                freq_cols.append(col)

        if binary_cols:
            print(f"[STEP 3A - BINARY ENCODED] {binary_cols} -> Mappings: {self.binary_mappings}")

        if ohe_candidates:
            self.df = pd.get_dummies(self.df, columns=ohe_candidates, drop_first=drop_first, dtype=int)
            self.ohe_columns = ohe_candidates
            print(f"[STEP 3B - ONE-HOT ENCODED] {ohe_candidates} (drop_first={drop_first})")

        if freq_cols:
            print(f"[STEP 3C - FREQUENCY ENCODED] High-cardinality columns: {freq_cols}")

    def scale_features(self, method: str = "standard", scale_binary: bool = False):
        """
        Step 4: Scales numeric features using StandardScaler, MinMaxScaler, or RobustScaler.
        By default, leaves binary 0/1 flags unscaled so interpretability is preserved.
        """
        scalers = {
            "standard": StandardScaler(),
            "minmax": MinMaxScaler(),
            "robust": RobustScaler()
        }
        method_key = method.lower()
        if method_key not in scalers:
            raise ValueError(f"Unsupported scaler '{method}'. Choose from 'standard', 'minmax', or 'robust'.")

        self.scaler = scalers[method_key]
        feature_cols = [c for c in self.df.columns if c != self.target]

        if scale_binary:
            cols_to_scale = feature_cols
        else:
            # Scale continuous/multi-value numeric columns, preserve pure 0/1 binary flags
            cols_to_scale = [
                c for c in feature_cols
                if not set(self.df[c].unique()).issubset({0, 1})
            ]

        self.scaled_cols = cols_to_scale
        if cols_to_scale:
            self.df[cols_to_scale] = self.scaler.fit_transform(self.df[cols_to_scale]).astype(np.float32)
            print(f"[STEP 4 - SCALING ({method_key.upper()})] Scaled {len(cols_to_scale)} continuous/discrete features.")
        else:
            print("[STEP 4 - SCALING] No multi-value numeric features required scaling.")

    def export_ready_dataset(self, save_csv: bool = True, output_dir: str = ".") -> pd.DataFrame:
        """
        Step 5: Ensures Target is in the final column position, verifies 100% numeric dtypes,
        and exports ready_{dataset_name}.csv for direct ingestion into model scripts.
        """
        feature_cols = [c for c in self.df.columns if c != self.target]
        self.df = self.df[feature_cols + [self.target]]

        non_numeric = [c for c in self.df.columns if not pd.api.types.is_numeric_dtype(self.df[c])]
        if non_numeric:
            raise RuntimeError(f"Non-numeric columns remain: {non_numeric}")

        if save_csv:
            base_name = os.path.basename(self.filepath)
            # Replace 'clean_' prefix with 'ready_' if present, else prepend 'ready_'
            if base_name.startswith("clean_"):
                ready_name = "ready_" + base_name[len("clean_"):]
            else:
                ready_name = "ready_" + base_name

            self.ready_filepath = os.path.join(output_dir, ready_name)
            self.df.to_csv(self.ready_filepath, index=False)

        print("\n" + "=" * 65)
        print("SCENARIO 3 FINAL AUDIT: 100% NUMERIC MODEL-READY DATASET")
        print("=" * 65)
        print(f"  Final Shape          : {self.df.shape[0]} rows x {self.df.shape[1]} columns")
        print(f"  Total Features (X)   : {len(feature_cols)} (All Numeric)")
        print(f"  Target Column (y)    : '{self.target}' (Last Column | Index: {self.df.shape[1]-1})")
        print(f"  Null Count           : {int(self.df.isna().sum().sum())}")
        if save_csv:
            print(f"  Exported Ready CSV   : {self.ready_filepath}")
        print("=" * 65)
        return self.df