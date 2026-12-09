import os
import pandas as pd
import numpy as np


class DataCleanerWorkbench:
    """
    Scenario 2: Generalized Data Cleaning & Standardization Workbench
    ------------------------------------------------------------------
    Maintains a strict, leakage-safe cleaning sequence:
      1. Drop exact duplicates
      2. Drop rows/columns exceeding missingness thresholds
      3. Smart imputation via Mean, Median, and Mode (fit on train / apply on test)
      4. Minimize numeric footprint (clean integer casting, float32 downcasting, rounding)
      5. Resize & reorder columns (Numeric -> Categorical -> Target), reset index,
         and export clean_{file_name}.csv for Scenario 3
    """

    def __init__(self, df: pd.DataFrame, target_col: str = None, source_filepath: str = "dataset.csv"):
        if df is None or not isinstance(df, pd.DataFrame):
            raise ValueError("Invalid DataFrame passed to DataCleanerWorkbench. Ensure Stage 1 returns self.df.")
        self.raw_df = df.copy()
        self.df = df.copy()
        self.target = target_col
        self.source_filepath = source_filepath
        self.clean_filepath = None
        self.impute_values = {}   # Stores fitted {col: fill_value} for test/production reuse
        self.impute_methods = {}  # Stores {col: 'mean' | 'median' | 'mode'}
        self.dropped_cols = []

        print(f"\n[INIT CLEANER] Input Shape: {self.df.shape[0]} rows x {self.df.shape[1]} columns | Target: '{self.target}'")

    def drop_heavy_missing_and_duplicates(self, col_missing_thresh: float = 0.50, row_missing_thresh: float = 0.50):
        """
        Step 1 & 2: Removes duplicate rows and drops columns/rows with excessive missing datapoints.
        """
        dup_count = int(self.df.duplicated().sum())
        if dup_count > 0:
            self.df = self.df.drop_duplicates().reset_index(drop=True)
        print(f"[STEP 1 - DUPLICATES] Removed {dup_count} duplicate rows.")

        feature_cols = [c for c in self.df.columns if c != self.target]
        missing_col_ratio = self.df[feature_cols].isna().mean()
        cols_to_drop = missing_col_ratio[missing_col_ratio > col_missing_thresh].index.tolist()

        if cols_to_drop:
            self.dropped_cols.extend(cols_to_drop)
            self.df = self.df.drop(columns=cols_to_drop)
            print(f"[STEP 2A - HEAVY MISSING COLS] Dropped {cols_to_drop} (>{col_missing_thresh*100:.0f}% missing)")
        else:
            print(f"[STEP 2A - HEAVY MISSING COLS] None exceeded {col_missing_thresh*100:.0f}% missing threshold.")

        before_rows = len(self.df)
        feature_cols = [c for c in self.df.columns if c != self.target]
        row_missing_ratio = self.df[feature_cols].isna().mean(axis=1)
        self.df = self.df[row_missing_ratio <= row_missing_thresh].reset_index(drop=True)
        dropped_rows = before_rows - len(self.df)
        print(f"[STEP 2B - HEAVY MISSING ROWS] Dropped {dropped_rows} datapoints (>{row_missing_thresh*100:.0f}% missing features)")

    def fit_and_fill_nulls(self, custom_strategies: dict = None, skew_threshold: float = 1.0):
        """
        Step 3: Fills remaining null values using Mean, Median, or Mode.
        """
        custom_strategies = custom_strategies or {}
        feature_cols = [c for c in self.df.columns if c != self.target]

        print("\n[STEP 3 - NULL IMPUTATION LOG]:")
        for col in feature_cols:
            null_cnt = int(self.df[col].isna().sum())
            is_num = pd.api.types.is_numeric_dtype(self.df[col])

            if col in custom_strategies:
                strategy = custom_strategies[col].lower()
            elif not is_num or self.df[col].nunique(dropna=True) <= 10:
                strategy = "mode"
            else:
                skew_val = abs(self.df[col].skew(skipna=True))
                strategy = "median" if skew_val > skew_threshold else "mean"

            if strategy == "mean":
                fill_val = float(self.df[col].mean())
            elif strategy == "median":
                fill_val = float(self.df[col].median())
            elif strategy == "mode":
                mode_series = self.df[col].mode(dropna=True)
                fill_val = mode_series.iloc[0] if not mode_series.empty else "Unknown"
            else:
                raise ValueError(f"Unsupported strategy '{strategy}' for column '{col}'. Use 'mean', 'median', or 'mode'.")

            self.impute_methods[col] = strategy
            self.impute_values[col] = fill_val

            if null_cnt > 0:
                self.df[col] = self.df[col].fillna(fill_val)
                val_display = f"{fill_val:.4f}" if isinstance(fill_val, float) else str(fill_val)
                print(f"   - {col:<22} | Filled {null_cnt:<4} nulls | Method: {strategy.upper():<6} | Value: {val_display}")

    def transform_new_data(self, new_df: pd.DataFrame) -> pd.DataFrame:
        """
        Applies fitted Mean/Median/Mode rules onto unseen test CSVs without leakage.
        """
        df_copy = new_df.copy()
        df_copy = df_copy.drop(columns=[c for c in self.dropped_cols if c in df_copy.columns])
        for col, fill_val in self.impute_values.items():
            if col in df_copy.columns:
                df_copy[col] = df_copy[col].fillna(fill_val)
        return df_copy

    def minimize_numeric_values(self, decimal_places: int = 4, clip_outliers: bool = False):
        """
        Step 4: Minimizes numeric memory footprint & numerical noise.
        """
        mem_before = self.df.memory_usage(deep=True).sum() / 1024

        for col in self.df.columns:
            if col == self.target:
                continue
            if pd.api.types.is_numeric_dtype(self.df[col]):
                series = self.df[col]

                if clip_outliers and series.nunique() > 10:
                    lower = series.quantile(0.01)
                    upper = series.quantile(0.99)
                    series = series.clip(lower=lower, upper=upper)

                if pd.api.types.is_float_dtype(series) and (series % 1 == 0).all():
                    self.df[col] = pd.to_numeric(series, downcast="integer")
                elif pd.api.types.is_float_dtype(series):
                    self.df[col] = series.round(decimal_places).astype(np.float32)
                elif pd.api.types.is_integer_dtype(series):
                    self.df[col] = pd.to_numeric(series, downcast="integer")

        mem_after = self.df.memory_usage(deep=True).sum() / 1024
        reduction = ((mem_before - mem_after) / max(mem_before, 1)) * 100
        print(f"\n[STEP 4 - NUMERIC MINIMIZED] Memory reduced: {mem_before:.2f} KB -> {mem_after:.2f} KB ({reduction:.1f}% saved)")

    def resize_and_maintain_order(self, save_csv: bool = True, output_dir: str = ".") -> pd.DataFrame:
        """
        Step 5: Maintains clean structural sequence and saves clean_{file_name}.csv:
          - Resets row index sequentially (0 .. N-1)
          - Orders columns: [Numeric Features] -> [Categorical Features] -> [Target]
          - Exports clean_{original_filename}.csv for Scenario 3
        """
        self.df = self.df.reset_index(drop=True)

        feature_cols = [c for c in self.df.columns if c != self.target]
        num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(self.df[c])]
        cat_cols = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(self.df[c])]

        ordered_cols = num_cols + cat_cols
        if self.target and self.target in self.df.columns:
            ordered_cols.append(self.target)

        self.df = self.df[ordered_cols]

        if save_csv:
            base_name = os.path.basename(self.source_filepath)
            clean_name = f"clean_{base_name}"
            self.clean_filepath = os.path.join(output_dir, clean_name)
            self.df.to_csv(self.clean_filepath, index=False)

        print("\n" + "=" * 65)
        print("SCENARIO 2 FINAL AUDIT: CLEANED & ORDERED DATASET SUMMARY")
        print("=" * 65)
        print(f"  Final Shape          : {self.df.shape[0]} rows x {self.df.shape[1]} columns")
        print(f"  Remaining Nulls      : {int(self.df.isna().sum().sum())}")
        print(f"  Numeric Features ({len(num_cols)}) : {num_cols}")
        print(f"  Cat Features ({len(cat_cols)})     : {cat_cols}")
        print(f"  Target (Last Col)    : {self.target}")
        if save_csv:
            print(f"  Exported Clean CSV   : {self.clean_filepath}")
        print("=" * 65)
        return self.df