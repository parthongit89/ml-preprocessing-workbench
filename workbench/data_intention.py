import pandas as pd
import numpy as np
try:
    from IPython.display import display
except ImportError:
    def display(obj):
        print(obj)


class DataIntentionWorkbench:
    """
    Scenario 1: Intention, Data & Manipulation Workbench (Auto + Manual Mode)
    -------------------------------------------------------------------------
    Handles general CSV ingestion, structural auditing, automatic target
    detection, real-world impact evaluation, and auto/manual feature pruning.
    """

    TARGET_KEYWORDS = [
        "target", "label", "class", "approved", "turnover", "churn",
        "survived", "price", "salary", "outcome", "status", "default",
        "diagnosis", "result", "attrition", "left", "fraud", "y"
    ]

    def __init__(self, data_source, dataset_name: str = "dataset.csv"):
        if isinstance(data_source, pd.DataFrame):
            name = dataset_name or "dataset.csv"
            if not name.lower().endswith(".csv"):
                name = f"{name}.csv"
            self.filepath = name
            self.raw_df = data_source.copy()
            source_label = f"In-memory DataFrame ({name})"
        else:
            self.filepath = str(data_source)
            self.raw_df = pd.read_csv(self.filepath)
            source_label = f"'{self.filepath}'"

        self.df = self.raw_df.copy()
        self.df.columns = [col.strip() for col in self.df.columns]

        self.target = None
        self.suggested_targets = []
        self.auto_noise_cols = []
        self.dropped_log = {}

        print(f"[LOADED] {source_label} | Shape: {self.df.shape[0]} rows x {self.df.shape[1]} columns")

    def evaluate_and_describe(self) -> pd.DataFrame:
        """
        Profiles features, identifies noise/ID columns, and auto-detects
        probable target columns for any Kaggle CSV.
        """
        summary = []
        n_rows = len(self.df)
        self.auto_noise_cols = []
        self.suggested_targets = []

        for col in self.df.columns:
            series = self.df[col]
            missing_cnt = int(series.isna().sum())
            missing_pct = round((missing_cnt / n_rows) * 100, 2)
            unique_cnt = int(series.nunique(dropna=True))
            unique_ratio = round((unique_cnt / max(n_rows - missing_cnt, 1)) * 100, 2)
            dtype = str(series.dtype)
            is_num = pd.api.types.is_numeric_dtype(series)
            col_lower = col.lower()

            # Classify semantic role
            if unique_cnt <= 1:
                role = "Constant (No Variance)"
                self.auto_noise_cols.append(col)
            elif ("id" == col_lower or col_lower.endswith("_id") or col_lower.startswith("id_") or "id" in col_lower) and unique_ratio > 80:
                role = "Identifier (ID)"
                self.auto_noise_cols.append(col)
            elif not is_num and unique_ratio > 90:
                role = "High-Cardinality Text / ID"
                self.auto_noise_cols.append(col)
            elif not is_num or unique_cnt <= 10:
                role = "Categorical / Discrete"
            else:
                role = "Continuous Numeric"

            # Auto-detect likely target candidates
            if col not in self.auto_noise_cols:
                if any(kw in col_lower for kw in self.TARGET_KEYWORDS):
                    self.suggested_targets.append(col)

            samples = series.dropna().unique()[:3].tolist()
            summary.append({
                "Feature": col,
                "Dtype": dtype,
                "Semantic_Role": role,
                "Missing_Cnt": missing_cnt,
                "Missing_%": missing_pct,
                "Unique_Cnt": unique_cnt,
                "Sample_Values": samples
            })

        # Fallback: Kaggle datasets almost always put the target in the last column
        last_col = self.df.columns[-1]
        if last_col not in self.suggested_targets and last_col not in self.auto_noise_cols:
            self.suggested_targets.append(last_col)

        report_df = pd.DataFrame(summary)
        print("\n[AUDIT] DATA EVALUATION & FEATURE DESCRIPTION:")
        display(report_df)
        print(f"[SUGGESTED TARGETS] : {self.suggested_targets}")
        print(f"[AUTO-NOISE FLAGGED] : {self.auto_noise_cols}")
        return report_df

    def judge_real_world_impact(self, target_col: str = None, positive_label=None):
        """
        Evaluates statistical signal against the target. If target_col is None,
        automatically picks the top suggested target.
        """
        if not self.suggested_targets and not self.auto_noise_cols:
            self.evaluate_and_describe()

        if target_col is None:
            if not self.suggested_targets:
                raise ValueError("Could not auto-detect target. Please pass target_col explicitly.")
            target_col = self.suggested_targets[0]
            print(f"\n[AUTO-TARGET] No target specified -> Automatically selected '{target_col}'")

        if target_col not in self.df.columns:
            raise ValueError(f"Target '{target_col}' not found. Available columns: {list(self.df.columns)}")

        self.target = target_col
        temp_df = self.df.dropna(subset=[target_col]).copy()

        if not pd.api.types.is_numeric_dtype(temp_df[target_col]):
            if positive_label is not None:
                temp_df["_target_signal"] = (temp_df[target_col] == positive_label).astype(float)
            else:
                temp_df["_target_signal"] = temp_df[target_col].astype("category").cat.codes.astype(float)
        else:
            temp_df["_target_signal"] = temp_df[target_col].astype(float)

        numeric_cols = temp_df.select_dtypes(include=[np.number]).columns.drop("_target_signal", errors="ignore")
        correlations = temp_df[numeric_cols].corrwith(temp_df["_target_signal"]).abs().sort_values(ascending=False)

        print(f"\n[TARGET] SELECTED: '{target_col}'")
        print(f"         Distribution (including NaN): {self.df[target_col].value_counts(dropna=False).to_dict()}")

        print("\n[SIGNAL] NUMERIC CORRELATION RANKING (|r| with Target):")
        for feat, corr in correlations.items():
            tag = "[NOISE/ID]" if feat in self.auto_noise_cols else ("[HIGH]" if corr >= 0.25 else "[LOW/MOD]")
            print(f"   - {feat:<22} | |r| = {corr:.4f} | {tag}")

    def refine_target(self, drop_alternative_targets: list = None):
        """Drops rows where target is missing and removes secondary target columns."""
        if not self.target:
            raise RuntimeError("Call judge_real_world_impact() before refining target.")

        before_rows = len(self.df)
        self.df = self.df.dropna(subset=[self.target]).reset_index(drop=True)
        dropped_rows = before_rows - len(self.df)
        print(f"\n[TARGET REFINED] '{self.target}': Dropped {dropped_rows} rows with missing target values.")

        if drop_alternative_targets:
            self.delete_features(drop_alternative_targets, reason="Alternative/Secondary target removed")

    def delete_features(self, cols_to_drop: list, reason: str = "Low real-world impact"):
        """Safely drops specified features and logs the justification."""
        existing = [c for c in cols_to_drop if c in self.df.columns and c != self.target]
        if not existing:
            return
        for col in existing:
            self.dropped_log[col] = reason
        self.df = self.df.drop(columns=existing)
        print(f"[DROPPED] {existing} -> Reason: {reason}")

    def auto_prune(self, extra_cols_to_drop: list = None, extra_reason: str = "Domain exclusion"):
        """
        One-click cleanup: automatically drops all detected ID/Constant/Noise columns,
        refines the target, and optionally drops any extra domain-specific columns.
        """
        self.refine_target()
        if self.auto_noise_cols:
            self.delete_features(self.auto_noise_cols, reason="Auto-detected ID / Constant / High-cardinality noise")
        if extra_cols_to_drop:
            self.delete_features(extra_cols_to_drop, reason=extra_reason)

    def real_world_sense_summary(self) -> pd.DataFrame:
        """Prints the final audit trail and returns the cleaned Stage-1 DataFrame."""
        print("\n" + "=" * 65)
        print("SCENARIO 1 FINAL AUDIT: REAL-WORLD INTENTION SUMMARY")
        print("=" * 65)
        print(f"  Final Dataset Shape : {self.df.shape[0]} rows x {self.df.shape[1]} columns")
        print(f"  Primary Target      : {self.target}")
        print(f"  Retained Features   : {[c for c in self.df.columns if c != self.target]}")
        print("\n  Audit Log of Removed Columns:")
        if not self.dropped_log:
            print("    (None)")
        else:
            for col, reason in self.dropped_log.items():
                print(f"    - {col:<20} -> {reason}")
        print("=" * 65)
        return self.df