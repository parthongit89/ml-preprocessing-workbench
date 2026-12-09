"""Zero-setup runnable demo using Seaborn's Iris dataset."""

import os
import sys

# Allow running directly via `python examples/quickstart_iris.py`
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import seaborn as sns
from workbench import preprocess_dataset


def main():
    iris_df = sns.load_dataset("iris")
    output_dir = os.path.join(os.path.dirname(__file__), "output")

    df_ready = preprocess_dataset(
        data_source=iris_df,
        target_col="species",
        scale_features=False,  # Keep False so StandardScaler runs after train_test_split
        export_as_data_csv=True,
        output_dir=output_dir,
        dataset_name="iris",
    )

    print("\nPreview of model-ready data:")
    print(df_ready.head())


if __name__ == "__main__":
    main()
