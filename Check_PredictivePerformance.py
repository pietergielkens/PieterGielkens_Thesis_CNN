from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


# === Paths ===
TABLE_DIR = Path(r"C:\MasterThesis\MachineLearning\ML_CNN_outputs_Check_Patience_v1\cnn_tables")
FIG_DIR = Path(r"C:\MasterThesis\MachineLearning\ML_CNN_outputs_Check_Patience_v1\cnn_figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


CSV_FILES = {
    "test": TABLE_DIR / "metrics_test.csv",
    "train": TABLE_DIR / "metrics_train.csv",
    "validation": TABLE_DIR / "metrics_val.csv",
}


def read_metrics(csv_path: Path) -> pd.DataFrame:
    """
    Reads a metrics CSV and keeps only:
    sample_id, rmse, mae
    """

    df = pd.read_csv(csv_path)

    required_columns = ["sample_id", "rmse", "mae"]
    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        raise ValueError(
            f"Missing columns in {csv_path.name}: {missing_columns}. "
            f"Available columns are: {list(df.columns)}"
        )

    df = df[required_columns].copy()

    df["rmse"] = pd.to_numeric(df["rmse"], errors="coerce")
    df["mae"] = pd.to_numeric(df["mae"], errors="coerce")

    df = df.dropna(subset=["sample_id", "rmse", "mae"])

    return df


def plot_rmse_mae_barchart(df: pd.DataFrame, split_name: str, output_path: Path) -> None:
    """
    Creates a grouped bar chart with:
    - sample_id on x-axis
    - RMSE on left y-axis
    - MAE on right y-axis
    """

    x = np.arange(len(df))
    bar_width = 0.4

    fig, ax1 = plt.subplots(figsize=(10, 5))

    ax2 = ax1.twinx()

    ax1.bar(
        x - bar_width / 2,
        df["rmse"],
        width=bar_width,
        label="RMSE"
    )

    ax2.bar(
        x + bar_width / 2,
        df["mae"],
        width=bar_width,
        label="MAE",
        alpha=0.7
    )

    ax1.set_xlabel("Sample ID")
    ax1.set_ylabel("RMSE (m)")
    ax2.set_ylabel("MAE (m)")

    ax1.set_title(f"Overall predictive performance - {split_name}")

    ax1.set_xticks(x)
    ax1.set_xticklabels(df["sample_id"], rotation=45, ha="right")

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


# === Main ===
for split_name, csv_path in CSV_FILES.items():
    df_metrics = read_metrics(csv_path)

    output_file = FIG_DIR / f"overall_predictive_performance_{split_name}.png"

    plot_rmse_mae_barchart(
        df=df_metrics,
        split_name=split_name,
        output_path=output_file
    )

    print(f"Saved {split_name} graph to: {output_file}")