from pathlib import Path
import pandas as pd


# === Main folder containing the seven leave-one-pattern-out output folders ===
ROOT = Path(r"C:\MasterThesis\MachineLearning")

RUNS = {
    "FDRP": ROOT / "ML_CNN_outputs_leave_FDRP_out" / "cnn_tables" / "metrics_test.csv",
    "FSRP": ROOT / "ML_CNN_outputs_leave_FSRP_out" / "cnn_tables" / "metrics_test.csv",
    "MDRP": ROOT / "ML_CNN_outputs_leave_MDRP_out" / "cnn_tables" / "metrics_test.csv",
    "MSRP": ROOT / "ML_CNN_outputs_leave_MSRP_out" / "cnn_tables" / "metrics_test.csv",
    "RDRP": ROOT / "ML_CNN_outputs_leave_RDRP_out" / "cnn_tables" / "metrics_test.csv",
    "RSRP": ROOT / "ML_CNN_outputs_leave_RSRP_out" / "cnn_tables" / "metrics_test.csv",
    "URP":  ROOT / "ML_CNN_outputs_leave_URP_out"  / "cnn_tables" / "metrics_test.csv",
}

OUT_DIR = ROOT / "ML_CNN_outputs_leave_pattern_summary"
OUT_DIR.mkdir(parents=True, exist_ok=True)


rows = []

for left_out_pattern, csv_path in RUNS.items():
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing file for {left_out_pattern}: {csv_path}")

    df = pd.read_csv(csv_path)

    rows.append({
        "left_out_pattern": left_out_pattern,
        "n_test_scenarios": len(df),

        # Continuous metrics
        "mean_rmse": df["rmse"].mean(),
        "mean_mae": df["mae"].mean(),
        "mean_bias": df["bias"].mean(),
        "mean_pbias": df["pbias"].mean(),

        # Binary metrics
        "mean_precision": df["precision"].mean(),
        "mean_recall": df["recall"].mean(),
        "mean_f1_score": df["f1_score"].mean(),
        "mean_csi": df["csi"].mean(),

        # Extent metrics
        "mean_extent_bias": df["extent_bias"].mean(),
        "mean_area_diff_ha": df["area_diff_ha"].mean(),
    })


summary = pd.DataFrame(rows)

summary.to_csv(OUT_DIR / "leave_one_pattern_out_summary.csv", index=False)

continuous_table = summary[
    [
        "left_out_pattern",
        "n_test_scenarios",
        "mean_rmse",
        "mean_mae",
        "mean_bias",
        "mean_pbias",
    ]
]

binary_table = summary[
    [
        "left_out_pattern",
        "n_test_scenarios",
        "mean_precision",
        "mean_recall",
        "mean_f1_score",
        "mean_csi",
        "mean_extent_bias",
        "mean_area_diff_ha",
    ]
]

continuous_table.to_csv(OUT_DIR / "leave_one_pattern_out_continuous_metrics.csv", index=False)
binary_table.to_csv(OUT_DIR / "leave_one_pattern_out_binary_metrics.csv", index=False)

print("\nContinuous metrics")
print(continuous_table.round(4))

print("\nBinary and extent metrics")
print(binary_table.round(4))

print(f"\nSaved summary tables to: {OUT_DIR}")