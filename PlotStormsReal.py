#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Create an individual bar chart of rainfall intensity versus time for each
historic real-storm time series in ML_RealStorm_TS.

Expected input files:
- realstorm_20150830.csv
- realstorm_20150922.csv
- realstorm_20170518.csv
- realstorm_20170724.csv

Expected rainfall column:
- Rainfall_Intensity
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


# ============================================================================
# USER SETTINGS
# ============================================================================

REAL_STORM_ROOT = Path(r"C:\MasterThesis\MachineLearning\ML_RealStorm_TS")
OUTPUT_DIR = Path(r"C:\MasterThesis\MachineLearning\ML_CNN_outputs\cnn_figures\realstorm_barcharts")

RAIN_COLUMN = "Rainfall_Intensity"

axis_label_fontsize = 20
tick_fontsize = 18
legend_fontsize = 18

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def read_real_storm_csv(csv_path: Path) -> pd.DataFrame:
    """Read one real-storm rainfall CSV."""
    try:
        df = pd.read_csv(csv_path, sep=None, engine="python")
    except Exception as exc:
        raise ValueError(f"Could not read CSV file: {csv_path}\n{exc}") from exc

    df.columns = [str(c).strip() for c in df.columns]

    if RAIN_COLUMN not in df.columns:
        raise ValueError(
            f"Column '{RAIN_COLUMN}' not found in {csv_path.name}. "
            f"Available columns: {list(df.columns)}"
        )

    df[RAIN_COLUMN] = pd.to_numeric(df[RAIN_COLUMN], errors="coerce")

    if df[RAIN_COLUMN].isna().any():
        raise ValueError(f"NaN values found in rainfall column of {csv_path.name}")

    return df


def make_time_labels(n_steps: int) -> list[str]:
    """
    Create time labels for 5-minute intervals.
    Example: 00:00, 00:05, 00:10, ...
    """
    labels = []
    for i in range(n_steps):
        minutes = i * 5
        hours = minutes // 60
        mins = minutes % 60
        labels.append(f"{hours:02d}:{mins:02d}")
    return labels


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    csv_files = sorted(REAL_STORM_ROOT.glob("realstorm_*.csv"))

    if not csv_files:
        raise FileNotFoundError(f"No realstorm_*.csv files found in: {REAL_STORM_ROOT}")

    for csv_path in csv_files:
        df = read_real_storm_csv(csv_path)

        rainfall = df[RAIN_COLUMN].to_numpy(dtype=float)
        n_steps = len(rainfall)

        x = np.arange(n_steps)
        time_labels = make_time_labels(n_steps)

        storm_name = csv_path.stem

        plt.figure(figsize=(18, 8))
        plt.bar(x, rainfall, label=storm_name)

        # plt.title(storm_name)
        plt.xlabel("Time", fontsize=axis_label_fontsize)
        plt.ylabel("Rainfall Intensity [mm/h]", fontsize=axis_label_fontsize)
        plt.xticks(x, time_labels, rotation=45, fontsize=tick_fontsize)
        plt.yticks(fontsize=tick_fontsize)
        plt.grid(True, axis="y", alpha=0.3)

        plt.legend(
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
            borderaxespad=0,
            fontsize=legend_fontsize,
        )

        plt.tight_layout()

        output_path = OUTPUT_DIR / f"{storm_name}_barchart.png"
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"Saved figure to: {output_path}")


if __name__ == "__main__":
    main()