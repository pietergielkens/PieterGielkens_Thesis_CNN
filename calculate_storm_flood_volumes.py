"""
calculate_storm_flood_volumes.py

Purpose
-------
Scan the folder ML_Training_comp_storm, read only the seven rainfall
subscenario CSV files per rainfall scenario, calculate storm rainfall depth
and storm volume, then plot the train/validation/test split.

Folder structure expected
-------------------------
ML_Training_comp_storm/
    T10x1.00/
        T10x1.00_FSRP.csv
        T10x1.00_FDRP.csv
        T10x1.00_MSRP.csv
        T10x1.00_MDRP.csv
        T10x1.00_RSRP.csv
        T10x1.00_RDRP.csv
        T10x1.00_URP.csv
        T10x1.00_SUMMARY.csv   <-- ignored
    T10x1.05/
        ...

Rainfall calculation
--------------------
The rainfall intensity is given in mm/h.

For a constant timestep of 5 minutes:

    timestep_hours = 5 / 60

    rainfall_depth_mm = sum(Rainfall_Intensity_mm_per_h) * timestep_hours

    rainfall_volume_m3 = rainfall_depth_mm / 1000 * AREA_M2

Important
---------
Set AREA_M2 to your contributing catchment area or total raster-cell area in m².
If AREA_M2 = 1.0, the result is m³ per m².
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Any

import pandas as pd
import matplotlib.pyplot as plt


# =============================================================================
# USER SETTINGS
# =============================================================================

ROOT_DIR = Path(r"C:\MasterThesis\MachineLearning\ML_Training_comp_storm")

# Replace this with your real contributing area in square metres.
# Example:
# AREA_M2 = 250_000.0
AREA_M2 = 1.0

# The rainfall time step in the CSV files.
TIMESTEP_MINUTES = 5

EXPECTED_SUBSCENARIOS: List[str] = [
    "FSRP",
    "FDRP",
    "MSRP",
    "MDRP",
    "RSRP",
    "RDRP",
    "URP",
]

VAL_SCENARIOS: List[str] = [
    "T10x1.35",
    "T100x1.20",
]

TEST_SCENARIOS: List[str] = [
    "T10x1.40",
    "T100x1.10",
    "T100x1.25",
]

OUTPUT_CSV = Path("storm_flood_volumes.csv")
OUTPUT_FIGURE = Path("storm_flood_volumes_split.png")


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def is_valid_subscenario_csv(csv_path: Path, rainfall_scenario: str) -> bool:
    """
    Return True only for the seven expected subscenario CSV files.

    Example valid files for rainfall_scenario = "T10x1.20":

        T10x1.20_FSRP.csv
        T10x1.20_FDRP.csv
        T10x1.20_MSRP.csv
        T10x1.20_MDRP.csv
        T10x1.20_RSRP.csv
        T10x1.20_RDRP.csv
        T10x1.20_URP.csv

    Files such as T10x1.20_SUMMARY.csv are ignored.
    """
    valid_names = {
        f"{rainfall_scenario}_{subscenario}.csv"
        for subscenario in EXPECTED_SUBSCENARIOS
    }
    return csv_path.name in valid_names


def extract_subscenario(csv_path: Path, rainfall_scenario: str) -> str:
    """
    Extract the subscenario name from a valid CSV filename.

    Example:
        T10x1.20_FDRP.csv -> FDRP
    """
    stem = csv_path.stem
    prefix = f"{rainfall_scenario}_"

    if not stem.startswith(prefix):
        raise ValueError(f"Unexpected filename format: {csv_path.name}")

    return stem.replace(prefix, "")


def read_rainfall_csv(csv_path: Path) -> pd.DataFrame:
    """
    Read a rainfall CSV file.

    The function first tries normal comma-separated reading.
    If that produces only one column, it tries tab-separated reading.

    It also strips whitespace from column names.
    """
    df = pd.read_csv(csv_path)

    if len(df.columns) == 1:
        df = pd.read_csv(csv_path, sep="\t")

    df.columns = [str(col).strip() for col in df.columns]

    return df


def find_rainfall_column(df: pd.DataFrame, csv_path: Path) -> str:
    """
    Find the rainfall intensity column.

    Expected column name:
        Rainfall_Intensity

    The function is tolerant to small variations such as:
        rainfall_intensity
        Rainfall Intensity
        Rainfall_Intensity_mm_h
    """
    normalized_columns = {
        str(col).strip().lower().replace(" ", "_"): col
        for col in df.columns
    }

    possible_names = [
        "rainfall_intensity",
        "rainfall_intensity_mm_h",
        "rainfall_intensity_mm/hr",
        "rainfall_intensity_mm_per_h",
        "rainfall",
        "intensity",
    ]

    for name in possible_names:
        if name in normalized_columns:
            return normalized_columns[name]

    raise ValueError(
        f"Could not find a rainfall intensity column in {csv_path}. "
        f"Available columns: {list(df.columns)}"
    )


def calculate_volume_for_file(csv_path: Path, rainfall_scenario: str) -> Dict[str, Any]:
    """
    Calculate rainfall depth and rainfall volume for one subscenario CSV file.

    Formula:
        rainfall_depth_mm = sum(intensity_mm_per_h) * timestep_hours

        flood_volume_m3 = rainfall_depth_mm / 1000 * AREA_M2
    """
    subscenario = extract_subscenario(csv_path, rainfall_scenario)

    df = read_rainfall_csv(csv_path)
    rainfall_col = find_rainfall_column(df, csv_path)

    rainfall_intensity = pd.to_numeric(df[rainfall_col], errors="coerce")

    missing_values = rainfall_intensity.isna().sum()
    if missing_values > 0:
        print(
            f"Warning: {csv_path.name} contains {missing_values} non-numeric "
            f"rainfall values. These rows are ignored."
        )

    rainfall_intensity = rainfall_intensity.dropna()

    timestep_hours = TIMESTEP_MINUTES / 60.0

    sum_intensity_mm_per_h = rainfall_intensity.sum()
    number_of_timesteps = len(rainfall_intensity)
    storm_duration_hours = number_of_timesteps * timestep_hours

    rainfall_depth_mm = sum_intensity_mm_per_h * timestep_hours
    flood_volume_m3 = rainfall_depth_mm / 1000.0 * AREA_M2

    if rainfall_scenario in VAL_SCENARIOS:
        split = "validation"
    elif rainfall_scenario in TEST_SCENARIOS:
        split = "testing"
    else:
        split = "training"

    return {
        "rainfall_scenario": rainfall_scenario,
        "subscenario": subscenario,
        "split": split,
        "csv_file": csv_path.name,
        "number_of_timesteps": number_of_timesteps,
        "storm_duration_hours": storm_duration_hours,
        "timestep_minutes": TIMESTEP_MINUTES,
        "timestep_hours": timestep_hours,
        "sum_rainfall_intensity_mm_per_h": sum_intensity_mm_per_h,
        "rainfall_depth_mm": rainfall_depth_mm,
        "area_m2": AREA_M2,
        "flood_volume_m3": flood_volume_m3,
    }


def scan_all_scenarios(root_dir: Path) -> pd.DataFrame:
    """
    Scan all rainfall scenario folders and calculate volumes for valid files only.
    """
    if not root_dir.exists():
        raise FileNotFoundError(f"Root folder does not exist: {root_dir}")

    rows: List[Dict[str, Any]] = []

    scenario_folders = sorted(
        [path for path in root_dir.iterdir() if path.is_dir()],
        key=lambda path: path.name,
    )

    if not scenario_folders:
        raise FileNotFoundError(f"No scenario folders found inside: {root_dir}")

    for scenario_folder in scenario_folders:
        rainfall_scenario = scenario_folder.name

        valid_csv_files = sorted(
            [
                csv_path
                for csv_path in scenario_folder.glob("*.csv")
                if is_valid_subscenario_csv(csv_path, rainfall_scenario)
            ],
            key=lambda path: path.name,
        )

        found_subscenarios = {
            extract_subscenario(csv_path, rainfall_scenario)
            for csv_path in valid_csv_files
        }

        missing_subscenarios = sorted(
            set(EXPECTED_SUBSCENARIOS) - found_subscenarios
        )

        if missing_subscenarios:
            print(
                f"Warning: {rainfall_scenario} is missing these subscenario files: "
                f"{missing_subscenarios}"
            )

        for csv_path in valid_csv_files:
            rows.append(calculate_volume_for_file(csv_path, rainfall_scenario))

    if not rows:
        raise FileNotFoundError(
            "No valid subscenario CSV files were found. "
            "Check the folder path and file naming convention."
        )

    return pd.DataFrame(rows)


def print_calculation_example(results: pd.DataFrame) -> None:
    """
    Print one detailed calculation example so the calculation is visible.
    """
    first = results.iloc[0]

    print("\nExample calculation")
    print("-------------------")
    print(f"CSV file: {first['csv_file']}")
    print(f"Rainfall scenario: {first['rainfall_scenario']}")
    print(f"Subscenario: {first['subscenario']}")
    print(f"Number of timesteps: {first['number_of_timesteps']}")
    print(f"Timestep: {first['timestep_minutes']} minutes")
    print(f"Timestep in hours: {first['timestep_hours']}")
    print(
        "Sum of rainfall intensities: "
        f"{first['sum_rainfall_intensity_mm_per_h']:.6f} mm/h"
    )
    print(
        "Rainfall depth: "
        f"{first['sum_rainfall_intensity_mm_per_h']:.6f} * "
        f"{first['timestep_hours']:.6f} "
        f"= {first['rainfall_depth_mm']:.6f} mm"
    )
    print(
        "Flood volume: "
        f"{first['rainfall_depth_mm']:.6f} / 1000 * "
        f"{first['area_m2']:.6f} "
        f"= {first['flood_volume_m3']:.6f} m³"
    )
    print()


def scenario_sort_key(scenario: str) -> tuple:
    """
    Sort rainfall scenarios in a more logical order.

    Examples:
        T10x1.00
        T10x1.05
        T100x1.00
        T1000x1.00
    """
    try:
        return_period_part, multiplier_part = scenario.split("x")
        return_period = int(return_period_part.replace("T", ""))
        multiplier = float(multiplier_part)
        return return_period, multiplier
    except Exception:
        return 999999, scenario


def plot_volumes(results: pd.DataFrame, output_figure: Path) -> None:
    """
    Plot flood volumes by rainfall scenario.

    Every subscenario is shown as one point.
    The split is shown using different colors.
    """
    scenario_order = sorted(
        results["rainfall_scenario"].unique(),
        key=scenario_sort_key,
    )

    x_positions = {
        scenario: index
        for index, scenario in enumerate(scenario_order)
    }

    plot_df = results.copy()
    plot_df["x"] = plot_df["rainfall_scenario"].map(x_positions)

    split_styles = {
        "training": {
            "color": "tab:blue",
            "marker": "o",
            "label": "Training",
        },
        "validation": {
            "color": "tab:orange",
            "marker": "s",
            "label": "Validation",
        },
        "testing": {
            "color": "tab:green",
            "marker": "^",
            "label": "Testing",
        },
    }

    plt.figure(figsize=(14, 7))

    for split, style in split_styles.items():
        subset = plot_df[plot_df["split"] == split]

        if subset.empty:
            continue

        plt.scatter(
            subset["x"],
            subset["flood_volume_m3"],
            color=style["color"],
            marker=style["marker"],
            label=style["label"],
            alpha=0.85,
            s=70,
            edgecolors="black",
            linewidths=0.4,
        )

    plt.xticks(
        ticks=list(x_positions.values()),
        labels=list(x_positions.keys()),
        rotation=45,
        ha="right",
    )

    plt.xlabel("Rainfall scenario")
    plt.ylabel("Flood volume [m³]")
    plt.title("Calculated flood volumes per rainfall scenario and data split")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()

    plt.savefig(output_figure, dpi=300)
    plt.show()

    print(f"Figure saved to: {output_figure.resolve()}")


def main() -> None:
    results = scan_all_scenarios(ROOT_DIR)

    print_calculation_example(results)

    results = results.sort_values(
        by=["rainfall_scenario", "subscenario"],
        key=lambda col: col.map(scenario_sort_key)
        if col.name == "rainfall_scenario"
        else col,
    )

    results.to_csv(OUTPUT_CSV, index=False)

    print(f"Results saved to: {OUTPUT_CSV.resolve()}")
    print()
    print("Rows calculated:", len(results))
    print()
    print("Split counts:")
    print(results["split"].value_counts())
    print()

    print("Average flood volume per rainfall scenario:")
    summary = (
        results
        .groupby(["rainfall_scenario", "split"], as_index=False)
        .agg(
            mean_flood_volume_m3=("flood_volume_m3", "mean"),
            min_flood_volume_m3=("flood_volume_m3", "min"),
            max_flood_volume_m3=("flood_volume_m3", "max"),
            number_of_subscenarios=("subscenario", "count"),
        )
    )

    print(summary.to_string(index=False))
    print()

    plot_volumes(results, OUTPUT_FIGURE)


if __name__ == "__main__":
    main()