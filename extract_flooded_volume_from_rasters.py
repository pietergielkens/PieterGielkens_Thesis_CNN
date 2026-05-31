"""
Extract total flooded volume from InfoWorks/ML preparation depth rasters.

The script scans all subfolders inside:
    C:\MasterThesis\MachineLearning\ML_Training_prep_raster

For every .tif raster it finds, it computes:
    total_volume_m3 = sum(depth_m * pixel_area_m2)

Assumptions:
- Raster values are flood depths in metres.
- Pixel size is 2 m x 2 m, so pixel area = 4 m².
- No depth thresholding is applied.
- NoData values and NaN values are ignored.
- Negative raster values, if present, are ignored by default because negative water depth is non-physical.

Output:
    flooded_volume_overview.csv

Required packages:
    pip install rasterio pandas numpy
"""

from __future__ import annotations

from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import rasterio


# -----------------------------------------------------------------------------
# User settings
# -----------------------------------------------------------------------------
BASE_DIR = Path(r"C:\MasterThesis\MachineLearning\ML_Training_prep_raster")
OUTPUT_CSV = BASE_DIR / "flooded_volume_overview.csv"

# Raster cells are 2 m x 2 m
PIXEL_AREA_M2 = 2.0 * 2.0

# Keep False for physically meaningful flood volumes.
# If you really want to include negative raster values in the sum, set this to True.
INCLUDE_NEGATIVE_VALUES = False


# -----------------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------------
def parse_scenario_name(tif_path: Path) -> dict[str, str | float | None]:
    """
    Parse filenames like:
        T10x1.00_FDRP.tif
        T100x1.30_RSRP.tif
        T1000x1.00_URP.tif

    Returns base return period, rainfall factor, temporal pattern, and scenario name.
    """
    scenario = tif_path.stem

    match = re.match(
        r"^(T\d+)x([0-9]+(?:\.[0-9]+)?)_([A-Za-z0-9]+)$",
        scenario,
    )

    if match is None:
        return {
            "scenario": scenario,
            "return_period": None,
            "rainfall_factor": None,
            "temporal_pattern": None,
        }

    return_period, factor, pattern = match.groups()

    return {
        "scenario": scenario,
        "return_period": return_period,
        "rainfall_factor": float(factor),
        "temporal_pattern": pattern,
    }


def compute_volume_from_raster(tif_path: Path) -> dict[str, float | int | str | None]:
    """
    Compute total flood volume from one raster.
    """
    with rasterio.open(tif_path) as src:
        # Read as masked array so NoData cells are masked automatically.
        data = src.read(1, masked=True)

        nodata = src.nodata
        crs = src.crs.to_string() if src.crs is not None else None

        # Use actual raster transform as a check, but keep the requested 4 m² area.
        pixel_width = abs(src.transform.a)
        pixel_height = abs(src.transform.e)
        pixel_area_from_raster = pixel_width * pixel_height

    # Convert to float array with NaN for masked values.
    arr = data.astype("float64").filled(np.nan)

    valid = np.isfinite(arr)

    if not INCLUDE_NEGATIVE_VALUES:
        valid &= arr >= 0.0

    valid_depths = arr[valid]

    total_depth_sum_m = float(np.sum(valid_depths))
    total_volume_m3 = total_depth_sum_m * PIXEL_AREA_M2

    flooded_cell_count_gt0 = int(np.count_nonzero(valid_depths > 0.0))
    positive_flooded_area_m2 = flooded_cell_count_gt0 * PIXEL_AREA_M2

    mean_depth_over_positive_cells_m = (
        float(np.mean(valid_depths[valid_depths > 0.0]))
        if flooded_cell_count_gt0 > 0
        else 0.0
    )

    max_depth_m = float(np.max(valid_depths)) if valid_depths.size > 0 else 0.0

    return {
        "folder": tif_path.parent.name,
        "filename": tif_path.name,
        "path": str(tif_path),
        "nodata": nodata,
        "crs": crs,
        "pixel_area_used_m2": PIXEL_AREA_M2,
        "pixel_area_from_raster_m2": pixel_area_from_raster,
        "valid_cell_count": int(valid_depths.size),
        "flooded_cell_count_depth_gt_0": flooded_cell_count_gt0,
        "flooded_area_depth_gt_0_m2": positive_flooded_area_m2,
        "sum_depth_m": total_depth_sum_m,
        "total_volume_m3": total_volume_m3,
        "mean_depth_over_positive_cells_m": mean_depth_over_positive_cells_m,
        "max_depth_m": max_depth_m,
    }


def main() -> None:
    if not BASE_DIR.exists():
        print(f"ERROR: Base directory does not exist:\n{BASE_DIR}")
        sys.exit(1)

    tif_files = sorted(BASE_DIR.glob("*/*.tif"))

    if not tif_files:
        print(f"ERROR: No .tif files found in subfolders of:\n{BASE_DIR}")
        sys.exit(1)

    rows: list[dict[str, object]] = []

    print(f"Found {len(tif_files)} raster files.")
    print("Computing total flooded volumes...")

    for i, tif_path in enumerate(tif_files, start=1):
        print(f"[{i:03d}/{len(tif_files):03d}] {tif_path.name}")

        scenario_info = parse_scenario_name(tif_path)
        volume_info = compute_volume_from_raster(tif_path)

        rows.append({**scenario_info, **volume_info})

    df = pd.DataFrame(rows)

    # Sort in a logical thesis-friendly order when possible.
    return_period_order = {"T10": 10, "T100": 100, "T1000": 1000}
    pattern_order = {
        "FDRP": 1,
        "FSRP": 2,
        "MDRP": 3,
        "MSRP": 4,
        "RDRP": 5,
        "RSRP": 6,
        "URP": 7,
    }

    df["return_period_order"] = df["return_period"].map(return_period_order)
    df["temporal_pattern_order"] = df["temporal_pattern"].map(pattern_order)

    df = df.sort_values(
        by=["return_period_order", "rainfall_factor", "temporal_pattern_order", "scenario", "filename"],
        na_position="last",
    ).drop(columns=["return_period_order", "temporal_pattern_order"])

    df.to_csv(OUTPUT_CSV, index=False)

    print("\nDone.")
    print(f"CSV written to:\n{OUTPUT_CSV}")
    print(f"Number of scenarios processed: {len(df)}")

    if len(df) != 119:
        print(
            "\nWARNING: Expected 119 scenarios based on 17 folders x 7 patterns, "
            f"but found {len(df)} .tif files. Check for missing, duplicate, or extra rasters."
        )

    # Small console summary
    print("\nVolume summary [m³]:")
    print(df["total_volume_m3"].describe().to_string())


if __name__ == "__main__":
    main()
