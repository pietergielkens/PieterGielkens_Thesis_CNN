#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# ============================================================================
# IMPORTANT NOTE

# The CNN workflow used in this thesis was based on an existing implementation by Kabir,
# originally developed for a different modelling context. For the present application,
# the code was extensively revised, restructured, and adapted to the specific
# input data, output format, and modelling objectives of this study.

# ============================================================================

"""
CNN surrogate model for maximum urban flood depth rasters.

Adapted for the Bruges thesis case:
- one rainfall hyetograph (2 h, 5 min interval, 25 timestamps) = one sample
- one maximum flood-depth raster (.tif) = one target
- no timestep shifting / no autoregressive samples
- input rainfall is used as a real sequence for Conv1D: (samples, timesteps, 1)

This version is adapted to TWO separate roots:
1) rainfall CSV root
2) flood raster root

New in this version:
- scenario-dependent minimum/maximum depth filtering
- optional channel mask from a shapefile, rasterized directly to the tif grid
- threshold-removal statistics printed and saved by scenario base (T10/T100/T1000)
"""

# ============================================================================
# 1) IMPORTS
# ============================================================================


from __future__ import annotations

import json
import math
import random
import re
import timeit
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import geopandas as gpd
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio as rio
from rasterio.crs import CRS
from rasterio.features import rasterize
from rasterio.transform import rowcol
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

import tensorflow as tf
# all next packages where previously using tensorflow: from tensorflow.keras.callbacks import ...
from keras.callbacks import EarlyStopping, ModelCheckpoint
from keras.layers import Activation, BatchNormalization, Conv1D, Dense, Dropout, Flatten
from keras.models import Sequential, model_from_json
from keras.optimizers import Adam
from keras.utils import plot_model

# ============================================================================
# 2) USER SETTINGS - EDIT THESE FIRST
# ============================================================================

RAIN_ROOT = Path(r"C:\MasterThesis\MachineLearning\ML_Training_comp_storm")
TIF_ROOT = Path(r"C:\MasterThesis\MachineLearning\ML_Training_prep_raster")
OUTPUT_ROOT = Path(r"C:\MasterThesis\MachineLearning\ML_CNN_outputs")

CHANNEL_MASK_SHP = Path(r"C:\MasterThesis\MachineLearning\Channel_mask.shp")
APPLY_CHANNEL_MASK = True

SUSPICIOUS_POINTS_CSV = Path(r"C:\MasterThesis\MachineLearning\suspicious_scatter_points_T1000.csv")
APPLY_SUSPICIOUS_POINT_MASK = True


MODEL_DIR = OUTPUT_ROOT / "cnn_model_outputs"
PRED_DIR = OUTPUT_ROOT / "cnn_predictions"
FIG_DIR = OUTPUT_ROOT / "cnn_figures"
TABLE_DIR = OUTPUT_ROOT / "cnn_tables"

RAIN_COLUMN = "Rainfall_Intensity"
N_TIMESTEPS = 25
CSV_GLOB = "*.csv"
TIF_GLOB = "*.tif"   # accepts both *_max.tif and plain *.tif

DEPTH_THRESHOLD = 0.10  # m; values smaller than this are removed
#MAX_DEPTH_BY_BASE = {
#    "T10": 1.00,#0.40,
#    "T100": 1.00,#0.80,
#    "T1000": 1.00,
#}
# only wet cells are kept as outputs if USE_WET_CELL_MASK = True
USE_WET_CELL_MASK = True

# Exclude URP because you indicated its peak is too low for useful flooding
EXCLUDE_PATTERNS = set()   # example: {"URP"} if you want to exclude all URP later
EXCLUDE_SCENARIOS = set()  # example: {"T10x1.00", "T100x1.30"}
#EXCLUDE_SAMPLE_IDS = set() # example: {"T10x1.00_URP", "T100x1.20_FDRP"}
EXCLUDE_SAMPLE_IDS = {
    #"T10x1.00_URP",
    #"T10x1.05_URP",
    #"T10x1.10_URP",
    #"T10x1.15_URP",
    #"T10x1.20_URP",
}

PATTERN_ALIASES = {
    "MDFRP": "MDRP",  # in case some files use MDFRP instead of MDRP
}
KNOWN_PATTERNS = {"FSRP", "MSRP", "RSRP", "FDRP", "MDRP", "MDFRP", "RDRP", "URP"}

CSV_NAME_RE = re.compile(
    r"^(T(?:10|100|1000)x[0-9.]+)_(FSRP|MSRP|RSRP|FDRP|MDRP|RDRP|URP)\.csv$",
    re.IGNORECASE,
)

TIF_NAME_RE = re.compile(
    r"^(T(?:10|100|1000)x[0-9.]+)_(FSRP|MSRP|RSRP|FDRP|MDRP|RDRP|URP)(?:_max)?\.tif$",
    re.IGNORECASE,
)

def is_valid_training_csv(csv_path: Path) -> bool:
    return CSV_NAME_RE.match(csv_path.name) is not None

def is_valid_training_tif(tif_path: Path) -> bool:
    return TIF_NAME_RE.match(tif_path.name) is not None

# Manual split by SCENARIO FOLDER.
VAL_SCENARIOS: List[str] = ["T10x1.35", "T100x1.20"]
TEST_SCENARIOS: List[str] = ["T10x1.40", "T100x1.10", "T100x1.25"]
RANDOM_SPLIT_IF_LISTS_EMPTY = False
TEST_SIZE = 0.20
VAL_SIZE = 0.20
RANDOM_SEED = 42

BATCH_SIZE = 4
EPOCHS = 400 #300
LEARNING_RATE = 1e-3
PATIENCE = 100 #30
VALIDATION_MONITOR = "val_loss"
SAVE_MODEL_FIGURE = False


# ============================================================================
# REAL-STORM PREDICTION (CSV ONLY, NO TARGET TIF REQUIRED)
# ============================================================================

PREDICT_EXTRA_REAL_STORMS = True

REAL_STORM_ROOT = Path(r"C:\MasterThesis\MachineLearning\ML_RealStorm_TS")
REAL_STORM_TIF_ROOT = Path(r"C:\MasterThesis\MachineLearning\ML_RealStorm_ICM_rasters")

# keep 1.0 m as a safe default because training data already uses this
#DEFAULT_REAL_STORM_CAP_M = 1.0
DEFAULT_REAL_STORM_CAP_M = None

# Optional: assign a different cap to specific real storms if needed
REAL_STORM_CAPS: Dict[str, float] = {
    # "realstorm_20210704": 0.8,
    # "realstorm_20240818": 1.0,
}

# ============================================================================
# 3) GPU SETUP
# ============================================================================

#check wether TensorFlow sees a GPU - if so, it enables memory growth (on Windows setup, TensorFlow runs on CPU)
gpus = tf.config.experimental.list_physical_devices("GPU")
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        logical_gpus = tf.config.experimental.list_logical_devices("GPU")
        print(len(gpus), "Physical GPUs,", len(logical_gpus), "Logical GPUs")
    except RuntimeError as e:
        print(e)

print("TensorFlow version:", tf.__version__)

# ============================================================================
# 4) HELPERS - small support functions
# ============================================================================

# creates output folders if they do not already exist:
def ensure_dirs() -> None:
    for folder in [MODEL_DIR, PRED_DIR, FIG_DIR, TABLE_DIR]:
        folder.mkdir(parents=True, exist_ok=True)

# recognize scenario folder & extracts the base return period T10, T100, T1000 from it
SCENARIO_RE = re.compile(r"^T\d+(?:\.\d+)?x\d+(?:\.\d+)?$", re.IGNORECASE)
SCENARIO_BASE_RE = re.compile(r"^(T1000|T100|T10)", re.IGNORECASE)

# standardise pattern names in case of typos
def canonical_pattern(value: str) -> str:
    value = value.upper().strip()
    return PATTERN_ALIASES.get(value, value)

# extract the scenario base from a full scenario name: T10x1.20 --> T10
def infer_scenario_base(scenario_id: str) -> str:
    match = SCENARIO_BASE_RE.match(scenario_id)
    if not match:
        raise ValueError(f"Could not infer scenario base (T10/T100/T1000) from '{scenario_id}'")
    return match.group(1).upper()

# look up max allowed flood depth for given scenario (raster filtering)
#def max_depth_cap_for_scenario(scenario_id: str) -> float:
#    base = infer_scenario_base(scenario_id)
#    if base not in MAX_DEPTH_BY_BASE:
#        raise KeyError(f"No maximum depth cap configured for scenario base '{base}'")
#    return float(MAX_DEPTH_BY_BASE[base])

# create a dictionary with counters for how many raster cells were
def empty_filter_stats() -> Dict[str, int]:
    return {
        "total_cells": 0,
        "removed_channel": 0,
        "removed_nonfinite": 0,
        "removed_below_min": 0,
        "removed_above_cap": 0,
        "kept_cells": 0,
    }

# add two statistics dictionaries together, useful when combining filtering counts across many samples
def add_stats(a: Dict[str, int], b: Dict[str, int]) -> Dict[str, int]:
    out = dict(a)
    for k, v in b.items():
        out[k] = int(out.get(k, 0) + int(v))
    return out

# take the pre-sample statistics and aggregate them by scenario base T10, T100, T1000 (what percentage of T10 cells were removed by thresholds, etc.)
def aggregate_stats_by_base(rows: List[Dict[str, int]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    value_cols = [
        "n_samples",
        "total_cells",
        "removed_channel",
        "removed_nonfinite",
        "removed_below_min",
        "removed_above_cap",
        "kept_cells",
    ]
    grouped = df.groupby("scenario_base", as_index=False)[value_cols].sum()
    grouped["pct_removed_channel"] = np.where(grouped["total_cells"] > 0, 100.0 * grouped["removed_channel"] / grouped["total_cells"], 0.0)
    grouped["pct_removed_nonfinite"] = np.where(grouped["total_cells"] > 0, 100.0 * grouped["removed_nonfinite"] / grouped["total_cells"], 0.0)
    grouped["pct_removed_below_min"] = np.where(grouped["total_cells"] > 0, 100.0 * grouped["removed_below_min"] / grouped["total_cells"], 0.0)
    grouped["pct_removed_above_cap"] = np.where(grouped["total_cells"] > 0, 100.0 * grouped["removed_above_cap"] / grouped["total_cells"], 0.0)
    grouped["pct_kept"] = np.where(grouped["total_cells"] > 0, 100.0 * grouped["kept_cells"] / grouped["total_cells"], 0.0)
    return grouped.sort_values("scenario_base").reset_index(drop=True)

# Look upward through the file’s parent folders and find the first folder name that matches a scenario like T10x1.00
def find_scenario_folder(path: Path) -> Optional[str]:
    for parent in [path.parent, *path.parents]:
        name = parent.name
        if SCENARIO_RE.match(name):
            return name
    return None

# search a filename for a known rainfall pattern (FSRP, MSRP, RSRP, ...)
def find_pattern_in_text(text: str) -> Optional[str]:
    tokens = re.split(r"[_\-\s]+", text.upper())
    valid_patterns = {canonical_pattern(p) for p in KNOWN_PATTERNS}
    for token in tokens:
        token = canonical_pattern(token)
        if token in valid_patterns:
            return token
    return None

# extract (T10x1.00_FSRP.csv -> sample_id = T10x1.00_FSRP, scenario_id = T10x1.00, pattern = FSRP)
def infer_sample_id_from_csv(csv_path: Path) -> Tuple[str, str, str]:
    stem = csv_path.stem
    scenario = find_scenario_folder(csv_path)
    if scenario is None:
        raise ValueError(f"Could not infer scenario folder for CSV {csv_path}")

    pattern = find_pattern_in_text(stem)
    if pattern is None:
        raise ValueError(f"Could not infer pattern from CSV name {csv_path.name}")

    return f"{scenario}_{pattern}", scenario, pattern

# extract (T10x1.00_FSRP.tif -> sample_id = T10x1.00_FSRP, scenario_id = T10x1.00, pattern = FSRP)
def infer_sample_id_from_tif(tif_path: Path) -> Tuple[str, str, str]:
    stem = tif_path.stem
    stem = re.sub(r"_max$", "", stem, flags=re.IGNORECASE)

    scenario = find_scenario_folder(tif_path)
    if scenario is None:
        raise ValueError(f"Could not infer scenario folder for tif {tif_path}")

    pattern = find_pattern_in_text(stem)
    if pattern is None:
        raise ValueError(f"Could not infer pattern from tif name {tif_path.name}")

    return f"{scenario}_{pattern}", scenario, pattern

# reed one rainfall CSV and return the rainfall series as a NumPy array of shape (25,1) = (timesteps, 1)
def read_rainfall_csv(csv_path: Path) -> np.ndarray:
    try:
        df = pd.read_csv(csv_path, sep=None, engine="python")
    except Exception as exc:
        raise ValueError(f"Could not read CSV {csv_path}: {exc}") from exc

    df.columns = [str(c).strip() for c in df.columns]
    if RAIN_COLUMN not in df.columns:
        raise ValueError(
            f"Column '{RAIN_COLUMN}' not found in {csv_path}. Columns found: {list(df.columns)}"
        )

    series = pd.to_numeric(df[RAIN_COLUMN], errors="coerce").to_numpy(dtype=np.float32)
    if np.isnan(series).any():
        raise ValueError(f"NaN values found in rainfall column in {csv_path}")

    if len(series) != N_TIMESTEPS:
        raise ValueError(
            f"{csv_path} contains {len(series)} rainfall values, but N_TIMESTEPS={N_TIMESTEPS}."
        )

    return series.reshape(N_TIMESTEPS, 1)

# ============================================================================
# 5) CHANNEL MASK AND RASTER FILTERING
# ============================================================================

# read channel shapefile and convert it into raster mask on same grid as flood tif files
def build_channel_mask(shp_path: Path, ref_profile: dict) -> np.ndarray:
    if not shp_path.exists():
        raise FileNotFoundError(f"Channel mask shapefile not found: {shp_path}")

    gdf = gpd.read_file(shp_path)
    if gdf.empty:
        raise ValueError(f"Channel mask shapefile contains no features: {shp_path}")

    raster_crs = ref_profile.get("crs")
    if gdf.crs is None:
        raise ValueError("Channel mask shapefile has no CRS. Define the CRS first.")

    if raster_crs is not None and gdf.crs != raster_crs:
        gdf = gdf.to_crs(raster_crs)

    shapes = [(geom, 1) for geom in gdf.geometry if geom is not None and not geom.is_empty]
    if not shapes:
        raise ValueError(f"No valid geometries found in channel mask shapefile: {shp_path}")

    mask = rasterize(
        shapes=shapes,
        out_shape=(ref_profile["height"], ref_profile["width"]),
        transform=ref_profile["transform"],
        fill=0,
        all_touched=False,
        dtype="uint8",
    ).astype(bool)
    return mask


# Build a raster mask from suspicious validation points.
# The CSV must contain projected x/y coordinates in the same CRS as the flood rasters.
# These cells are excluded from all training, validation, testing, and prediction rasters.
def build_suspicious_point_mask(csv_path: Path, ref_profile: dict) -> np.ndarray:
    if not csv_path.exists():
        raise FileNotFoundError(f"Suspicious-points CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    required_cols = {"x", "y", "icm_depth_m", "jflow_depth_m"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Suspicious-points CSV is missing columns: {sorted(missing_cols)}. "
            f"Available columns: {list(df.columns)}"
        )

    mask = np.zeros((ref_profile["height"], ref_profile["width"]), dtype=bool)

    rows, cols = rowcol(
        ref_profile["transform"],
        df["x"].to_numpy(dtype=float),
        df["y"].to_numpy(dtype=float),
    )

    n_outside = 0
    for r, c in zip(rows, cols):
        if 0 <= r < ref_profile["height"] and 0 <= c < ref_profile["width"]:
            mask[int(r), int(c)] = True
        else:
            n_outside += 1

    if n_outside > 0:
        print(f"Warning: {n_outside} suspicious points fall outside the raster extent.")

    print(
        f"Suspicious-point mask active. "
        f"Masked pixels: {int(mask.sum())} / {mask.size} "
        f"from {len(df)} CSV points."
    )

    return mask

#apply all raster filtering rules to one flood-depth array: remove cells inside channel mask, non-finite (NaN,inf), below min depth threshold
#No scenario-dependent maximum depth threshold is applied.
#The depth_cap argument is retained only for backward compatibility and is ignored.
def filter_depth_array(
    arr: np.ndarray,
    scenario_id: Optional[str] = None,
    channel_mask: Optional[np.ndarray] = None,
    depth_cap: Optional[float] = None,
) -> Tuple[np.ndarray, Dict[str, int]]:
    #if depth_cap is None:
    #    if scenario_id is None:
    #        raise ValueError("Provide either scenario_id or depth_cap.")
    #    depth_cap = max_depth_cap_for_scenario(scenario_id)

    #cap = float(depth_cap)
    out = arr.astype(np.float32, copy=True)

    if channel_mask is not None and channel_mask.shape != out.shape:
        raise ValueError(f"Channel mask shape {channel_mask.shape} does not match raster shape {out.shape}")

    stats = empty_filter_stats()
    stats["total_cells"] = int(out.size)

    removed = np.zeros(out.shape, dtype=bool)

    if channel_mask is not None:
        ch = channel_mask.astype(bool)
        stats["removed_channel"] = int(ch.sum())
        removed |= ch

    nonfinite = ~np.isfinite(out)
    stats["removed_nonfinite"] = int((nonfinite & ~removed).sum())
    removed |= nonfinite

    below_min = (out < DEPTH_THRESHOLD) & ~removed
    stats["removed_below_min"] = int(below_min.sum())
    removed |= below_min

    #above_cap = (out > cap) & ~removed
    #stats["removed_above_cap"] = int(above_cap.sum())
    #removed |= above_cap

    out[removed] = 0.0
    stats["kept_cells"] = int((~removed).sum())
    return out, stats

# read one tif raster and apply depth filtering
def read_flood_tif(
    tif_path: Path,
    scenario_id: Optional[str] = None,
    channel_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, dict, Dict[str, int]]:
    if scenario_id is None:
        scenario_id = find_scenario_folder(tif_path)
    with rio.open(tif_path) as src:
        arr = src.read(1).astype(np.float32)
        profile = src.profile.copy()

    arr, stats = filter_depth_array(arr, scenario_id, channel_mask=channel_mask)
    return arr, profile, stats

# ============================================================================
# 6) DATASET CONSTRUCTION
# ============================================================================

# build table that pairs one rainfall CSV with one flood tif
def build_sample_table(rain_root: Path, tif_root: Path) -> pd.DataFrame:
    csv_files = sorted(rain_root.rglob(CSV_GLOB))
    tif_files = sorted(tif_root.rglob(TIF_GLOB))

    if not csv_files:
        raise FileNotFoundError(f"No CSV files found under {rain_root}")
    if not tif_files:
        raise FileNotFoundError(f"No tif files found under {tif_root}")

    row_map: Dict[str, dict] = {}

    # --- Rainfall CSVs ---
    for csv_path in csv_files:
        if not is_valid_training_csv(csv_path):
            print(f"Skipping CSV with non-training name: {csv_path}")
            continue

        try:
            sample_id, scenario_id, pattern = infer_sample_id_from_csv(csv_path)
        except ValueError:
            print(f"Skipping CSV without recognized pattern: {csv_path}")
            continue

        if csv_path.parent.name != scenario_id:
            print(f"Skipping CSV in wrong scenario folder: {csv_path}")
            continue

        row_map[sample_id] = {
            "sample_id": sample_id,
            "scenario_id": scenario_id,
            "pattern": pattern,
            "rain_csv": str(csv_path),
            "flood_tif": None,
        }

    # --- Flood rasters ---
    for tif_path in tif_files:
        if not is_valid_training_tif(tif_path):
            print(f"Skipping tif with non-training name: {tif_path}")
            continue

        try:
            sample_id, scenario_id, pattern = infer_sample_id_from_tif(tif_path)
        except ValueError:
            print(f"Skipping tif without recognized pattern: {tif_path}")
            continue

        if tif_path.parent.name != scenario_id:
            print(f"Skipping tif in wrong scenario folder: {tif_path}")
            continue

        if sample_id in row_map:
            row_map[sample_id]["flood_tif"] = str(tif_path)
        else:
            row_map[sample_id] = {
                "sample_id": sample_id,
                "scenario_id": scenario_id,
                "pattern": pattern,
                "rain_csv": None,
                "flood_tif": str(tif_path),
            }

    df = pd.DataFrame(list(row_map.values()))
    df = df.sort_values(["scenario_id", "pattern"]).reset_index(drop=True)

    if EXCLUDE_PATTERNS:
        df = df[~df["pattern"].isin({canonical_pattern(p) for p in EXCLUDE_PATTERNS})].copy()

    if EXCLUDE_SCENARIOS:
        df = df[~df["scenario_id"].isin(EXCLUDE_SCENARIOS)].copy()

    if EXCLUDE_SAMPLE_IDS:
        df = df[~df["sample_id"].isin(EXCLUDE_SAMPLE_IDS)].copy()

    df = df.reset_index(drop=True)

    missing_csv = df[df["rain_csv"].isna()]
    missing_tif = df[df["flood_tif"].isna()]

    if not missing_csv.empty:
        raise FileNotFoundError(
            "Some tif files have no matching rainfall CSV. Missing rainfall for sample_ids:\n"
            + "\n".join(missing_csv["sample_id"].tolist())
        )

    if not missing_tif.empty:
        raise FileNotFoundError(
            "Some rainfall CSVs have no matching tif. Missing tif for sample_ids:\n"
            + "\n".join(missing_tif["sample_id"].tolist())
        )

    df.to_csv(TABLE_DIR / "paired_samples.csv", index=False)
    print(f"Paired {len(df)} samples.")
    print(df[["sample_id", "scenario_id", "pattern"]])
    return df

# assign each sample to "train", "val" and "test"
def assign_splits(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    scenario_ids = sorted(df["scenario_id"].unique().tolist())

    if VAL_SCENARIOS or TEST_SCENARIOS:
        val_set = set(VAL_SCENARIOS)
        test_set = set(TEST_SCENARIOS)
        overlap = val_set.intersection(test_set)
        if overlap:
            raise ValueError(f"Overlap between VAL_SCENARIOS and TEST_SCENARIOS: {sorted(overlap)}")

        unknown = (val_set | test_set) - set(scenario_ids)
        if unknown:
            raise ValueError(f"These split scenario IDs were not found in the data: {sorted(unknown)}")

        def split_of_scenario(s: str) -> str:
            if s in test_set:
                return "test"
            if s in val_set:
                return "val"
            return "train"

        df["split"] = df["scenario_id"].map(split_of_scenario)

    elif RANDOM_SPLIT_IF_LISTS_EMPTY:
        scenario_ids_copy = scenario_ids[:]
        random.Random(RANDOM_SEED).shuffle(scenario_ids_copy)

        n_scenarios = len(scenario_ids_copy)
        n_test = max(1, int(round(n_scenarios * TEST_SIZE))) if n_scenarios >= 3 else 1
        remaining = [s for s in scenario_ids_copy if s not in scenario_ids_copy[:n_test]]
        n_val = max(1, int(round(len(remaining) * VAL_SIZE))) if len(remaining) >= 2 else 1

        test_set = set(scenario_ids_copy[:n_test])
        val_set = set(remaining[:n_val])

        def split_of_scenario(s: str) -> str:
            if s in test_set:
                return "test"
            if s in val_set:
                return "val"
            return "train"

        df["split"] = df["scenario_id"].map(split_of_scenario)
    else:
        raise ValueError("No split strategy defined.")

    counts = df.groupby("split")["sample_id"].count().to_dict()
    print("Split counts:", counts)
    df.to_csv(TABLE_DIR / "paired_samples_with_splits.csv", index=False)
    return df


def crs_equivalent(crs_a, crs_b) -> bool:
    if crs_a is None or crs_b is None:
        return crs_a == crs_b

    a = CRS.from_user_input(crs_a)
    b = CRS.from_user_input(crs_b)

    # First try direct rasterio equality
    if a == b:
        return True

    # Then try EPSG codes if available
    a_epsg = a.to_epsg()
    b_epsg = b.to_epsg()
    if a_epsg is not None and b_epsg is not None:
        return a_epsg == b_epsg

    # Fallback to WKT equality after normalization
    return a.to_wkt() == b.to_wkt()

# check taht all rasters have the same height, width, transform, CRS
def validate_raster_consistency(tif_paths: Iterable[str]) -> None:
    ref_shape = None
    ref_transform = None
    ref_crs = None
    for tif in tif_paths:
        with rio.open(tif) as src:
            shape = (src.height, src.width)
            transform = src.transform
            crs = src.crs
        if ref_shape is None:
            ref_shape = shape
            ref_transform = transform
            ref_crs = crs
        else:
            if shape != ref_shape:
                raise ValueError(f"Raster shape mismatch: {tif} has {shape}, expected {ref_shape}")
            if transform != ref_transform:
                raise ValueError(f"Raster extent/resolution mismatch: {tif}")
            if not crs_equivalent(crs, ref_crs):
                raise ValueError(f"Raster CRS mismatch: {tif} has {crs}, expected {ref_crs}")
            #if crs != ref_crs:
            #    raise ValueError(f"Raster CRS mismatch: {tif} has {crs}, expected {ref_crs}")

# create a mask of all cells that are wet in AT LEAST ONE TRAINING RASTER = dimensionality reduction step
def build_wet_mask(train_df: pd.DataFrame, channel_mask: Optional[np.ndarray]) -> np.ndarray:
    union_mask = None
    for _, row in train_df.iterrows():
        arr, _, _ = read_flood_tif(Path(row["flood_tif"]), scenario_id=row["scenario_id"], channel_mask=channel_mask)
        wet = arr > DEPTH_THRESHOLD
        if union_mask is None:
            union_mask = wet
        else:
            union_mask |= wet
    if union_mask is None:
        raise ValueError("Could not build wet-cell mask; no training tif files found.")
    return union_mask.flatten()

#save detailed stats per sample and summary stats by scenario base (how much data is removed by channel mask, min/max threshold)
def save_threshold_stats(stats_rows: List[Dict[str, int]]) -> None:
    if not stats_rows:
        return

    detail_df = pd.DataFrame(stats_rows)
    detail_path = TABLE_DIR / "threshold_filter_stats_by_sample.csv"
    detail_df.to_csv(detail_path, index=False)

    summary_df = aggregate_stats_by_base(stats_rows)
    summary_path = TABLE_DIR / "threshold_filter_stats_by_scenario_base.csv"
    summary_df.to_csv(summary_path, index=False)

    print("\nThreshold / channel-mask removal summary by scenario base")
    print(summary_df.to_string(index=False))
    print(f"\nSaved detailed threshold stats to: {detail_path}")
    print(f"Saved summary threshold stats to: {summary_path}")

#collect CSV-only real storms
def build_real_storm_prediction_table(real_root: Path) -> pd.DataFrame:
    columns = ["sample_id", "rain_csv", "depth_cap_m"]

    if not PREDICT_EXTRA_REAL_STORMS:
        return pd.DataFrame(columns=columns)

    if not real_root.exists():
        print(f"Real-storm prediction folder not found: {real_root}")
        return pd.DataFrame(columns=columns)

    csv_files = sorted(real_root.rglob("*.csv"))
    if not csv_files:
        print(f"No real-storm CSV files found under: {real_root}")
        return pd.DataFrame(columns=columns)

    rows = []
    for csv_path in csv_files:
        sample_id = csv_path.stem
        depth_cap_m = REAL_STORM_CAPS.get(sample_id, DEFAULT_REAL_STORM_CAP_M)

        rows.append({
            "sample_id": sample_id,
            "rain_csv": str(csv_path),
            #"depth_cap_m": float(depth_cap_m),
            "depth_cap_m": depth_cap_m,
        })

    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(TABLE_DIR / "real_storm_prediction_inputs.csv", index=False)

    print(f"Found {len(df)} real-storm CSV files for extra prediction.")
    print(df)

    return df

#prepare extra real rainfall inputs
def prepare_real_storm_inputs(
    pred_df: pd.DataFrame,
    scaler: StandardScaler,
) -> Tuple[np.ndarray, List[str], List[float]]:
    if pred_df.empty:
        return np.empty((0, N_TIMESTEPS, 1), dtype=np.float32), [], []

    x_list = []
    sample_ids = []
    depth_caps = []

    for _, row in pred_df.iterrows():
        rain = read_rainfall_csv(Path(row["rain_csv"]))
        x_list.append(rain)
        sample_ids.append(row["sample_id"])
        depth_caps.append(float(row["depth_cap_m"]))

    X = np.stack(x_list, axis=0).astype(np.float32)
    X_scaled = scaler.transform(X.reshape(X.shape[0], -1)).reshape(X.shape)

    return X_scaled, sample_ids, depth_caps

# ============================================================================
# 7) MAIN DATA PREPARATION FUNCTION (important preprocessing function)
# ============================================================================

# build final train/val/test input and target arrays
# 1. split the DataFrame
# 2. validate raster consistency
# 3. read one reference raster
# 4. build channel mask
# 5. build wet-cell mask
# 6. nested function load_split(split_df, split_name)
# 7. load train/val/test
# 8. save threshold stats
# 9. standardize rainfall inputs
# 10 save metadata
# 11. return everything

def prepare_data(df: pd.DataFrame):
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    if train_df.empty:
        raise ValueError("Training split is empty.")
    if val_df.empty:
        raise ValueError("Validation split is empty.")
    if test_df.empty:
        raise ValueError("Test split is empty.")

    validate_raster_consistency(df["flood_tif"].tolist())

    ref_arr, ref_profile, ref_stats = read_flood_tif(Path(train_df.loc[0, "flood_tif"]), scenario_id=train_df.loc[0, "scenario_id"], channel_mask=None)
    raster_shape = ref_arr.shape

    channel_mask = None

    if APPLY_CHANNEL_MASK:
        channel_mask = build_channel_mask(CHANNEL_MASK_SHP, ref_profile)
        np.save(MODEL_DIR / "channel_mask_only.npy", channel_mask.astype(bool))
        print(f"Channel mask active. Masked pixels: {int(channel_mask.sum())} / {channel_mask.size}")
    else:
        print("Channel mask inactive.")

    if APPLY_SUSPICIOUS_POINT_MASK:
        suspicious_point_mask = build_suspicious_point_mask(SUSPICIOUS_POINTS_CSV, ref_profile)
        np.save(MODEL_DIR / "suspicious_point_mask.npy", suspicious_point_mask.astype(bool))

        if channel_mask is None:
            channel_mask = suspicious_point_mask
        else:
            channel_mask = channel_mask | suspicious_point_mask

        np.save(MODEL_DIR / "combined_exclusion_mask.npy", channel_mask.astype(bool))
        print(
            f"Combined exclusion mask active. "
            f"Masked pixels: {int(channel_mask.sum())} / {channel_mask.size}"
        )
    else:
        print("Suspicious-point mask inactive.")

    threshold_stats_rows: List[Dict[str, int]] = []

    if USE_WET_CELL_MASK:
        wet_mask = build_wet_mask(train_df, channel_mask)
        if wet_mask.sum() == 0:
            raise ValueError("Wet-cell mask contains zero cells. Lower DEPTH_THRESHOLD or inspect the training rasters.")
    else:
        wet_mask = np.ones(ref_arr.size, dtype=bool)

    def load_split(split_df: pd.DataFrame, split_name: str):
        x_list, y_list, sample_ids, scenario_ids = [], [], [], []
        split_stats_rows = []
        for _, row in split_df.iterrows():
            rain = read_rainfall_csv(Path(row["rain_csv"]))
            arr, _, stats = read_flood_tif(Path(row["flood_tif"]), scenario_id=row["scenario_id"], channel_mask=channel_mask)
            if arr.shape != raster_shape:
                raise ValueError(f"Raster shape mismatch for {row['flood_tif']}: {arr.shape} != {raster_shape}")
            x_list.append(rain)
            y_list.append(arr.flatten()[wet_mask])
            sample_ids.append(row["sample_id"])
            scenario_ids.append(row["scenario_id"])

            split_stats_rows.append({
                "sample_id": row["sample_id"],
                "scenario_id": row["scenario_id"],
                "scenario_base": infer_scenario_base(row["scenario_id"]),
                "split": split_name,
                "n_samples": 1,
                **stats,
            })

        X = np.stack(x_list, axis=0).astype(np.float32)
        Y = np.stack(y_list, axis=0).astype(np.float32)
        return X, Y, sample_ids, scenario_ids, split_stats_rows

    X_train, Y_train, train_ids, train_scenarios, train_stats = load_split(train_df, "train")
    X_val, Y_val, val_ids, val_scenarios, val_stats = load_split(val_df, "val")
    X_test, Y_test, test_ids, test_scenarios, test_stats = load_split(test_df, "test")
    threshold_stats_rows.extend(train_stats + val_stats + test_stats)
    save_threshold_stats(threshold_stats_rows)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.reshape(X_train.shape[0], -1)).reshape(X_train.shape)
    X_val_scaled = scaler.transform(X_val.reshape(X_val.shape[0], -1)).reshape(X_val.shape)
    X_test_scaled = scaler.transform(X_test.reshape(X_test.shape[0], -1)).reshape(X_test.shape)

    joblib.dump(scaler, MODEL_DIR / "rainfall_scaler.joblib")
    np.save(MODEL_DIR / "wet_mask.npy", wet_mask.astype(bool))

    with open(MODEL_DIR / "data_meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "raster_shape": list(raster_shape),
                "outputs": int(wet_mask.sum()),
                "depth_threshold_min_m": DEPTH_THRESHOLD,
                #"max_depth_by_base_m": MAX_DEPTH_BY_BASE,
                "channel_mask_shp": str(CHANNEL_MASK_SHP) if APPLY_CHANNEL_MASK else None,
                "apply_channel_mask": APPLY_CHANNEL_MASK,
                "suspicious_points_csv": str(SUSPICIOUS_POINTS_CSV) if APPLY_SUSPICIOUS_POINT_MASK else None,
                "apply_suspicious_point_mask": APPLY_SUSPICIOUS_POINT_MASK,
                "combined_exclusion_mask_pixels": int(channel_mask.sum()) if channel_mask is not None else 0,
                "train_ids": train_ids,
                "val_ids": val_ids,
                "test_ids": test_ids,
            },
            f,
            indent=2,
        )

    print("X_train:", X_train_scaled.shape)
    print("X_val:", X_val_scaled.shape)
    print("X_test:", X_test_scaled.shape)
    print("Y_train:", Y_train.shape)
    print("Y_val:", Y_val.shape)
    print("Y_test:", Y_test.shape)
    print(f"Wet cells used as outputs: {int(wet_mask.sum())} / {ref_arr.size}")
    #print(f"Depth filter: keep only {DEPTH_THRESHOLD:.2f} m <= depth <= scenario-specific cap")
    #print(f"Scenario caps: {MAX_DEPTH_BY_BASE}")
    print(f"Depth filter: keep only depths >= {DEPTH_THRESHOLD:.2f} m")
    print("No scenario-dependent maximum depth cap is applied.")


    return (
        X_train_scaled,
        Y_train,
        X_val_scaled,
        Y_val,
        X_test_scaled,
        Y_test,
        scaler,
        wet_mask,
        channel_mask,
        raster_shape,
        ref_profile,
        train_ids,
        val_ids,
        test_ids,
        train_scenarios,
        val_scenarios,
        test_scenarios,
    )

# ============================================================================
# 8) CNN MODEL
# ============================================================================

# construct CNN architecture
# Layer1 = Conv1D(16, kernel_size=3, padding="same")
# looks at short rainfall neighborhoods of 3 timesteps, learns local temporal patterns (sharp rise, peak cluster, double-peak structure)

# Layer2 = BatchNormalization() , Activation("relu")
# batch norm stabilizes the activations, relu adds nonlinearity

# Layer3 = Conv1D(32, kernel_size=3, padding="same")
# learns more complex  temporal featrues from the first convolution output

# Layer4 = BatchNormalization() , Activation("relu")
# batch norm stabilizes the activations, relu adds nonlinearity

# Layer5 = Flatten()
# converts the sequence representation into one long feature vector

# Layer6 = Dense(128, activation="relu"), Dropout(0.20)
# a fully connected layer that combines learned rainfall features. Dropout randomly switches off 20% of nodes during training to reduce overfitting

# Layer7 = Dense(128, activation="relu"), Dropout(0.20)
# another dense block for higher-level mapping

# output layer = Dense(outputs, activation="linear") -> predict one flood depth value per retained output cell. continuous regression

# optimizer = Adam
# loss =Mean Squared Error

def build_cnn_model(steps: int, features: int, outputs: int) -> Sequential:
    model = Sequential()
    model.add(Conv1D(16, kernel_size=3, padding="same", input_shape=(steps, features)))
    model.add(BatchNormalization())
    model.add(Activation("relu"))

    model.add(Conv1D(32, kernel_size=3, padding="same"))
    model.add(BatchNormalization())
    model.add(Activation("relu"))

    model.add(Flatten())
    model.add(Dense(64, activation="relu"))
    model.add(Dropout(0.20))
    model.add(Dense(128, activation="relu"))
    model.add(Dropout(0.20))
    model.add(Dense(outputs, activation="linear"))

    optimizer = Adam(learning_rate=LEARNING_RATE)
    model.compile(loss="mse", metrics=["mse"], optimizer=optimizer)
    return model

# build the CNN and train it
# EarlyStopping: stops training if validation loss stops improving
# ModelCheckpoint: saves the best model during training
# model.fit(): actual learning step
def train_model(X_train, Y_train, X_val, Y_val, outputs: int) -> Sequential:
    print("Running the CNN model...")
    steps = X_train.shape[1]
    features = X_train.shape[2]

    model = build_cnn_model(steps, features, outputs)
    print(model.summary())

    if SAVE_MODEL_FIGURE:
        try:
            plot_model(model, to_file=str(FIG_DIR / "cnn_architecture.png"), dpi=300, show_shapes=True)
        except Exception as exc:
            print(f"Could not save model figure: {exc}")

    callbacks = [
        EarlyStopping(
            monitor=VALIDATION_MONITOR,
            min_delta=1e-5,
            patience=PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=str(MODEL_DIR / "best_model.keras"),
            monitor=VALIDATION_MONITOR,
            save_best_only=True,
            verbose=1,
        ),
    ]

    start = timeit.default_timer()
    history = model.fit(
        X_train,
        Y_train,
        validation_data=(X_val, Y_val),
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
        epochs=EPOCHS,
        shuffle=True,
    )
    stop = timeit.default_timer()
    print("Training time (s):", stop - start)

    plt.figure(figsize=(7, 5))
    plt.plot(history.history["loss"], label="train")
    plt.plot(history.history["val_loss"], label="val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "training_history.png", dpi=300)
    plt.close()

    return model

# ============================================================================
# 9) SAVE / LOAD
# ============================================================================

# save model weights & model architecture as JSON
def save_model(model: Sequential, name: Path) -> None:
    name.parent.mkdir(parents=True, exist_ok=True)
    model.save_weights(str(name) + ".weights.h5")
    with open(str(name) + ".json", "w", encoding="utf-8") as f:
        f.write(model.to_json())

# reads the saved JSON architecture and weights back into a Keras model, then recompiles it.
def load_saved_model(name: Path) -> Sequential:
    with open(str(name) + ".json", "r", encoding="utf-8") as f:
        model = model_from_json(f.read())
    model.load_weights(str(name) + ".weights.h5")
    optimizer = Adam(learning_rate=LEARNING_RATE)
    model.compile(loss="mse", metrics=["mse"], optimizer=optimizer)
    return model

# ============================================================================
# 10) PREDICTION / EXPORT
# ============================================================================

# convert CNN output vector back into a full 2D raster
def rebuild_full_raster(
    pred_vector: np.ndarray,
    wet_mask: np.ndarray,
    raster_shape: Tuple[int, int],
    scenario_id: Optional[str] = None,
    channel_mask: Optional[np.ndarray] = None,
    depth_cap: Optional[float] = None,
) -> np.ndarray:
    full = np.zeros(raster_shape[0] * raster_shape[1], dtype=np.float32)
    full[wet_mask] = pred_vector.astype(np.float32)
    full = full.reshape(raster_shape)
    full, _ = filter_depth_array(
        full,
        scenario_id=scenario_id,
        channel_mask=channel_mask,
        depth_cap=depth_cap,
    )
    return full

# write a NumPy array to a tif file using the reference raster profile, ensure raster have the same georeferencing, pixel size, CRS)
def write_raster(out_path: Path, array: np.ndarray, ref_profile: dict) -> None:
    profile = ref_profile.copy()
    profile.update(dtype="float32", count=1, compress="lzw")
    with rio.open(out_path, "w", **profile) as dst:
        dst.write(array.astype(np.float32), 1)

# helper function to calculate bias
def calculate_bias(y_true, y_pred):
    """
    Mean bias:
    Bias = 1/N * sum(P_i - O_i)
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    return np.mean(y_pred - y_true)

# helper function to calculate percentage bias
def calculate_pbias_percent(y_true, y_pred):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    denominator = np.sum(y_true)

    if denominator == 0:
        return np.nan

    return 100 * np.sum(y_pred - y_true) / denominator

# calculate the binary flood val metrics based on full raster
def calculate_binary_metrics(y_true_raster, y_pred_raster, flood_threshold, pixel_area_ha):
    y_true = np.asarray(y_true_raster).ravel()
    y_pred = np.asarray(y_pred_raster).ravel()

    valid_mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[valid_mask]
    y_pred = y_pred[valid_mask]

    observed_flood = y_true >= flood_threshold
    predicted_flood = y_pred >= flood_threshold

    tp = np.sum(predicted_flood & observed_flood)
    fp = np.sum(predicted_flood & ~observed_flood)
    fn = np.sum(~predicted_flood & observed_flood)
    tn = np.sum(~predicted_flood & ~observed_flood)

    precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    recall = tp / (tp + fn) if (tp + fn) > 0 else np.nan

    f1_score = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else np.nan
    )

    csi = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else np.nan

    area_pred_ha = np.sum(predicted_flood) * pixel_area_ha
    area_obs_ha = np.sum(observed_flood) * pixel_area_ha

    extent_bias = area_pred_ha / area_obs_ha if area_obs_ha > 0 else np.nan
    area_diff_ha = area_pred_ha - area_obs_ha

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "csi": csi,
        "area_pred_ha": area_pred_ha,
        "area_obs_ha": area_obs_ha,
        "extent_bias": extent_bias,
        "area_diff_ha": area_diff_ha,
    }

# run the trained model on one split and export predicted raster, pre-sample RMSE and MAE
def evaluate_and_export(
    model: Sequential,
    X: np.ndarray,
    Y_true: np.ndarray,
    sample_ids: List[str],
    scenario_ids: List[str],
    wet_mask: np.ndarray,
    channel_mask: Optional[np.ndarray],
    raster_shape: Tuple[int, int],
    ref_profile: dict,
    split_name: str,
) -> pd.DataFrame:
    pred_dir = PRED_DIR / split_name
    pred_dir.mkdir(parents=True, exist_ok=True)

    pixel_width_m = abs(ref_profile["transform"][0])
    pixel_height_m = abs(ref_profile["transform"][4])
    pixel_area_ha = (pixel_width_m * pixel_height_m) / 10000

    inference_start_time = time.perf_counter()
    Y_pred = model.predict(X, verbose=0)
    inference_end_time = time.perf_counter()

    inference_time_s = inference_end_time - inference_start_time

    print(f"\nPure CNN prediction time for {split_name} set (s): {inference_time_s:.3f}")
    print(f"Average pure CNN prediction time per {split_name} sample (s): {inference_time_s / len(X):.6f}")

    runtime_row = {
        "split": split_name,
        "n_samples": len(X),
        "pure_prediction_time_s": inference_time_s,
        "pure_prediction_time_per_sample_s": inference_time_s / len(X),
    }

    rows = []
    for i, sample_id in enumerate(sample_ids):
        scenario_id = scenario_ids[i]
        y_pred = model.predict(X[i : i + 1], verbose=0)[0].astype(np.float32)
        y_pred[(y_pred < DEPTH_THRESHOLD) | (~np.isfinite(y_pred))] = 0.0
        y_true = Y_true[i]

        rmse = math.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        bias = calculate_bias(y_true, y_pred)
        pbias = calculate_pbias_percent(y_true, y_pred)

        pred_raster = rebuild_full_raster(y_pred, wet_mask, raster_shape, scenario_id=scenario_id, channel_mask=channel_mask)
        true_raster = rebuild_full_raster(
            y_true,
            wet_mask,
            raster_shape,
            scenario_id=scenario_id,
            channel_mask=channel_mask
        )

        binary_metrics = calculate_binary_metrics(
            y_true_raster=true_raster,
            y_pred_raster=pred_raster,
            flood_threshold=DEPTH_THRESHOLD,
            pixel_area_ha=pixel_area_ha
        )
        write_raster(pred_dir / f"{sample_id}_pred_max.tif", pred_raster, ref_profile)

        rows.append({
            "sample_id": sample_id,
            "scenario_id": scenario_id,
            "split": split_name,

            # Continuous metrics
            "rmse": rmse,
            "mae": mae,
            "bias": bias,
            "pbias":pbias,

            # Binary metrics
            "precision": binary_metrics["precision"],
            "recall": binary_metrics["recall"],
            "f1_score": binary_metrics["f1_score"],
            "csi": binary_metrics["csi"],

            # Flood extent metrics
            "area_pred_ha": binary_metrics["area_pred_ha"],
            "area_obs_ha": binary_metrics["area_obs_ha"],
            "extent_bias": binary_metrics["extent_bias"],
            "area_diff_ha": binary_metrics["area_diff_ha"],

            # Confusion matrix counts
            "tp": binary_metrics["tp"],
            "fp": binary_metrics["fp"],
            "fn": binary_metrics["fn"],
            "tn": binary_metrics["tn"],
        })

    df = pd.DataFrame(rows)
    df.to_csv(TABLE_DIR / f"metrics_{split_name}.csv", index=False)
    print(f"Saved predictions and metrics for split '{split_name}'")
    print(df)
    runtime_df = pd.DataFrame([runtime_row])
    runtime_df.to_csv(TABLE_DIR / f"{split_name}_runtime.csv", index=False)
    return df

#calculate continuous metric for historic storms
def calculate_continuous_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    valid = np.isfinite(y_true) & np.isfinite(y_pred)

    if valid.sum() == 0:
        return {
            "rmse": np.nan,
            "mae": np.nan,
            "bias": np.nan,
            "pbias": np.nan,
        }

    yt = y_true[valid]
    yp = y_pred[valid]

    rmse = math.sqrt(mean_squared_error(yt, yp))
    mae = mean_absolute_error(yt, yp)
    bias = float(np.mean(yp - yt))
    pbias = (
        100.0 * float(np.sum(yp - yt)) / float(np.sum(yt))
        if np.sum(yt) != 0
        else np.nan
    )

    return {
        "rmse": rmse,
        "mae": mae,
        "bias": bias,
        "pbias": pbias,
    }

#calculate binary metric for historic storms
def calculate_binary_metrics_real_storm(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float = DEPTH_THRESHOLD,
) -> Dict[str, float]:
    true_flood = y_true >= threshold
    pred_flood = y_pred >= threshold

    tp = int(np.logical_and(true_flood, pred_flood).sum())
    fp = int(np.logical_and(~true_flood, pred_flood).sum())
    fn = int(np.logical_and(true_flood, ~pred_flood).sum())
    tn = int(np.logical_and(~true_flood, ~pred_flood).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    recall = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    f1 = (
        2 * precision * recall / (precision + recall)
        if np.isfinite(precision) and np.isfinite(recall) and (precision + recall) > 0
        else np.nan
    )
    csi = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else np.nan

    extent_bias = pred_flood.sum() / true_flood.sum() if true_flood.sum() > 0 else np.nan

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "csi": csi,
        "extent_bias": extent_bias,
        "true_flooded_cells": int(true_flood.sum()),
        "pred_flooded_cells": int(pred_flood.sum()),
    }

#find historic target rasters and match
def find_real_storm_target_tif(sample_id: str, tif_root: Path) -> Optional[Path]:
    if not tif_root.exists():
        return None

    match = re.search(r"(\d{8})", sample_id)
    if not match:
        print(f"Could not extract YYYYMMDD date from real-storm sample_id: {sample_id}")
        return None

    date_str = match.group(1)

    candidates = [
        tif_root / f"Raster_hist_{date_str}.tif",
        tif_root / f"Raster_hist_{date_str}_max.tif",
        tif_root / f"realstorm_{date_str}.tif",
        tif_root / f"realstorm_{date_str}_max.tif",
    ]

    for path in candidates:
        if path.exists():
            return path

    matches = sorted(tif_root.rglob(f"*{date_str}*.tif"))
    if matches:
        return matches[0]

    print(f"No matching ICM target raster found for real storm {sample_id} with date {date_str}")
    return None


#predict and export real storm scenarios
def predict_and_export_real_storms(
    model: Sequential,
    pred_df: pd.DataFrame,
    scaler: StandardScaler,
    wet_mask: np.ndarray,
    channel_mask: Optional[np.ndarray],
    raster_shape: Tuple[int, int],
    ref_profile: dict,
) -> pd.DataFrame:
    if pred_df.empty:
        print("No extra real storms to predict.")
        return pd.DataFrame()

    X_pred, sample_ids, depth_caps = prepare_real_storm_inputs(pred_df, scaler)

    out_dir = PRED_DIR / "real_storms"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    for i, sample_id in enumerate(sample_ids):
        cap = depth_caps[i]

        y_pred = model.predict(X_pred[i:i+1], verbose=0)[0].astype(np.float32)

        invalid = (y_pred < DEPTH_THRESHOLD) | (~np.isfinite(y_pred))
        y_pred[invalid] = 0.0

        pred_raster = rebuild_full_raster(
            y_pred,
            wet_mask,
            raster_shape,
            scenario_id=None,
            channel_mask=channel_mask,
            depth_cap=cap,
        )

        out_tif = out_dir / f"{sample_id}_pred_max.tif"
        write_raster(out_tif, pred_raster, ref_profile)

        row = {
            "sample_id": sample_id,
            "depth_cap_m": cap,
            "pred_tif": str(out_tif),
            "has_target_tif": False,
            "target_tif": None,
        }

        target_tif = find_real_storm_target_tif(sample_id, REAL_STORM_TIF_ROOT)

        if target_tif is not None:
            target_arr, _, _ = read_flood_tif(
                target_tif,
                scenario_id=None,
                channel_mask=channel_mask,
            )

            y_true = target_arr.flatten()[wet_mask].astype(np.float32)

            continuous = calculate_continuous_metrics(y_true, y_pred)
            binary = calculate_binary_metrics_real_storm(y_true, y_pred, threshold=DEPTH_THRESHOLD)

            row.update({
                "has_target_tif": True,
                "target_tif": str(target_tif),
                **continuous,
                **binary,
            })
        else:
            row.update({
                "rmse": np.nan,
                "mae": np.nan,
                "bias": np.nan,
                "pbias": np.nan,
                "precision": np.nan,
                "recall": np.nan,
                "f1_score": np.nan,
                "csi": np.nan,
                "extent_bias": np.nan,
                "true_flooded_cells": np.nan,
                "pred_flooded_cells": np.nan,
            })

        rows.append(row)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(TABLE_DIR / "real_storm_prediction_outputs.csv", index=False)

    print("\nSaved prediction-only real-storm rasters and metrics where target rasters were available:")
    print(out_df)

    return out_df

# ============================================================================
# 11) MAIN
# ============================================================================

# run the whole pipeline from start to finish
def main() -> None:
    ensure_dirs()
    np.random.seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)

    df = build_sample_table(RAIN_ROOT, TIF_ROOT)
    df = assign_splits(df)

    (
        X_train,
        Y_train,
        X_val,
        Y_val,
        X_test,
        Y_test,
        scaler,
        wet_mask,
        channel_mask,
        raster_shape,
        ref_profile,
        train_ids,
        val_ids,
        test_ids,
        train_scenarios,
        val_scenarios,
        test_scenarios,
    ) = prepare_data(df)

    outputs = Y_train.shape[1]
    model = train_model(X_train, Y_train, X_val, Y_val, outputs)

    model_base = MODEL_DIR / "cnn_max_flood_model"
    save_model(model, model_base)
    model.save(MODEL_DIR / "cnn_max_flood_model_full.keras")

    prediction_start_time = time.perf_counter()

    train_metrics = evaluate_and_export(model, X_train, Y_train, train_ids, train_scenarios, wet_mask, channel_mask, raster_shape, ref_profile, "train")
    val_metrics = evaluate_and_export(model, X_val, Y_val, val_ids, val_scenarios, wet_mask, channel_mask, raster_shape, ref_profile, "val")
    test_metrics = evaluate_and_export(model, X_test, Y_test, test_ids, test_scenarios, wet_mask, channel_mask, raster_shape, ref_profile, "test")

    prediction_end_time = time.perf_counter()
    prediction_time_s = prediction_end_time - prediction_start_time

    print(f"Prediction and raster export time for train/val/test sets (s): {prediction_time_s:.3f}")
    print(f"Prediction and raster export time for train/val/test sets (min): {prediction_time_s / 60:.3f}")


    real_pred_df = build_real_storm_prediction_table(REAL_STORM_ROOT)

    real_storm_prediction_start_time = time.perf_counter()

    predict_and_export_real_storms(
        model=model,
        pred_df=real_pred_df,
        scaler=scaler,
        wet_mask=wet_mask,
        channel_mask=channel_mask,
        raster_shape=raster_shape,
        ref_profile=ref_profile,
    )

    real_storm_prediction_end_time = time.perf_counter()
    real_storm_prediction_time_s = real_storm_prediction_end_time - real_storm_prediction_start_time

    print(f"Prediction and raster export time for historic storms (s): {real_storm_prediction_time_s:.3f}")
    print(f"Prediction and raster export time for historic storms (min): {real_storm_prediction_time_s / 60:.3f}")

    if real_pred_df is not None and len(real_pred_df) > 0:
        print(
            f"Average prediction and raster export time per historic storm (s): "
            f"{real_storm_prediction_time_s / len(real_pred_df):.3f}"
        )

    summary = pd.DataFrame([
        {"split": "train", "rmse_mean": train_metrics["rmse"].mean(), "mae_mean": train_metrics["mae"].mean()},
        {"split": "val", "rmse_mean": val_metrics["rmse"].mean(), "mae_mean": val_metrics["mae"].mean()},
        {"split": "test", "rmse_mean": test_metrics["rmse"].mean(), "mae_mean": test_metrics["mae"].mean()},
    ])
    summary.to_csv(TABLE_DIR / "metrics_summary.csv", index=False)
    print("\nOverall summary")
    print(summary)


if __name__ == "__main__":
    main()
