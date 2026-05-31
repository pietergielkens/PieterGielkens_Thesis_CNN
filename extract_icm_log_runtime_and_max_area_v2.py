"""
Extract InfoWorks ICM runtime and maximum flooded area from simulation .log files.

This script scans all .log files in:
    C:\\MasterThesis\\MachineLearning\\ICM_Simulation_log

It extracts per scenario:
    - scenario name, e.g. T10x1.00_FSRP, T100x1.30_RDRP, T1000x1.00_URP
    - return period: T10, T100, T1000
    - rainfall factor: 1.00, 1.05, ...
    - temporal pattern: FDRP, FSRP, MDRP, MSRP, RDRP, RSRP, URP
    - maximum flooded area in ha and m2
    - flooded area at the end of the simulation in ha and m2
    - effective 2D area in ha and m2
    - final 2D volume in m3, if available
    - 2D simulation elapsed time in seconds/minutes/hh:mm:ss
    - total 2D elapsed time = initialisation + simulation + finalisation, if available

Output:
    C:\\MasterThesis\\MachineLearning\\ICM_Simulation_log\\icm_log_runtime_and_max_flooded_area.csv

No external packages are required.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd

# -----------------------------------------------------------------------------
# User settings
# -----------------------------------------------------------------------------
LOG_FOLDER = Path(r"C:\MasterThesis\MachineLearning\ICM_Simulation_log")
OUTPUT_CSV = LOG_FOLDER / "icm_log_runtime_and_max_flooded_area.csv"

# Expected temporal patterns. Extend if needed.
TEMPORAL_PATTERNS = ("FDRP", "FSRP", "MDRP", "MSRP", "RDRP", "RSRP", "URP")

# Strict scenario pattern.
# Important: T1000 and T100 must be allowed explicitly, otherwise T10 may be
# matched inside T100/T1000 by a loose regex.
SCENARIO_RE = re.compile(
    r"\b(?P<scenario>"
    r"(?P<return_period>T(?:10|100|1000))"
    r"x(?P<factor>\d+(?:[._]\d+)?)"
    r"_(?P<pattern>FDRP|FSRP|MDRP|MSRP|RDRP|RSRP|URP)"
    r")\b",
    re.IGNORECASE,
)

# Regex helpers for numerical values in the ICM log.
FLOAT = r"[-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?"

PATTERNS = {
    "max_flooded_area_ha": re.compile(
        rf"Maximum flooded area \(ha\)\s*:\s*(?P<value>{FLOAT})",
        re.IGNORECASE,
    ),
    "flooded_area_end_ha": re.compile(
        rf"Flooded area at the end of the simulation \(ha\)\s*:\s*(?P<value>{FLOAT})",
        re.IGNORECASE,
    ),
    "effective_2d_area_ha": re.compile(
        rf"Effective area \(ha\)\s*:\s*(?P<value>{FLOAT})",
        re.IGNORECASE,
    ),
    "final_2d_volume_m3": re.compile(
        rf"FV\s*->\s*Final volume \(m3\)\s*:\s*(?P<value>{FLOAT})",
        re.IGNORECASE,
    ),
    "elapsed_2d_initialisation_s": re.compile(
        rf"Total 2d initialisation elapsed time \(s\)\s*:\s*(?P<value>{FLOAT})",
        re.IGNORECASE,
    ),
    "elapsed_2d_simulation_s": re.compile(
        rf"Total 2d simulation elapsed time \(s\)\s*:\s*(?P<value>{FLOAT})",
        re.IGNORECASE,
    ),
    "elapsed_2d_finalisation_s": re.compile(
        rf"Total 2d finalisation elapsed time \(s\)\s*:\s*(?P<value>{FLOAT})",
        re.IGNORECASE,
    ),
}

LOG_STARTED_RE = re.compile(
    r"(?P<datetime>\d{2}/\d{2}/\d{2}\s+\d{2}:\d{2}:\d{2})\s+InfoWorks Simulation Log Started",
    re.IGNORECASE,
)


def read_text(path: Path) -> str:
    """Read log text robustly."""
    encodings = ["utf-8", "cp1252", "latin-1"]
    for enc in encodings:
        try:
            return path.read_text(encoding=enc, errors="strict")
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="latin-1", errors="replace")


def first_float(pattern: re.Pattern[str], text: str) -> Optional[float]:
    """Return the first float matched by a compiled regex with group 'value'."""
    match = pattern.search(text)
    if not match:
        return None
    try:
        return float(match.group("value"))
    except ValueError:
        return None


def find_scenario(text: str, filename: str) -> Tuple[Optional[str], Optional[str], Optional[float], Optional[str]]:
    """Find scenario from text first, then filename as fallback."""
    search_space = text + "\n" + filename
    match = SCENARIO_RE.search(search_space)
    if not match:
        return None, None, None, None

    scenario = match.group("scenario")
    return_period = match.group("return_period").upper()
    factor_str = match.group("factor").replace("_", ".")
    temporal_pattern = match.group("pattern").upper()

    # Normalize scenario formatting to TxX.YY_PATTERN
    try:
        factor = float(factor_str)
        scenario_norm = f"{return_period}x{factor:.2f}_{temporal_pattern}"
    except ValueError:
        factor = None
        scenario_norm = scenario.upper().replace("_", ".")

    return scenario_norm, return_period, factor, temporal_pattern


def hhmmss(seconds: Optional[float]) -> Optional[str]:
    """Convert seconds to hh:mm:ss.s format."""
    if seconds is None:
        return None
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds - h * 3600 - m * 60
    return f"{h:02d}:{m:02d}:{s:05.2f}"


def scenario_sort_key(row: Dict[str, Any]) -> Tuple[int, float, int, str]:
    rp_order = {"T10": 10, "T100": 100, "T1000": 1000}
    pattern_order = {p: i for i, p in enumerate(TEMPORAL_PATTERNS)}
    return (
        rp_order.get(row.get("return_period"), 999999),
        row.get("rainfall_factor") if row.get("rainfall_factor") is not None else 999999.0,
        pattern_order.get(row.get("temporal_pattern"), 999999),
        row.get("scenario") or row.get("log_file") or "",
    )


def parse_log(path: Path) -> Dict[str, Any]:
    text = read_text(path)

    scenario, return_period, rainfall_factor, temporal_pattern = find_scenario(text, path.name)

    values: Dict[str, Optional[float]] = {}
    for key, pattern in PATTERNS.items():
        values[key] = first_float(pattern, text)

    init_s = values.get("elapsed_2d_initialisation_s")
    sim_s = values.get("elapsed_2d_simulation_s")
    final_s = values.get("elapsed_2d_finalisation_s")

    total_s = None
    if init_s is not None or sim_s is not None or final_s is not None:
        total_s = sum(v for v in (init_s, sim_s, final_s) if v is not None)

    log_started_match = LOG_STARTED_RE.search(text)
    log_started = log_started_match.group("datetime") if log_started_match else None

    max_area_ha = values.get("max_flooded_area_ha")
    end_area_ha = values.get("flooded_area_end_ha")
    eff_area_ha = values.get("effective_2d_area_ha")

    missing = []
    if scenario is None:
        missing.append("scenario")
    if max_area_ha is None:
        missing.append("max_flooded_area_ha")
    if sim_s is None:
        missing.append("elapsed_2d_simulation_s")

    return {
        "log_file": path.name,
        "scenario": scenario,
        "return_period": return_period,
        "rainfall_factor": rainfall_factor,
        "temporal_pattern": temporal_pattern,
        "max_flooded_area_ha": max_area_ha,
        "max_flooded_area_m2": max_area_ha * 10000 if max_area_ha is not None else None,
        "flooded_area_end_ha": end_area_ha,
        "flooded_area_end_m2": end_area_ha * 10000 if end_area_ha is not None else None,
        "effective_2d_area_ha": eff_area_ha,
        "effective_2d_area_m2": eff_area_ha * 10000 if eff_area_ha is not None else None,
        "final_2d_volume_m3": values.get("final_2d_volume_m3"),
        "elapsed_2d_initialisation_s": init_s,
        "elapsed_2d_simulation_s": sim_s,
        "elapsed_2d_simulation_min": sim_s / 60 if sim_s is not None else None,
        "elapsed_2d_simulation_hhmmss": hhmmss(sim_s),
        "elapsed_2d_finalisation_s": final_s,
        "elapsed_2d_total_s": total_s,
        "elapsed_2d_total_min": total_s / 60 if total_s is not None else None,
        "elapsed_2d_total_hhmmss": hhmmss(total_s),
        "log_started": log_started,
        "status": "ok" if not missing else "missing_" + "_and_".join(missing),
    }


def main() -> None:
    if not LOG_FOLDER.exists():
        raise FileNotFoundError(f"Folder does not exist: {LOG_FOLDER}")

    log_files = sorted(LOG_FOLDER.glob("*.log"))
    if not log_files:
        raise FileNotFoundError(f"No .log files found in: {LOG_FOLDER}")

    rows: List[Dict[str, Any]] = [parse_log(path) for path in log_files]
    rows.sort(key=scenario_sort_key)

    fieldnames = [
        "log_file",
        "scenario",
        "return_period",
        "rainfall_factor",
        "temporal_pattern",
        "max_flooded_area_ha",
        "max_flooded_area_m2",
        "flooded_area_end_ha",
        "flooded_area_end_m2",
        "effective_2d_area_ha",
        "effective_2d_area_m2",
        "final_2d_volume_m3",
        "elapsed_2d_initialisation_s",
        "elapsed_2d_simulation_s",
        "elapsed_2d_simulation_min",
        "elapsed_2d_simulation_hhmmss",
        "elapsed_2d_finalisation_s",
        "elapsed_2d_total_s",
        "elapsed_2d_total_min",
        "elapsed_2d_total_hhmmss",
        "log_started",
        "status",
    ]

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Console summary
    total = len(rows)
    ok = sum(1 for r in rows if r["status"] == "ok")
    by_rp = {}
    for r in rows:
        rp = r.get("return_period") or "UNKNOWN"
        by_rp[rp] = by_rp.get(rp, 0) + 1

    print(f"Processed {total} .log files")
    print(f"Rows with scenario + max flooded area + 2D simulation time: {ok}/{total}")
    print("Counts by return period:")
    for rp in ["T10", "T100", "T1000", "UNKNOWN"]:
        if rp in by_rp:
            print(f"  {rp}: {by_rp[rp]}")
    print(f"CSV written to: {OUTPUT_CSV}")

    missing_rows = [r for r in rows if r["status"] != "ok"]
    if missing_rows:
        print("\nRows with missing fields:")
        for r in missing_rows[:20]:
            print(f"  {r['log_file']}: {r['status']}")
        if len(missing_rows) > 20:
            print(f"  ... and {len(missing_rows) - 20} more")



if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------
# Plot: maximum flooded area versus ICM 2D simulation runtime
# ---------------------------------------------------------------------

csv_path = LOG_FOLDER / "icm_log_runtime_and_max_flooded_area.csv"
df = pd.read_csv(csv_path)

# Keep only rows with both required values
df = df.dropna(subset=["elapsed_2d_simulation_hhmmss", "max_flooded_area_ha"])

# Convert HH:MM:SS or MM:SS strings to seconds
def time_to_seconds(time_str):
    parts = str(time_str).split(":")
    parts = [float(p) for p in parts]

    if len(parts) == 3:
        hours, minutes, seconds = parts
        return hours * 3600 + minutes * 60 + seconds
    elif len(parts) == 2:
        minutes, seconds = parts
        return minutes * 60 + seconds
    else:
        return float(parts[0])

df["elapsed_2d_simulation_s_plot"] = df["elapsed_2d_simulation_hhmmss"].apply(time_to_seconds)

# Colour per rainfall pattern
pattern_colours = {
    "FSRP": "blue",
    "FDRP": "orange",
    "MSRP": "green",
    "MDRP": "red",
    "RSRP": "purple",
    "RDRP": "brown",
    "URP": "pink",
}

fig, ax = plt.subplots(figsize=(8, 5))

for pattern, colour in pattern_colours.items():
    subset = df[df["temporal_pattern"] == pattern]

    ax.scatter(
        subset["elapsed_2d_simulation_s_plot"],
        subset["max_flooded_area_ha"],
        label=pattern,
        color=colour,
        s=45,
        alpha=0.85,
        edgecolors="black",
        linewidths=0.4,
    )

# Format x-axis as mm:ss
def seconds_to_mmss(x, pos):
    minutes = int(x // 60)
    seconds = int(x % 60)
    return f"{minutes:02d}:{seconds:02d}"

ax.xaxis.set_major_formatter(ticker.FuncFormatter(seconds_to_mmss))

ax.set_xlabel("2D simulation runtime [mm:ss]")
ax.set_ylabel("Maximum flooded area [ha]")
#ax.set_title("Maximum flooded area versus ICM 2D simulation runtime")
ax.grid(True, linestyle="--", alpha=0.4)
ax.legend(title="Temporal pattern")

fig.tight_layout()

figure_path = LOG_FOLDER / "max_flooded_area_vs_runtime.png"
fig.savefig(figure_path, dpi=300)
plt.show()

print(f"Figure saved to: {figure_path}")

# ---------------------------------------------------------------------
# Plot 2: maximum flooded area versus runtime
# Colour = rainfall intensity factor
# Marker = temporal pattern
# ---------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 5))

# Convert rainfall_factor to numeric, in case it was read as text
df["rainfall_factor"] = pd.to_numeric(df["rainfall_factor"], errors="coerce")

# Define colours for rainfall intensity factors
factor_colours = {
    1.00: "blue",
    1.05: "orange",
    1.10: "green",
    1.15: "red",
    1.20: "purple",
    1.25: "brown",
    1.30: "pink",
    1.35: "gray",
    1.40: "olive",
}

# Define marker symbols for rainfall patterns
pattern_markers = {
    "FSRP": "o",   # circle
    "FDRP": "s",   # square
    "MSRP": "^",   # triangle up
    "MDRP": "D",   # diamond
    "RSRP": "x",   # cross
    "RDRP": "P",   # filled plus
    "URP": "*",    # star
}

for pattern, marker in pattern_markers.items():
    for factor, colour in factor_colours.items():

        subset = df[
            (df["temporal_pattern"] == pattern)
            & (df["rainfall_factor"] == factor)
        ]

        if subset.empty:
            continue

        ax.scatter(
            subset["elapsed_2d_simulation_s_plot"],
            subset["max_flooded_area_ha"],
            color=colour,
            marker=marker,
            s=55,
            alpha=0.85,
            edgecolors="black",
            linewidths=0.4,
        )

# Format x-axis as mm:ss
ax.xaxis.set_major_formatter(ticker.FuncFormatter(seconds_to_mmss))

ax.set_xlabel("2D simulation runtime [mm:ss]")
ax.set_ylabel("Maximum flooded area [ha]")
ax.set_title("Maximum flooded area versus ICM 2D simulation runtime")
ax.grid(True, linestyle="--", alpha=0.4)

# Separate legend for intensity factors
factor_handles = [
    plt.Line2D(
        [0],
        [0],
        marker="o",
        color="w",
        label=f"x{factor:.2f}",
        markerfacecolor=colour,
        markeredgecolor="black",
        markersize=8,
    )
    for factor, colour in factor_colours.items()
]

# Separate legend for rainfall patterns
pattern_handles = [
    plt.Line2D(
        [0],
        [0],
        marker=marker,
        color="black",
        label=pattern,
        linestyle="None",
        markersize=8,
    )
    for pattern, marker in pattern_markers.items()
]

legend1 = ax.legend(
    handles=factor_handles,
    title="Rainfall factor",
    loc="upper left",
    bbox_to_anchor=(1.02, 1.00),
)

ax.add_artist(legend1)

ax.legend(
    handles=pattern_handles,
    title="Temporal pattern",
    loc="lower left",
    bbox_to_anchor=(1.02, 0.00),
)

fig.tight_layout()

figure_path_2 = LOG_FOLDER / "max_flooded_area_vs_runtime_factor_pattern.png"
fig.savefig(figure_path_2, dpi=300, bbox_inches="tight")
plt.show()

print(f"Second figure saved to: {figure_path_2}")