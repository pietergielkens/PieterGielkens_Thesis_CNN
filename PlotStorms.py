from pathlib import Path
import re

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


# ============================================================
# USER INPUT
# ============================================================

input_excel = Path(r"C:\MasterThesis\Machinelearning\ScalingFactor_MSRP.csv")
sheet_name = 0  # use 0 for first sheet, or a sheet name like "Sheet1"

datetime_column = "DateTime"
output_folder = Path(r"C:\MasterThesis\Machinelearning\ScenarioPlots")
output_name = "all_scenarios_barchart.png"

# If your Excel uses fake dates like "00/00/0000 00:05:00", keep this True
extract_time_from_text = True


# ============================================================
# READ EXCEL
# ============================================================

if not input_excel.exists():
    raise FileNotFoundError(f"Input file not found: {input_excel}")

df = pd.read_csv(input_excel)

if datetime_column not in df.columns:
    raise ValueError(
        f"Column '{datetime_column}' not found. Available columns: {list(df.columns)}"
    )

scenario_columns = [c for c in df.columns if c != datetime_column]

if not scenario_columns:
    raise ValueError("No scenario columns found besides DateTime.")

# Convert all scenario columns to numeric
for col in scenario_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

if df[scenario_columns].isna().any().any():
    bad_cols = [c for c in scenario_columns if df[c].isna().any()]
    raise ValueError(f"These scenario columns contain missing/non-numeric values: {bad_cols}")

n = len(df)
x = list(range(n))


# ============================================================
# TIME LABELS
# ============================================================

time_strings = df[datetime_column].astype(str).str.strip().tolist()

if extract_time_from_text:
    time_labels = []
    for s in time_strings:
        parts = s.split()
        if len(parts) >= 2:
            time_labels.append(parts[-1][:5])   # "00:05:00" -> "00:05"
        else:
            time_labels.append(s[:5])
else:
    parsed = pd.to_datetime(df[datetime_column], errors="coerce")
    if parsed.notna().all():
        time_labels = parsed.dt.strftime("%H:%M").tolist()
    else:
        time_labels = time_strings


# ============================================================
# HELPERS
# ============================================================

def scenario_group(name: str) -> str:
    if re.match(r"^T1000x", name):
        return "T1000"
    if re.match(r"^T100x", name):
        return "T100"
    if re.match(r"^T10x", name):
        return "T10"
    return "OTHER"


def scenario_factor(name: str) -> float:
    m = re.search(r"x(\d+(?:\.\d+)?)$", name)
    if m:
        return float(m.group(1))
    return 0.0


# ============================================================
# STYLE SETUP
# ============================================================

# Different color family for each return period group
t10_cmap = plt.cm.Blues
#t100_cmap = plt.cm.Oranges
t100_cmap = plt.cm.Greens
t1000_cmap = plt.cm.Reds
other_cmap = plt.cm.Greys

group_to_cols = {
    "T10": sorted([c for c in scenario_columns if scenario_group(c) == "T10"], key=scenario_factor),
    "T100": sorted([c for c in scenario_columns if scenario_group(c) == "T100"], key=scenario_factor),
    "T1000": sorted([c for c in scenario_columns if scenario_group(c) == "T1000"], key=scenario_factor),
    "OTHER": sorted([c for c in scenario_columns if scenario_group(c) == "OTHER"]),
}

scenario_style = {}

for group, cols in group_to_cols.items():
    if not cols:
        continue

    if group == "T10":
        cmap = t10_cmap
        hatch = None
    elif group == "T100":
        cmap = t100_cmap
        hatch = "//"
    elif group == "T1000":
        cmap = t1000_cmap
        hatch = "xx"
    else:
        cmap = other_cmap
        hatch = ".."

    # Spread colors within each group
    if len(cols) == 1:
        color_positions = [0.65]
    else:
        color_positions = [0.35 + 0.5 * i / (len(cols) - 1) for i in range(len(cols))]

    for col, pos in zip(cols, color_positions):
        scenario_style[col] = {
            "color": cmap(pos),
            "hatch": hatch,
            "group": group,
        }


# ============================================================
# DRAW ORDER: highest peak first, lowest peak last
# ============================================================

scenario_peaks = {col: df[col].max() for col in scenario_columns}

# Highest peak drawn first = appears at the back
draw_order = sorted(
    scenario_columns,
    key=lambda c: (scenario_peaks[c], scenario_factor(c)),
    reverse=True
)

print("Draw order (back -> front):")
for col in draw_order:
    print(f"{col}: peak = {scenario_peaks[col]:.6f}")


# ============================================================
# PLOT
# ============================================================

output_folder.mkdir(parents=True, exist_ok=True)

axis_label_fontsize = 20
tick_fontsize = 18
legend_fontsize = 18

plt.figure(figsize=(18, 8))

for z, col in enumerate(draw_order, start=1):
    plt.bar(
        x,
        df[col].values,
        width=0.82,
        color=scenario_style[col]["color"],
        edgecolor="black",
        linewidth=0.5,
        hatch=scenario_style[col]["hatch"],
        alpha=0.95,
        zorder=z,
        label=col,
    )

#plt.title("All MSRP Scenarios")
plt.xlabel("Time", fontsize=axis_label_fontsize)
plt.ylabel("Rainfall Intensity [mm/h]", fontsize=axis_label_fontsize)
plt.xticks(x, time_labels, rotation=45, fontsize=tick_fontsize)
plt.yticks(fontsize=tick_fontsize)
plt.grid(True, axis="y", alpha=0.3)

# Build clean legend in ascending peak order so front-most / smallest starts first
legend_order = sorted(
    scenario_columns,
    key=lambda c: (scenario_peaks[c], scenario_factor(c))
)

legend_handles = [
    Patch(
        facecolor=scenario_style[col]["color"],
        edgecolor="black",
        hatch=scenario_style[col]["hatch"],
        label=f"{col} (peak={scenario_peaks[col]:.2f})"
    )
    for col in legend_order
]

plt.legend(
    handles=legend_handles,
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    borderaxespad=0,
    fontsize=legend_fontsize,
)

plt.tight_layout()
plt.savefig(output_folder / output_name, dpi=300, bbox_inches="tight")
plt.show()


# ============================================================
# SUMMARY
# ============================================================

print("\nDone.")
print(f"Input file   : {input_excel.resolve()}")
print(f"Output image : {(output_folder / output_name).resolve()}")