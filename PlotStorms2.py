from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


# ============================================================
# USER INPUT
# ============================================================

input_csv = Path(r"C:\MasterThesis\Machinelearning\Tcombination.csv")

datetime_column = "DateTime"
scenario_columns = ["T10", "T100", "T1000"]

output_folder = Path(r"C:\MasterThesis\Machinelearning\ScenarioPlots2")
output_name = "T10_T100_T1000_barchart.png"

# If your CSV uses fake dates like "00/00/0000 00:05:00", keep this True
extract_time_from_text = True


# ============================================================
# READ CSV
# ============================================================

if not input_csv.exists():
    raise FileNotFoundError(f"Input file not found: {input_csv}")

df = pd.read_csv(input_csv)

required_columns = [datetime_column] + scenario_columns
missing_columns = [c for c in required_columns if c not in df.columns]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}. Available columns: {list(df.columns)}"
    )

# Convert scenario columns to numeric
for col in scenario_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

if df[scenario_columns].isna().any().any():
    bad_cols = [c for c in scenario_columns if df[c].isna().any()]
    raise ValueError(
        f"These scenario columns contain missing/non-numeric values: {bad_cols}"
    )

# ============================================================
# SELECT TIMESTEP RANGE
# ============================================================

start_timestep = 1#276
end_timestep = 577#300

# Keep rows from timestep 200 to timestep 250, inclusive
df = df.iloc[start_timestep:end_timestep + 1].reset_index(drop=True)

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
# STYLE SETUP
# ============================================================

scenario_style = {
    "T10": {
        "color": "tab:blue",
        "hatch": None,
    },
    "T100": {
        "color": "tab:green",
        "hatch": "//",
    },
    "T1000": {
        "color": "tab:red",
        "hatch": "xx",
    },
}


# ============================================================
# DRAW ORDER: highest peak first, lowest peak last
# ============================================================

scenario_peaks = {col: df[col].max() for col in scenario_columns}

# Highest peak drawn first = appears at the back
draw_order = sorted(
    scenario_columns,
    key=lambda c: scenario_peaks[c],
    reverse=True
)

print("Draw order (back -> front):")
for col in draw_order:
    print(f"{col}: peak = {scenario_peaks[col]:.6f}")


# ============================================================
# PLOT
# ============================================================

output_folder.mkdir(parents=True, exist_ok=True)

#title_fontsize = 22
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

#plt.title("MSRP Scenarios: T10, T100 and T1000")
plt.xlabel("Time", fontsize=axis_label_fontsize)
plt.ylabel("Rainfall Intensity [mm/h]", fontsize=axis_label_fontsize)
plt.xticks(x, time_labels, rotation=45, fontsize=tick_fontsize)
plt.yticks(fontsize=tick_fontsize)
plt.grid(True, axis="y", alpha=0.3)


# ============================================================
# LEGEND
# ============================================================

# Legend in ascending peak order, so the smallest/front-most scenario appears first
legend_order = sorted(
    scenario_columns,
    key=lambda c: scenario_peaks[c]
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
    fontsize=legend_fontsize
)

plt.tight_layout()
plt.savefig(output_folder / output_name, dpi=300, bbox_inches="tight")
plt.show()


# ============================================================
# SUMMARY
# ============================================================

print("\nDone.")
print(f"Input file   : {input_csv.resolve()}")
print(f"Output image : {(output_folder / output_name).resolve()}")