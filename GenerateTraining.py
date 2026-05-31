from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# USER INPUT
# ============================================================

# Name of the storm, used in output file/folder names
storm_name = "T0010"

# Path to input CSV
input_csv = Path(r"C:\MasterThesis\Machinelearning\Original_T10T100T1000_max2h\T0010_current_2016_wettest2h.csv")

print(f"Reading input file: {input_csv.name}")
print(f"Storm name set to : {storm_name}")

# Scaling factor
# Examples: 1.00, 1.05, 1.10, 1.20, ...
factor = 1.00

# Column names in the input CSV
# Change these if your CSV uses different names
datetime_column = "DateTime"
intensity_column = "Rainfall_Intensity"

# If your CSV has no datetime column, set this to False
use_datetime_from_csv = True

# Time step in minutes, only used when no datetime column is available
time_step_minutes = 5

# Pattern definitions:
# These numbers are the POSITIONS where sorted rainfall values are placed
patterns = {
    "FSRP": [7, 6, 8, 5, 9, 4, 10, 3, 11, 2, 12, 1, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25],
    "MSRP": [13, 12, 14, 11, 15, 10, 16, 9, 17, 8, 18, 7, 19, 6, 20, 5, 21, 4, 22, 3, 23, 2, 24, 1, 25],
    "RSRP": [19, 18, 20, 17, 21, 16, 22, 15, 23, 14, 24, 13, 25, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1],
    "FDRP": [6, 10, 5, 11, 7, 9, 4, 12, 8, 3, 13, 2, 14, 1, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25],
    "MDRP": [11, 15, 10, 16, 12, 14, 9, 17, 13, 8, 18, 7, 19, 6, 20, 5, 21, 4, 22, 3, 23, 2, 24, 1, 25],
    "RDRP": [16, 20, 15, 21, 17, 19, 14, 22, 18, 13, 23, 12, 24, 11, 25, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1],
    #"URP":  [3, 8, 13, 18, 23, 5, 10, 15, 20, 25, 2, 7, 12, 17, 22, 4, 9, 14, 19, 24, 1, 6, 11, 16, 21],
}


# ============================================================
# READ INPUT CSV
# ============================================================

if not input_csv.exists():
    raise FileNotFoundError(f"Input CSV not found: {input_csv}")

input_df = pd.read_csv(input_csv)

if intensity_column not in input_df.columns:
    raise ValueError(
        f"Column '{intensity_column}' not found in {input_csv.name}. "
        f"Available columns: {list(input_df.columns)}"
    )

original_values = pd.to_numeric(input_df[intensity_column], errors="coerce").tolist()

print(f"Maximum original intensity = {max(original_values):.6f}")
print(f"Maximum scaled intensity   = {max([v * factor for v in original_values]):.6f}")

if any(pd.isna(original_values)):
    raise ValueError(f"Column '{intensity_column}' contains non-numeric or missing values.")

n = len(original_values)

if use_datetime_from_csv:
    if datetime_column not in input_df.columns:
        raise ValueError(
            f"Column '{datetime_column}' not found in {input_csv.name}. "
            f"Either add that column or set use_datetime_from_csv = False."
        )

    time_strings = input_df[datetime_column].astype(str).str.strip().tolist()

    # Extract HH:MM from strings like "00/00/0000 00:05:00"
    time_labels = []
    for s in time_strings:
        parts = s.split()
        if len(parts) >= 2:
            time_labels.append(parts[-1][:5])   # "00:05:00" -> "00:05"
        else:
            time_labels.append(s[:5])
else:
    times = pd.date_range("2000-01-01 00:00:00", periods=n, freq=f"{time_step_minutes}min")
    time_strings = [f"00/00/0000 {t.strftime('%H:%M:%S')}" for t in times]
    time_labels = [t.strftime("%H:%M") for t in times]


# ============================================================
# VALIDATION
# ============================================================

expected_positions = list(range(1, n + 1))

for pattern_name, order in patterns.items():
    if len(order) != n:
        raise ValueError(
            f"Pattern '{pattern_name}' has {len(order)} values, but the input storm has {n} values."
        )
    if sorted(order) != expected_positions:
        raise ValueError(
            f"Pattern '{pattern_name}' must contain each position from 1 to {n} exactly once."
        )


# ============================================================
# APPLY FACTOR
# ============================================================

scaled_values = [v * factor for v in original_values]

factor_str = f"{factor:.2f}"
scaled_storm_name = f"{storm_name}x{factor_str}"
output_folder = Path(scaled_storm_name)
output_folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# SORT SCALED VALUES FROM HIGH TO LOW
# ============================================================

# Python sort is stable, so duplicate intensities keep their relative order
sorted_desc_values = sorted(scaled_values, reverse=True)

rank_df = pd.DataFrame({
    "Rank": list(range(1, n + 1)),
    "Rainfall_Intensity": sorted_desc_values
})


# ============================================================
# SAVE SCALED ORIGINAL INPUT
# ============================================================

original_scaled_df = pd.DataFrame({
    "DateTime": time_strings,
    "Rainfall_Intensity": scaled_values
})

original_scaled_df.to_csv(output_folder / f"{scaled_storm_name}_ORIGINAL_INPUT.csv", index=False)
rank_df.to_csv(output_folder / f"{scaled_storm_name}_SORTED_HIGH_TO_LOW.csv", index=False)


# ============================================================
# FUNCTION TO BUILD STORM FROM POSITION ORDER
# ============================================================

def build_storm_from_position_order(sorted_values, position_order):
    result = [None] * len(sorted_values)

    for i, value in enumerate(sorted_values):
        target_position_1based = position_order[i]
        target_index_0based = target_position_1based - 1
        result[target_index_0based] = value

    return result


# ============================================================
# GENERATE ALL PATTERN STORMS
# ============================================================

generated_data = {}

for pattern_name, position_order in patterns.items():
    generated_values = build_storm_from_position_order(sorted_desc_values, position_order)

    df = pd.DataFrame({
        "DateTime": time_strings,
        "Rainfall_Intensity": generated_values
    })

    df.to_csv(output_folder / f"{scaled_storm_name}_{pattern_name}.csv", index=False)
    generated_data[pattern_name] = df

# ============================================================
# GENERATE URP AS CONSTANT AVERAGE VALUE
# ============================================================

urp_value = sum(scaled_values) / len(scaled_values)
urp_values = [urp_value] * len(scaled_values)

urp_df = pd.DataFrame({
    "DateTime": time_strings,
    "Rainfall_Intensity": urp_values
})

urp_df.to_csv(output_folder / f"{scaled_storm_name}_URP.csv", index=False)
generated_data["URP"] = urp_df

print(f"URP constant value: {urp_value:.6f}")
# ============================================================
# SAVE SUMMARY CSV WITH ALL PATTERNS
# ============================================================

summary_df = pd.DataFrame({
    "Time": time_strings,
    "FSRP": generated_data["FSRP"]["Rainfall_Intensity"].values,
    "MSRP": generated_data["MSRP"]["Rainfall_Intensity"].values,
    "RSRP": generated_data["RSRP"]["Rainfall_Intensity"].values,
    "FDRP": generated_data["FDRP"]["Rainfall_Intensity"].values,
    "MDRP": generated_data["MDRP"]["Rainfall_Intensity"].values,
    "RDRP": generated_data["RDRP"]["Rainfall_Intensity"].values,
    "URP":  generated_data["URP"]["Rainfall_Intensity"].values,
})

summary_df.to_csv(output_folder / f"{scaled_storm_name}_SUMMARY.csv", index=False)
print(f" - {scaled_storm_name}_SUMMARY.csv")

# x positions for the 25 time steps
x = list(range(n))

# ============================================================
# PLOT ALL STORMS TOGETHER
# ============================================================
axis_label_fontsize = 20
tick_fontsize = 18
legend_fontsize = 18

plt.figure(figsize=(14, 8))

# Original storm as bars
plt.bar(
    x,
    original_scaled_df["Rainfall_Intensity"],
    width=0.8,
    alpha=0.35,
    label=f"{scaled_storm_name}_ORIGINAL_INPUT"
)

# Pattern storms as bars
for pattern_name, df in generated_data.items():
    plt.bar(
        x,
        df["Rainfall_Intensity"],
        width=0.8,
        alpha=0.35,
        label=f"{scaled_storm_name}_{pattern_name}"
    )

plt.title(f"Rainfall Storm Patterns Derived from {scaled_storm_name}")
plt.xlabel("Time", fontsize=axis_label_fontsize)
plt.ylabel("Rainfall Intensity", fontsize=axis_label_fontsize)
plt.xticks(x, time_labels, rotation=45, fontsize=tick_fontsize)
plt.yticks(fontsize=tick_fontsize)
plt.grid(True, axis="y", alpha=0.3)
plt.legend(fontsize=legend_fontsize)
plt.tight_layout()
plt.savefig(output_folder / f"{scaled_storm_name}_all_patterns.png", dpi=300)
plt.show()

# ============================================================
# PLOT ALL STORMS TOGETHER
# ============================================================

#plt.figure(figsize=(14, 8))

#plt.plot(
#    time_labels,
#    original_scaled_df["Rainfall_Intensity"],
#    linestyle="--",
#    linewidth=2,
#    label=f"{scaled_storm_name}_ORIGINAL_INPUT"
#)

#for pattern_name, df in generated_data.items():
#    plt.plot(
#        time_labels,
#        df["Rainfall_Intensity"],
#        marker="o",
#        linewidth=1.8,
#        label=f"{scaled_storm_name}_{pattern_name}"
#    )

#plt.title(f"Rainfall Storm Patterns Derived from {scaled_storm_name}")
#plt.xlabel("Time")
#plt.ylabel("Rainfall Intensity")
#plt.xticks(rotation=45)
#plt.grid(True, alpha=0.3)
#plt.legend()
#plt.tight_layout()
#plt.savefig(output_folder / f"{scaled_storm_name}_all_patterns.png", dpi=300)
#plt.show()

# ============================================================
# PLOT INDIVIDUAL STORMS
# ============================================================

for pattern_name, df in generated_data.items():
    plt.figure(figsize=(12, 5))
    plt.bar(
        x,
        df["Rainfall_Intensity"],
        width=0.8
    )
    #plt.title(f"{scaled_storm_name} - {pattern_name}")
    plt.xlabel("Time", fontsize=axis_label_fontsize)
    plt.ylabel("Rainfall Intensity", fontsize=axis_label_fontsize)
    plt.xticks(x, time_labels, rotation=45, fontsize=tick_fontsize)
    plt.yticks(fontsize=tick_fontsize)
    plt.grid(True, axis="y", alpha=0.3)
    #plt.legend([pattern_name], fontsize=axis_label_fontsize)
    plt.tight_layout()
    plt.savefig(output_folder / f"{scaled_storm_name}_{pattern_name}.png", dpi=300)
    plt.show()

# ============================================================
# PLOT INDIVIDUAL STORMS
# ============================================================

#for pattern_name, df in generated_data.items():
#    plt.figure(figsize=(12, 5))
#    plt.plot(time_labels, df["Rainfall_Intensity"], marker="o", linewidth=2, label=pattern_name)
#    plt.title(f"{scaled_storm_name} - {pattern_name}")
#   plt.xlabel("Time")
#    plt.ylabel("Rainfall Intensity")
#    plt.xticks(rotation=45)
#    plt.grid(True, alpha=0.3)
#    plt.legend()
#    plt.tight_layout()
#    plt.savefig(output_folder / f"{scaled_storm_name}_{pattern_name}.png", dpi=300)
#    plt.show()


# ============================================================
# SUMMARY
# ============================================================

print("\nDone.")
print(f"Input CSV: {input_csv.resolve()}")
print(f"Storm name: {storm_name}")
print(f"Factor used: {factor}")
print(f"Output folder: {output_folder.resolve()}")

#print("\nCreated:")
#print(f" - {scaled_storm_name}_ORIGINAL_INPUT.csv")
#print(f" - {scaled_storm_name}_SORTED_HIGH_TO_LOW.csv")

#for name in patterns.keys():
#    print(f" - {scaled_storm_name}_{name}.csv")
#    print(f" - {scaled_storm_name}_{name}.png")

#print(f" - {scaled_storm_name}_all_patterns.png")