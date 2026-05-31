import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
import matplotlib.pyplot as plt
import os
print("RUNNING:", os.path.abspath(__file__))
import csv

# =====================
# 1. Metric functions
# =====================

def RMSE(obs, sim):
    return np.sqrt(np.nanmean((obs - sim) ** 2))

def nRMSE(obs, sim):
    return RMSE(obs, sim) / np.nanmean(obs)

def rRMSE(obs, sim):
    # Only where obs != 0 (extra safeguard)
    mask = obs != 0
    obs_f = obs[mask]
    sim_f = sim[mask]
    return np.sqrt(np.nanmean(((obs_f - sim_f) / obs_f) ** 2))

def rBIAS(obs, sim):
    return (sim - obs).sum() / obs.sum()

def NSE(obs, sim):
    num = np.nansum((obs - sim) ** 2)
    den = np.nansum((obs - np.nanmean(obs)) ** 2)
    return 1 - num / den

def kge(obs, sim):
    pcc = np.corrcoef(sim, obs)[0, 1]
    alpha = (np.nanstd(sim) / np.nanmean(sim)) / (np.nanstd(obs) / np.nanmean(obs))
    beta = np.nanmean(sim) / np.nanmean(obs)
    return 1 - np.sqrt((pcc - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)

# =====================
# 2. Parameters
# =====================

# Flood threshold [m] – only cells with depth >= this in BOTH maps are used
FLOOD_THRESHOLD = 0.1   # 10 cm

# Max depth cutoffs [m] to remove extreme/spiky values (apply to BOTH continuous + binary)
MAX_DEPTH_REF = 1.0
MAX_DEPTH_SRC = 1.0

# --------------------------------------------------
# MANUALLY FILL IN THESE INPUTS
# --------------------------------------------------

# Folder containing the 2 tif files
comparison_dir = r"C:\MasterThesis\MachineLearning\ML_CNN_outputs_run2_0904\ManualCheck"

# First tif = REFERENCE GRID (this raster defines shape/resolution/extent/CRS)
ref_tif_name = "T10x1.40_RSRP_original.tif"

# Second tif = SOURCE raster (this raster will be reprojected onto the first one)
src_tif_name = "T10x1.40_RSRP_test.tif"

# Scatterplot axis labels
# x-axis = second tif
# y-axis = first tif
x_axis_label = "T10x1.40_RSRP_original"
y_axis_label = "T10x1.40_RSRP_CNN_test"

# Optional short labels for printing/titles
ref_name = "original"
src_name = "CNN_test"

# Suspicious-point export thresholds [m] (independent from MAX cutoffs)
SUSP_THRESHOLD_REF = 2.0
SUSP_THRESHOLD_SRC = 2.0

# --------------------------------------------------
# Derived paths
# --------------------------------------------------

ref_path = os.path.join(comparison_dir, ref_tif_name)
src_path = os.path.join(comparison_dir, src_tif_name)

ref_stem = os.path.splitext(ref_tif_name)[0]
src_stem = os.path.splitext(src_tif_name)[0]

scatter_output = os.path.join(comparison_dir, f"scatter_{src_stem}_vs_{ref_stem}.png")
diagnostic_csv_path = os.path.join(comparison_dir, f"diagnostic_points_{src_stem}_vs_{ref_stem}.csv")
susp_csv_path = os.path.join(comparison_dir, f"suspicious_scatter_points_{src_stem}_vs_{ref_stem}.csv")

print("Reference raster:", ref_path)
print("Source raster   :", src_path)
print("Scatter         :", scatter_output)
print(f"Suspicious scatterplot points exported to: {susp_csv_path}")

# =====================
# 3. Load reference raster (reference grid)
# =====================

with rasterio.open(ref_path) as src_ref:
    ref = src_ref.read(1).astype(float)
    ref_nodata = src_ref.nodata
    ref_crs = src_ref.crs
    ref_transform = src_ref.transform

print("Reference raster shape:", ref.shape)
print("Reference raster CRS:", ref_crs)

# =====================
# 4. Load source raster (source to reproject)
# =====================

with rasterio.open(src_path) as src_src:
    src = src_src.read(1).astype(float)
    src_nodata = src_src.nodata
    src_crs = src_src.crs
    src_transform = src_src.transform

print("Source raster shape:", src.shape)
print("Source raster CRS:", src_crs)

# =====================
# 5. Reproject source raster to reference grid
# =====================

src_on_ref = np.full(ref.shape, np.nan, dtype=float)

src_nodata_value = src_nodata if src_nodata is not None else -9999.0

src_reproj_src = src.copy()
src_reproj_src[np.isnan(src_reproj_src)] = src_nodata_value

reproject(
    source=src_reproj_src,
    destination=src_on_ref,
    src_transform=src_transform,
    src_crs=src_crs,
    src_nodata=src_nodata_value,
    dst_transform=ref_transform,
    dst_crs=ref_crs,
    dst_nodata=src_nodata_value,
    resampling=Resampling.bilinear,
)

src_on_ref[src_on_ref == src_nodata_value] = np.nan

print("Reprojected source raster shape (should match reference):", src_on_ref.shape)

# =====================
# 6. Handle nodata and basic cleaning
# =====================

if ref_nodata is not None:
    ref[ref == ref_nodata] = np.nan

ref[ref < 0] = np.nan
src_on_ref[src_on_ref < 0] = np.nan

# =====================
# 7. Flatten and build masks
# =====================

# -----------------------------
# A) FULL EXTENT (no overlap)
# -----------------------------

# Reference full extent
ref_total_cells = int(ref.size)
ref_valid_mask_full = ~np.isnan(ref)
ref_valid_cells = int(np.sum(ref_valid_mask_full))

ref_gt0 = int(np.sum(ref_valid_mask_full & (ref > 0.0)))
ref_min = int(np.sum(ref_valid_mask_full & (ref >= FLOOD_THRESHOLD)))
ref_minmax = int(np.sum(ref_valid_mask_full & (ref >= FLOOD_THRESHOLD) & (ref <= MAX_DEPTH_REF)))

print(f"\n--- {ref_name} full-extent depth presence (no flood threshold, no overlap) ---")
print(f"Total cells (full raster)\t\t\t\t: {ref_total_cells}")
print(f"Valid cells (non-NaN)\t\t\t\t\t: {ref_valid_cells}")
print(f"Cells with depth > 0.0 m\t\t\t\t: {ref_gt0}")
print(f"Cells with depth > {FLOOD_THRESHOLD:.2f} m (min filter)\t\t: {ref_min}")
print(f"Cells with depth > {FLOOD_THRESHOLD:.2f} m AND depth < {MAX_DEPTH_REF:.1f} m (max filter)\t: {ref_minmax}")

# Source full extent (on reference grid after reprojection)
src_total_cells = int(src_on_ref.size)
src_valid_mask_full = ~np.isnan(src_on_ref)
src_valid_cells = int(np.sum(src_valid_mask_full))

src_gt0 = int(np.sum(src_valid_mask_full & (src_on_ref > 0.0)))
src_min = int(np.sum(src_valid_mask_full & (src_on_ref >= FLOOD_THRESHOLD)))
src_minmax = int(np.sum(src_valid_mask_full & (src_on_ref >= FLOOD_THRESHOLD) & (src_on_ref <= MAX_DEPTH_SRC)))

print(f"\n--- {src_name} full-extent depth presence (no flood threshold, no overlap) ---")
print(f"Total cells (full raster)\t\t\t\t: {src_total_cells}")
print(f"Valid cells (non-NaN)\t\t\t\t\t: {src_valid_cells}")
print(f"Cells with depth > 0.0 m\t\t\t\t: {src_gt0}")
print(f"Cells with depth > {FLOOD_THRESHOLD:.2f} m (min filter)\t\t: {src_min}")
print(f"Cells with depth > {FLOOD_THRESHOLD:.2f} m AND depth < {MAX_DEPTH_SRC:.1f} m (max filter)\t: {src_minmax}")

# -----------------------------
# B) VALID OVERLAP AFTER MIN+MAX THRESHOLDS
# -----------------------------
# x-axis data = source raster
# y-axis data = reference raster
obs = src_on_ref.ravel()
sim = ref.ravel()

valid_mask = (~np.isnan(obs)) & (~np.isnan(sim))
valid_indices = np.flatnonzero(valid_mask)
obs_v = obs[valid_mask]
sim_v = sim[valid_mask]

# Apply BOTH max cutoffs on the overlap (evaluation window)
max_mask = (obs_v <= MAX_DEPTH_SRC) & (sim_v <= MAX_DEPTH_REF)
window_indices = valid_indices[max_mask]
obs_w = obs_v[max_mask]
sim_w = sim_v[max_mask]

# Apply MIN threshold on the overlap window
obs_bin = obs_w >= FLOOD_THRESHOLD
sim_bin = sim_w >= FLOOD_THRESHOLD

# =====================
# 8. Continuous validation set (common flooded cells)
# =====================

# Common flooded cells (>= threshold in both) within the evaluation window
common_flood_mask = obs_bin & sim_bin
obs_flood = obs_w[common_flood_mask]
sim_flood = sim_w[common_flood_mask]

print("\n-- Implemented thresholds min and max: --")
print(f"Flood threshold        : {FLOOD_THRESHOLD} m")
print(f"Max depth source (obs) : {MAX_DEPTH_SRC:.3f} m")
print(f"Max depth ref (sim)    : {MAX_DEPTH_REF:.3f} m")

print("\n-- Valid overlap cells AFTER implementing thresholds min and max: --")
print("Common-flooded pixels:", obs_flood.size)

if obs_flood.size == 0:
    raise RuntimeError(
        "No pixels satisfy common-flooded condition after cutoffs. "
        "Reduce FLOOD_THRESHOLD or increase MAX_DEPTH values, or check units."
    )

print("\n=== Basic stats on common flooded cells ===")
print(f"OBS ({src_name}) - min: {np.nanmin(obs_flood):.4f}, max: {np.nanmax(obs_flood):.4f}, mean: {np.nanmean(obs_flood):.4f}")
print(f"SIM ({ref_name}) - min: {np.nanmin(sim_flood):.4f}, max: {np.nanmax(sim_flood):.4f}, mean: {np.nanmean(sim_flood):.4f}")

# =====================
# 9. Continuous metrics (on common flooded cells)
# =====================

rmse_val = RMSE(obs_flood, sim_flood)
nrmse_val = nRMSE(obs_flood, sim_flood)
rrmse_val = rRMSE(obs_flood, sim_flood)   # already only on flooded pixels
rbias_val = rBIAS(obs_flood, sim_flood)
nse_val = NSE(obs_flood, sim_flood)
kge_val = kge(obs_flood, sim_flood)

print(f"\n=== Continuous Validation Results ({src_name} vs {ref_name}) ===")
print("Only cells flooded in BOTH maps (depth >= threshold, within depth window)")
print(f"RMSE   : {rmse_val:.4f} m")
print(f"nRMSE  : {nrmse_val:.4f} [-]")
print(f"rRMSE  : {rrmse_val:.4f} [-]")
print(f"rBIAS  : {rbias_val:.4f} [-]")
print(f"NSE    : {nse_val:.4f} [-]")
print(f"KGE    : {kge_val:.4f} [-]")

# =====================
# 10. Binary extent metrics (within evaluation window)
# =====================

TP = np.sum(sim_bin & obs_bin)
FP = np.sum(sim_bin & ~obs_bin)
FN = np.sum(~sim_bin & obs_bin)
TN = np.sum(~sim_bin & ~obs_bin)

def safe_div(num, den):
    return num / den if den != 0 else np.nan

precision = safe_div(TP, TP + FP)
recall = safe_div(TP, TP + FN)
f1_score = safe_div(2 * precision * recall, precision + recall) if not np.isnan(precision) and not np.isnan(recall) else np.nan
csi = safe_div(TP, TP + FP + FN)
bias_ext = safe_div(TP + FP, TP + FN)   # extent bias

# Cell area from transform (abs because y-scale is usually negative)
cell_area = abs(ref_transform.a * ref_transform.e)
A_obs = (TP + FN) * cell_area
A_mod = (TP + FP) * cell_area
diff_area = A_mod - A_obs
diff_area_ha = diff_area / 10000.0

print(f"\n=== Binary Extent Validation ({src_name} vs {ref_name}) ===")
print(f"Flood threshold: {FLOOD_THRESHOLD:.3f} m (within max-depth cutoffs)")
print(f"TP: {TP}, FP: {FP}, FN: {FN}, TN: {TN}")
print(f"Precision   : {precision:.4f} [-]")
print(f"Recall      : {recall:.4f} [-]")
print(f"F1-score    : {f1_score:.4f} [-]")
print(f"CSI         : {csi:.4f} [-]")
print(f"Extent BIAS : {bias_ext:.4f} [-]  (>1 overprediction, <1 underprediction)")
print(f"Observed flooded area    : {A_obs:.1f} m² ({A_obs/10000.0:.2f} ha)")
print(f"Model flooded area       : {A_mod:.1f} m² ({A_mod/10000.0:.2f} ha)")
print(f"Area difference (mod-obs): {diff_area:.1f} m² ({diff_area_ha:.2f} ha)")

# =====================
# 11 & 12. Combined Cluster & Suspicious Point Analysis
# =====================

# 1. Setup Thresholds
C0_ERR = (0.0, 0.2)  # Offset from 1:1 line [m]
C1_ERR = (0.2, 0.4)  # Offset from 1:1 line [m]
C2_ERR = (0.4, 1.5)  # Larger offset from 1:1 line [m]

# 2. Identify Points
# Get original flat indices for all common flooded points
scatter_indices = window_indices[common_flood_mask]
diff_flood = np.abs(sim_flood - obs_flood)

# Prepare lists for export
export_data = []

# Prepare Plotting Colors
plot_colors = np.full(obs_flood.shape, 'tab:blue', dtype=object)

for i, idx in enumerate(scatter_indices):
    depth_ref = sim_flood[i]
    depth_src = obs_flood[i]
    err = diff_flood[i]

    point_type = None
    color = 'tab:blue'

    # Check for Clusters (Difference-based)
    if C0_ERR[0] <= err < C0_ERR[1]:
        point_type = "Cluster_0"
        color = 'tab:blue'
    elif C1_ERR[0] <= err < C1_ERR[1]:
        point_type = "Cluster_1"
        color = 'orange'
    elif err >= C2_ERR[0]:
        point_type = "Cluster_2"
        color = 'red'

    # Check for Suspicious (Absolute depth-based)
    if depth_ref > SUSP_THRESHOLD_REF or depth_src > SUSP_THRESHOLD_SRC:
        point_type = "Suspicious"
        color = 'purple'

    # Update plotting color
    plot_colors[i] = color

    # If it's anything interesting, add to export list
    if point_type:
        r, c = np.unravel_index(idx, ref.shape)
        x, y = rasterio.transform.xy(ref_transform, r, c)
        export_data.append([x, y, depth_ref, depth_src, err, point_type])

# 3. Plotting
plt.figure(figsize=(8, 8))
plt.scatter(obs_flood, sim_flood, c=plot_colors, s=10, alpha=0.4, edgecolors='none')

# Visualizing the lines: y = x, y = x + b, y = x - b
max_val = max(np.nanmax(obs_flood), np.nanmax(sim_flood))
x_line = np.linspace(0, max_val, 100)

# Create the lines and store the handles for the legend
line1, = plt.plot(x_line, x_line, 'k--', alpha=0.8, label="1-1 line")
line2, = plt.plot(x_line, x_line + C0_ERR[1], 'tab:blue', linestyle=':', alpha=0.5, label="Threshold C0/C1")
plt.plot(x_line, x_line - C0_ERR[1], 'tab:blue', linestyle=':', alpha=0.5)
line3, = plt.plot(x_line, x_line + C1_ERR[1], 'orange', linestyle=':', alpha=0.5, label="Threshold C1/C2")
plt.plot(x_line, x_line - C1_ERR[1], 'orange', linestyle=':', alpha=0.5)

# Create dummy points for legend categories
p0 = plt.scatter([], [], c='tab:blue', s=20, label='Points C0')
p1 = plt.scatter([], [], c='orange', s=20, label='Points C1')
p2 = plt.scatter([], [], c='red', s=20, label='Points C2')
ps = plt.scatter([], [], c='purple', s=20, label='Suspicious Points')

# Define exact legend order
plt.legend(handles=[line1, line2, line3, p0, p1, p2, ps], loc='upper left', fontsize='small')

plt.xlabel(x_axis_label)
plt.ylabel(y_axis_label)
plt.title(f"Diagnostic Scatter: {src_name} vs {ref_name} – Common flooded cells\n({FLOOD_THRESHOLD:.2f}, N={obs_flood.size})")
plt.xlim(0.0, max_val)
plt.ylim(0.0, max_val)
plt.grid(True, alpha=0.2)
plt.savefig(scatter_output, dpi=300)
plt.show()

# 4. Export to CSV
with open(diagnostic_csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["x", "y", f"{ref_name}_m", f"{src_name}_m", "abs_diff_m", "point_type"])
    writer.writerows(export_data)

print(f"Exported {len(export_data)} points to: {diagnostic_csv_path}")