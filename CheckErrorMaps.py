from pathlib import Path
import numpy as np
import rasterio
import geopandas as gpd
from rasterio.features import rasterize

# === Folder containing prediction and reference rasters ===
RASTER_DIR = Path(r"C:\MasterThesis\MachineLearning\Check_ErrorMaps")

# === Channel mask shapefile ===
CHANNEL_MASK_PATH = Path(r"C:\MasterThesis\MachineLearning\Channel_mask.shp")

# === Output folder ===
OUT_DIR = RASTER_DIR / "error_maps"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# === Output folder for masked reference rasters ===
MASKED_REF_DIR = RASTER_DIR / "masked_ref"
MASKED_REF_DIR.mkdir(parents=True, exist_ok=True)

# === Output folder for common flooded cells ===
COMMON_FLOODED_DIR = RASTER_DIR / "CommenFloodedCells"
COMMON_FLOODED_DIR.mkdir(parents=True, exist_ok=True)

# === Representative test events ===
EVENTS = [
    "T100x1.10_MSRP",
    "T100x1.25_MDRP",
    "T10x1.40_MSRP",
    "T10x1.40_URP",
]

# === Flood threshold ===
FLOOD_THRESHOLD = 0.1

# === Nodata value ===
NODATA_VALUE = -9999.0

# Reads a raster and returns array and profile.
def read_raster(path: Path):
    with rasterio.open(path) as src:
        array = src.read(1).astype(np.float32)
        profile = src.profile.copy()
        nodata = src.nodata

    return array, profile, nodata

#write a single-band raster
def write_raster(path: Path, array: np.ndarray, profile: dict, nodata_value: float = NODATA_VALUE):
    profile_out = profile.copy()
    profile_out.update(
        dtype=rasterio.float32,
        count=1,
        nodata=nodata_value,
        compress="lzw"
    )

    with rasterio.open(path, "w", **profile_out) as dst:
        dst.write(array.astype(np.float32), 1)

def create_channel_mask(shapefile_path: Path, reference_profile: dict, raster_shape: tuple) -> np.ndarray:
    channels = gpd.read_file(shapefile_path)

    raster_crs = reference_profile["crs"]

    if channels.crs != raster_crs:
        channels = channels.to_crs(raster_crs)

    geometries = [(geom, 1) for geom in channels.geometry if geom is not None]

    channel_mask = rasterize(
        geometries,
        out_shape=raster_shape,
        transform=reference_profile["transform"],
        fill=0,
        dtype="uint8"
    )

    return channel_mask.astype(bool)

def mask_reference_raster(event_name: str, ref: np.ndarray, ref_profile: dict, channel_mask: np.ndarray):

    #nodata_value = -9999.0

    ref_masked = ref.copy().astype(np.float32)

    #zero_mask = ref_masked == 0

    #ZERO_THRESHOLD = 0.1
    zero_mask = ref_masked <= FLOOD_THRESHOLD
    
    ref_masked[channel_mask | zero_mask] = NODATA_VALUE

    masked_ref_path = MASKED_REF_DIR / f"{event_name}_ref_max_masked.tif"

    write_raster(
        masked_ref_path,
        ref_masked,
        ref_profile,
        nodata_value=NODATA_VALUE
    )

    print(f"Saved masked reference raster: {masked_ref_path}")

    return masked_ref_path

def create_common_flooded_cells_raster(
    event_name: str,
    pred: np.ndarray,
    pred_nodata,
    masked_ref: np.ndarray,
    masked_ref_nodata,
    reference_profile: dict
):
    """
    Values:
        1.0       = flooded in both prediction and reference
        -9999.0   = not common flooded cell / nodata
    """
    if pred.shape != masked_ref.shape:
        raise ValueError(
            f"Shape mismatch for {event_name}: "
            f"prediction shape {pred.shape}, masked reference shape {masked_ref.shape}"
        )

    valid_pred = np.isfinite(pred)
    valid_ref = np.isfinite(masked_ref)

    if pred_nodata is not None:
        valid_pred &= pred != pred_nodata

    if masked_ref_nodata is not None:
        valid_ref &= masked_ref != masked_ref_nodata

    pred_flooded = valid_pred & (pred > FLOOD_THRESHOLD)
    ref_flooded = valid_ref & (masked_ref > FLOOD_THRESHOLD)

    common_flooded_mask = pred_flooded & ref_flooded

    common_flooded_raster = np.full(pred.shape, NODATA_VALUE, dtype=np.float32)
    common_flooded_raster[common_flooded_mask] = 1.0

    common_flooded_path = COMMON_FLOODED_DIR / f"{event_name}_CommonFloodedCells.tif"

    write_raster(
        common_flooded_path,
        common_flooded_raster,
        reference_profile,
        nodata_value=NODATA_VALUE
    )

    print(f"Saved common flooded cells raster: {common_flooded_path}")
    print(f"Number of common flooded cells for {event_name}: {np.sum(common_flooded_mask)}")


def calculate_error_maps(event_name: str):

    pred_path = RASTER_DIR / f"{event_name}_pred_max.tif"
    ref_path = RASTER_DIR / f"{event_name}_ref_max.tif"

    if not pred_path.exists():
        raise FileNotFoundError(f"Missing prediction raster: {pred_path}")

    if not ref_path.exists():
        raise FileNotFoundError(f"Missing reference raster: {ref_path}")

    pred, pred_profile, pred_nodata = read_raster(pred_path)
    ref, ref_profile, ref_nodata = read_raster(ref_path)

    if pred.shape != ref.shape:
        raise ValueError(
            f"Shape mismatch for {event_name}: "
            f"prediction shape {pred.shape}, reference shape {ref.shape}"
        )

    channel_mask = create_channel_mask(
        shapefile_path=CHANNEL_MASK_PATH,
        reference_profile=ref_profile,
        raster_shape=ref.shape
    )

    masked_ref_path = mask_reference_raster(
        event_name=event_name,
        ref=ref,
        ref_profile=ref_profile,
        channel_mask=channel_mask
    )

    masked_ref, masked_ref_profile, masked_ref_nodata = read_raster(masked_ref_path)

    # Create raster with common flooded cells
    create_common_flooded_cells_raster(
        event_name=event_name,
        pred=pred,
        pred_nodata=pred_nodata,
        masked_ref=masked_ref,
        masked_ref_nodata=masked_ref_nodata,
        reference_profile=ref_profile
    )

    # Valid data mask
    valid_mask = np.isfinite(pred) & np.isfinite(ref)

    if pred_nodata is not None:
        valid_mask &= pred != pred_nodata

    if masked_ref_nodata is not None:
        valid_mask &= masked_ref != masked_ref_nodata

    signed_error = np.full(pred.shape, NODATA_VALUE, dtype=np.float32)
    absolute_error = np.full(pred.shape, NODATA_VALUE, dtype=np.float32)

    signed_error[valid_mask] = pred[valid_mask] - masked_ref[valid_mask]
    absolute_error[valid_mask] = np.abs(signed_error[valid_mask])

    signed_error_path = OUT_DIR / f"{event_name}_signed_error.tif"
    absolute_error_path = OUT_DIR / f"{event_name}_absolute_error.tif"

    write_raster(
        signed_error_path,
        signed_error,
        ref_profile,
        nodata_value=NODATA_VALUE
    )

    write_raster(
        absolute_error_path,
        absolute_error,
        ref_profile,
        nodata_value=NODATA_VALUE
    )

    print(f"Saved signed error raster:   {signed_error_path}")
    print(f"Saved absolute error raster: {absolute_error_path}")


def main():
    for event_name in EVENTS:
        calculate_error_maps(event_name)

    print("Finished creating all error rasters and common flooded cell rasters.")


if __name__ == "__main__":
    main()