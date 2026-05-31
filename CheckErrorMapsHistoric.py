from pathlib import Path
import numpy as np
import rasterio
import geopandas as gpd
from rasterio.features import rasterize

# =============================================================================
# USER SETTINGS
# =============================================================================

# Folder containing prediction and reference rasters for historic events
RASTER_DIR = Path(r"C:\MasterThesis\MachineLearning\Check_ErrorMapsReal")

# Channel mask shapefile
CHANNEL_MASK_PATH = Path(r"C:\MasterThesis\MachineLearning\Channel_mask.shp")

# Historic event names
# Expected reference raster:
#   Raster_Hist_20150830_ref.tif
# Expected prediction raster:
#   Raster_Hist_20150830_pred.tif
EVENTS = [
    "Raster_Hist_20150830",
]

# Change this if your prediction file has another naming convention
REF_SUFFIX = "_ref.tif"
PRED_SUFFIX = "_pred.tif"

# Flood threshold [m]
FLOOD_THRESHOLD = 0.10

# Nodata value
NODATA_VALUE = -9999.0

# Output folders
OUT_DIR = RASTER_DIR / "error_maps"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MASKED_REF_DIR = RASTER_DIR / "masked_ref"
MASKED_REF_DIR.mkdir(parents=True, exist_ok=True)

COMMON_FLOODED_DIR = RASTER_DIR / "CommonFloodedCells"
COMMON_FLOODED_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# RASTER FUNCTIONS
# =============================================================================

def read_raster(path: Path):
    """
    Read a single-band raster and return array, profile and nodata value.
    """
    with rasterio.open(path) as src:
        array = src.read(1).astype(np.float32)
        profile = src.profile.copy()
        nodata = src.nodata

    return array, profile, nodata


def write_raster(
    path: Path,
    array: np.ndarray,
    profile: dict,
    nodata_value: float = NODATA_VALUE,
):
    """
    Write a single-band float32 raster.
    """
    profile_out = profile.copy()
    profile_out.update(
        dtype=rasterio.float32,
        count=1,
        nodata=nodata_value,
        compress="lzw",
    )

    with rasterio.open(path, "w", **profile_out) as dst:
        dst.write(array.astype(np.float32), 1)


def create_valid_mask(array: np.ndarray, nodata_value) -> np.ndarray:
    """
    Create a valid-data mask using finite values and nodata value.
    """
    valid_mask = np.isfinite(array)

    if nodata_value is not None:
        valid_mask &= array != nodata_value

    valid_mask &= array != NODATA_VALUE

    return valid_mask


# =============================================================================
# MASKING FUNCTIONS
# =============================================================================

def create_channel_mask(
    shapefile_path: Path,
    reference_profile: dict,
    raster_shape: tuple,
) -> np.ndarray:
    """
    Rasterize the channel mask shapefile to the raster grid.
    """
    channels = gpd.read_file(shapefile_path)

    raster_crs = reference_profile["crs"]

    if channels.crs != raster_crs:
        channels = channels.to_crs(raster_crs)

    geometries = [
        (geom, 1)
        for geom in channels.geometry
        if geom is not None and not geom.is_empty
    ]

    channel_mask = rasterize(
        geometries,
        out_shape=raster_shape,
        transform=reference_profile["transform"],
        fill=0,
        dtype="uint8",
    )

    return channel_mask.astype(bool)


def mask_reference_raster(
    event_name: str,
    ref: np.ndarray,
    ref_profile: dict,
    ref_nodata,
    channel_mask: np.ndarray,
) -> Path:
    """
    Apply the flood threshold, nodata mask and channel mask to the reference raster.

    Cells are set to nodata when:
    - they are original nodata;
    - they are not finite;
    - they are inside the channel mask;
    - their flood depth is <= FLOOD_THRESHOLD.
    """
    ref_masked = ref.copy().astype(np.float32)

    valid_ref = create_valid_mask(ref_masked, ref_nodata)

    zero_mask = ref_masked <= FLOOD_THRESHOLD

    ref_masked[~valid_ref | channel_mask | zero_mask] = NODATA_VALUE

    masked_ref_path = MASKED_REF_DIR / f"{event_name}_ref_masked.tif"

    write_raster(
        path=masked_ref_path,
        array=ref_masked,
        profile=ref_profile,
        nodata_value=NODATA_VALUE,
    )

    print(f"Saved masked reference raster: {masked_ref_path}")

    return masked_ref_path


# =============================================================================
# COMMON FLOODED CELLS AND ERROR MAPS
# =============================================================================

def create_common_flooded_cells_raster(
    event_name: str,
    pred: np.ndarray,
    pred_nodata,
    masked_ref: np.ndarray,
    masked_ref_nodata,
    reference_profile: dict,
) -> None:
    """
    Create a binary raster with cells flooded in both prediction and masked reference.

    Values:
        1.0      = flooded in both CNN prediction and ICM/reference raster
        -9999.0  = not common flooded cell / nodata
    """
    if pred.shape != masked_ref.shape:
        raise ValueError(
            f"Shape mismatch for {event_name}: "
            f"prediction shape {pred.shape}, masked reference shape {masked_ref.shape}"
        )

    valid_pred = create_valid_mask(pred, pred_nodata)
    valid_ref = create_valid_mask(masked_ref, masked_ref_nodata)

    pred_flooded = valid_pred & (pred > FLOOD_THRESHOLD)
    ref_flooded = valid_ref & (masked_ref > FLOOD_THRESHOLD)

    common_flooded_mask = pred_flooded & ref_flooded

    common_flooded_raster = np.full(
        pred.shape,
        NODATA_VALUE,
        dtype=np.float32,
    )

    common_flooded_raster[common_flooded_mask] = 1.0

    common_flooded_path = (
        COMMON_FLOODED_DIR / f"{event_name}_CommonFloodedCells.tif"
    )

    write_raster(
        path=common_flooded_path,
        array=common_flooded_raster,
        profile=reference_profile,
        nodata_value=NODATA_VALUE,
    )

    print(f"Saved common flooded cells raster: {common_flooded_path}")
    print(f"Number of common flooded cells for {event_name}: {np.sum(common_flooded_mask)}")


def create_error_maps(
    event_name: str,
    pred: np.ndarray,
    pred_nodata,
    masked_ref: np.ndarray,
    masked_ref_nodata,
    reference_profile: dict,
) -> None:
    """
    Create signed and absolute error maps.

    Signed error:
        error = prediction - masked reference

    Negative values indicate CNN underprediction.
    Positive values indicate CNN overprediction.
    """
    if pred.shape != masked_ref.shape:
        raise ValueError(
            f"Shape mismatch for {event_name}: "
            f"prediction shape {pred.shape}, masked reference shape {masked_ref.shape}"
        )

    valid_pred = create_valid_mask(pred, pred_nodata)
    valid_ref = create_valid_mask(masked_ref, masked_ref_nodata)

    # Error is calculated only where the reference is valid after masking.
    # This means only ICM/reference flooded cells above 0.10 m and outside channels.
    valid_error_mask = valid_pred & valid_ref

    signed_error = np.full(
        pred.shape,
        NODATA_VALUE,
        dtype=np.float32,
    )

    absolute_error = np.full(
        pred.shape,
        NODATA_VALUE,
        dtype=np.float32,
    )

    signed_error[valid_error_mask] = (
        pred[valid_error_mask] - masked_ref[valid_error_mask]
    )

    absolute_error[valid_error_mask] = np.abs(
        signed_error[valid_error_mask]
    )

    signed_error_path = OUT_DIR / f"{event_name}_signed_error.tif"
    absolute_error_path = OUT_DIR / f"{event_name}_absolute_error.tif"

    write_raster(
        path=signed_error_path,
        array=signed_error,
        profile=reference_profile,
        nodata_value=NODATA_VALUE,
    )

    write_raster(
        path=absolute_error_path,
        array=absolute_error,
        profile=reference_profile,
        nodata_value=NODATA_VALUE,
    )

    print(f"Saved signed error raster:   {signed_error_path}")
    print(f"Saved absolute error raster: {absolute_error_path}")


# =============================================================================
# MAIN PROCESSING FUNCTION
# =============================================================================

def process_historic_event(event_name: str) -> None:
    """
    Process one historic event.

    Expected input files:
        {event_name}_ref.tif
        {event_name}_pred.tif
    """
    ref_path = RASTER_DIR / f"{event_name}{REF_SUFFIX}"
    pred_path = RASTER_DIR / f"{event_name}{PRED_SUFFIX}"

    if not ref_path.exists():
        raise FileNotFoundError(f"Missing reference raster: {ref_path}")

    if not pred_path.exists():
        raise FileNotFoundError(f"Missing prediction raster: {pred_path}")

    print("\n" + "=" * 80)
    print(f"Processing event: {event_name}")
    print(f"Reference raster:  {ref_path}")
    print(f"Prediction raster: {pred_path}")

    ref, ref_profile, ref_nodata = read_raster(ref_path)
    pred, pred_profile, pred_nodata = read_raster(pred_path)

    if pred.shape != ref.shape:
        raise ValueError(
            f"Shape mismatch for {event_name}: "
            f"prediction shape {pred.shape}, reference shape {ref.shape}"
        )

    if pred_profile["transform"] != ref_profile["transform"]:
        print(
            "WARNING: Prediction and reference transforms are not identical. "
            "The script assumes both rasters are already aligned."
        )

    if pred_profile["crs"] != ref_profile["crs"]:
        print(
            "WARNING: Prediction and reference CRS are not identical. "
            "The script assumes both rasters are already aligned."
        )

    channel_mask = create_channel_mask(
        shapefile_path=CHANNEL_MASK_PATH,
        reference_profile=ref_profile,
        raster_shape=ref.shape,
    )

    masked_ref_path = mask_reference_raster(
        event_name=event_name,
        ref=ref,
        ref_profile=ref_profile,
        ref_nodata=ref_nodata,
        channel_mask=channel_mask,
    )

    masked_ref, masked_ref_profile, masked_ref_nodata = read_raster(masked_ref_path)

    create_common_flooded_cells_raster(
        event_name=event_name,
        pred=pred,
        pred_nodata=pred_nodata,
        masked_ref=masked_ref,
        masked_ref_nodata=masked_ref_nodata,
        reference_profile=ref_profile,
    )

    create_error_maps(
        event_name=event_name,
        pred=pred,
        pred_nodata=pred_nodata,
        masked_ref=masked_ref,
        masked_ref_nodata=masked_ref_nodata,
        reference_profile=ref_profile,
    )


def main() -> None:
    for event_name in EVENTS:
        process_historic_event(event_name)

    print("\nFinished creating masked reference rasters, common flooded cell rasters, and error maps.")


if __name__ == "__main__":
    main()