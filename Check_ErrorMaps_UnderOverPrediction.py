from pathlib import Path
import numpy as np
import rasterio
import geopandas as gpd
from rasterio.features import rasterize


# ============================================================
# Paths
# ============================================================

RASTER_DIR = Path(r"C:\MasterThesis\MachineLearning\Check_ErrorMaps_OverUnderPrediction")
CHANNEL_MASK_PATH = Path(r"C:\MasterThesis\MachineLearning\Channel_mask.shp")

OUT_DIR = RASTER_DIR / "mean_signed_error_map"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Settings
# ============================================================

NODATA_VALUE = -9999.0
ZERO_THRESHOLD = 0.1


TEST_EVENTS = [
    "T100x1.10_FDRP",
    "T100x1.10_FSRP",
    "T100x1.10_MDRP",
    "T100x1.10_MSRP",
    "T100x1.10_RDRP",
    "T100x1.10_RSRP",
    "T100x1.10_URP",

    "T100x1.25_FDRP",
    "T100x1.25_FSRP",
    "T100x1.25_MDRP",
    "T100x1.25_MSRP",
    "T100x1.25_RDRP",
    "T100x1.25_RSRP",
    "T100x1.25_URP",

    "T10x1.40_FDRP",
    "T10x1.40_FSRP",
    "T10x1.40_MDRP",
    "T10x1.40_MSRP",
    "T10x1.40_RDRP",
    "T10x1.40_RSRP",
    "T10x1.40_URP",
]


# ============================================================
# Helper functions
# ============================================================

def read_raster(path: Path):
    with rasterio.open(path) as src:
        array = src.read(1).astype(np.float32)
        profile = src.profile.copy()
        nodata = src.nodata

    return array, profile, nodata


def write_raster(path: Path, array: np.ndarray, profile: dict, nodata_value: float):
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


def calculate_mean_signed_error():
    """
    Calculates the mean signed error raster over all test scenarios.

    signed error = prediction - masked reference

    Positive values = systematic overprediction
    Negative values = systematic underprediction
    """

    error_sum = None
    error_count = None
    output_profile = None
    channel_mask = None

    for event_name in TEST_EVENTS:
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

        if output_profile is None:
            output_profile = ref_profile.copy()

        if error_sum is None:
            error_sum = np.zeros(ref.shape, dtype=np.float64)
            error_count = np.zeros(ref.shape, dtype=np.uint16)

        if channel_mask is None:
            channel_mask = create_channel_mask(
                shapefile_path=CHANNEL_MASK_PATH,
                reference_profile=ref_profile,
                raster_shape=ref.shape
            )

        ref_masked = ref.copy().astype(np.float32)

        zero_mask = ref_masked <= ZERO_THRESHOLD
        ref_masked[channel_mask | zero_mask] = NODATA_VALUE

        valid_mask = np.isfinite(pred) & np.isfinite(ref_masked)
        valid_mask &= ref_masked != NODATA_VALUE

        if pred_nodata is not None:
            valid_mask &= pred != pred_nodata

        if ref_nodata is not None:
            valid_mask &= ref != ref_nodata

        signed_error = pred - ref_masked

        error_sum[valid_mask] += signed_error[valid_mask]
        error_count[valid_mask] += 1

        print(f"Processed: {event_name}")

    mean_signed_error = np.full(error_sum.shape, NODATA_VALUE, dtype=np.float32)

    valid_mean_mask = error_count > 0
    mean_signed_error[valid_mean_mask] = (
        error_sum[valid_mean_mask] / error_count[valid_mean_mask]
    ).astype(np.float32)

    output_path = OUT_DIR / "mean_signed_error_test_scenarios.tif"

    write_raster(
        output_path,
        mean_signed_error,
        output_profile,
        nodata_value=NODATA_VALUE
    )

    print(f"Saved mean signed error raster: {output_path}")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    calculate_mean_signed_error()