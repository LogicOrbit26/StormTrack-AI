
import os
import numpy as np
import pandas as pd
import rasterio

from rasterio.mask import mask
from shapely.geometry import Point, mapping, box
from shapely.ops import transform
from pyproj import CRS, Transformer


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

TRACK_CSV = os.path.join(
    PROJECT_ROOT,
    "ml_engine",
    "dataset",
    "processed",
    "historical_track_matches.csv"
)

POPULATION_DIR = os.path.join(
    PROJECT_ROOT,
    "ml_engine",
    "dataset",
    "population"
)

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")

OUTPUT_CSV = os.path.join(
    OUTPUT_DIR,
    "population_exposure.csv"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# POPULATION RASTER FILES
# ============================================================

RASTERS_BY_YEAR = {
    2007: [
        "ind_ppp_2007_1km_Aggregated.tif",
        "irn_ppp_2007_1km_Aggregated.tif",
        "omn_ppp_2007_1km_Aggregated.tif",
        "pak_ppp_2007_1km_Aggregated.tif",
    ],

    2008: [
        "ind_ppp_2008_1km_Aggregated.tif",
        "mmr_ppp_2008_1km_Aggregated.tif",
        "bgd_ppp_2008_1km_Aggregated.tif",
    ]
}

RADII_KM = [50, 100, 200]


# ============================================================
# CREATE ACCURATE CIRCULAR BUFFER
# ============================================================

def create_circle(lon, lat, radius_km):

    # Local Azimuthal Equidistant projection.
    # Distances from the cyclone centre are measured in metres.

    local_crs = CRS.from_proj4(
        f"+proj=aeqd +lat_0={lat} +lon_0={lon} "
        "+datum=WGS84 +units=m +no_defs"
    )

    geographic_crs = CRS.from_epsg(4326)

    forward = Transformer.from_crs(
        geographic_crs,
        local_crs,
        always_xy=True
    )

    backward = Transformer.from_crs(
        local_crs,
        geographic_crs,
        always_xy=True
    )

    centre_x, centre_y = forward.transform(lon, lat)

    circle_projected = Point(
        centre_x,
        centre_y
    ).buffer(radius_km * 1000, resolution=64)

    circle_geographic = transform(
        backward.transform,
        circle_projected
    )

    return circle_geographic


# ============================================================
# CALCULATE POPULATION INSIDE CIRCLE
# ============================================================

def calculate_population(lon, lat, year, radius_km):

    circle = create_circle(
        lon,
        lat,
        radius_km
    )

    raster_files = RASTERS_BY_YEAR.get(year, [])

    total_population = 0.0
    valid_pixel_count = 0
    intersecting_raster_count = 0

    for filename in raster_files:

        raster_path = os.path.join(
            POPULATION_DIR,
            filename
        )

        if not os.path.exists(raster_path):
            continue

        try:

            with rasterio.open(raster_path) as src:

                raster_bounds = box(*src.bounds)

                # Convert the circle into this raster's CRS.
                transformer = Transformer.from_crs(
                    "EPSG:4326",
                    src.crs,
                    always_xy=True
                )

                raster_circle = transform(
                    transformer.transform,
                    circle
                )

                if not raster_circle.intersects(raster_bounds):
                    continue

                intersecting_raster_count += 1

                # Extract only pixels inside the circular geometry.
                image, _ = mask(
                    src,
                    [mapping(raster_circle)],
                    crop=True,
                    filled=False,
                    all_touched=False
                )

                values = image[0]

                valid_values = values.compressed()

                if len(valid_values) == 0:
                    continue

                # Ignore invalid values and negative population values.
                valid_values = valid_values[
                    np.isfinite(valid_values)
                    & (valid_values >= 0)
                ]

                if len(valid_values) == 0:
                    continue

                total_population += float(
                    np.sum(valid_values, dtype=np.float64)
                )

                valid_pixel_count += len(valid_values)

        except ValueError:
            # No overlapping pixels in this raster.
            continue

        except Exception as error:
            print(
                f"Warning: {filename}, "
                f"{radius_km} km: {error}"
            )

    if valid_pixel_count == 0:
        population = np.nan
        status = (
            "no_raster_intersection"
            if intersecting_raster_count == 0
            else "no_valid_population_pixels"
        )

    else:
        population = total_population

        if total_population == 0:
            status = "valid_zero_population"
        else:
            status = "population_data_available"

    return {
        f"population_{radius_km}km": population,
        f"valid_pixels_{radius_km}km": valid_pixel_count,
        f"intersecting_rasters_{radius_km}km":
            intersecting_raster_count,
        f"status_{radius_km}km": status
    }


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    print("=" * 65)
    print("STORMTRACK-AI POPULATION EXPOSURE ANALYSIS")
    print("=" * 65)

    if not os.path.exists(TRACK_CSV):
        raise FileNotFoundError(
            f"Historical track CSV not found: {TRACK_CSV}"
        )

    df = pd.read_csv(TRACK_CSV)

    required_columns = [
        "observation_time",
        "storm",
        "LAT",
        "LON"
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    df["observation_time"] = pd.to_datetime(
        df["observation_time"],
        format="mixed",
        errors="coerce",
        utc=True
    )

    df["LAT"] = pd.to_numeric(
        df["LAT"],
        errors="coerce"
    )

    df["LON"] = pd.to_numeric(
        df["LON"],
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "observation_time",
            "LAT",
            "LON"
        ]
    ).copy()

    results = []

    total = len(df)

    for index, row in df.iterrows():

        lat = float(row["LAT"])
        lon = float(row["LON"])

        year = int(
            row["observation_time"].year
        )

        result = row.to_dict()

        print(
            f"\nProcessing {row['storm']} | "
            f"{row['observation_time']} "
            f"({len(results) + 1}/{total})"
        )

        for radius in RADII_KM:

            exposure = calculate_population(
                lon,
                lat,
                year,
                radius
            )

            result.update(exposure)

            print(
                f"  {radius} km: "
                f"{exposure[f'population_{radius}km']} "
                f"| {exposure[f'status_{radius}km']}"
            )

        results.append(result)

    output_df = pd.DataFrame(results)

    output_df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    print("\n" + "=" * 65)
    print("POPULATION EXPOSURE SUMMARY")
    print("=" * 65)

    print("\nStorm observation counts:")
    print(output_df["storm"].value_counts())

    for radius in RADII_KM:

        column = f"population_{radius}km"
        status_column = f"status_{radius}km"

        print(f"\n{radius} KM BUFFER")

        print(
            "Observations with population data:",
            output_df[column].notna().sum()
        )

        print(
            "Observations without valid data:",
            output_df[column].isna().sum()
        )

        print(
            "Average population where data is available:",
            output_df[column].mean()
        )

        print("\nCoverage status:")
        print(output_df[status_column].value_counts())

    print("\n" + "=" * 65)
    print("POPULATION EXPOSURE ANALYSIS COMPLETED")
    print("=" * 65)

    print(f"\nOutput saved to:\n{OUTPUT_CSV}")


if __name__ == "__main__":
    main()
