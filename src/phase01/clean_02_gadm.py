r"""
Step 2: Clean, dissolve, and verify GADM v4.1 Level 2 (Districts) and Level 3 (Sub-Districts).

Sources (Read-Only):
  Global Administrative Areas (GADM) v4.1 - India Level 2 & Level 3
  1. D:\6sdg6\data\raw\gadm\gadm41_IND_2.json
  2. D:\6sdg6\data\raw\gadm\gadm41_IND_3.json

Outputs:
  1. D:\6sdg6\data\interim\gadm41_ind2_districts_clean.gpkg            (primary dissolved polygons)
  2. D:\6sdg6\data\interim\gadm41_ind2_districts_clean.csv             (primary district metadata & centroids)
  3. D:\6sdg6\data\interim\gadm41_ind3_subdistricts_lookup.csv         (primary sub-district locality lookup)
  4. D:\6sdg6\cleaned_datasets\gadm41_ind2_districts_clean.gpkg        (backup spatial file)
  5. D:\6sdg6\cleaned_datasets\gadm41_ind2_districts_clean.csv         (backup CSV for inspection)
  6. D:\6sdg6\cleaned_datasets\gadm41_ind3_subdistricts_lookup.csv     (backup CSV for inspection)
  7. D:\6sdg6\audits\step02_gadm_dissolve_and_name_audit.csv           (merged border polygons & name fixes)
  8. D:\6sdg6\audits\step02_gadm_audit.json                            (versioning & validation metadata)
"""

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.validation import make_valid

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config  # noqa: E402


STATE_NAME_MAP = {
    "AndamanandNicobar": "Andaman and Nicobar Islands",
    "AndhraPradesh": "Andhra Pradesh",
    "ArunachalPradesh": "Arunachal Pradesh",
    "Assam": "Assam",
    "Bihar": "Bihar",
    "Chandigarh": "Chandigarh",
    "Chhattisgarh": "Chhattisgarh",
    "DadraandNagarHaveli": "Dadra and Nagar Haveli",
    "DamanandDiu": "Daman and Diu",
    "Goa": "Goa",
    "Gujarat": "Gujarat",
    "Haryana": "Haryana",
    "HimachalPradesh": "Himachal Pradesh",
    "JammuandKashmir": "Jammu and Kashmir",
    "Jharkhand": "Jharkhand",
    "Karnataka": "Karnataka",
    "Kerala": "Kerala",
    "Lakshadweep": "Lakshadweep",
    "MadhyaPradesh": "Madhya Pradesh",
    "Maharashtra": "Maharashtra",
    "Manipur": "Manipur",
    "Meghalaya": "Meghalaya",
    "Mizoram": "Mizoram",
    "NCTofDelhi": "NCT of Delhi",
    "Nagaland": "Nagaland",
    "Odisha": "Odisha",
    "Puducherry": "Puducherry",
    "Punjab": "Punjab",
    "Rajasthan": "Rajasthan",
    "Sikkim": "Sikkim",
    "TamilNadu": "Tamil Nadu",
    "Telangana": "Telangana",
    "Tripura": "Tripura",
    "UttarPradesh": "Uttar Pradesh",
    "Uttarakhand": "Uttarakhand",
    "WestBengal": "West Bengal",
}


def load_gadm_json(path: Path) -> gpd.GeoDataFrame:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return gpd.GeoDataFrame.from_features(data["features"], crs=config.GEOGRAPHIC_CRS)


def clean_gadm_name(val) -> str:
    if val is None or str(val).strip() in ("", "NA", "NaN", "nan", "None"):
        return ""
    s = str(val).strip()
    # Handle glued lowercase 'and' / 'of' before capital letters first
    s = re.sub(r"([a-z])and([A-Z])", r"\1 and \2", s)
    s = re.sub(r"([a-z])of([A-Z])", r"\1 of \2", s)
    # Split CamelCase (e.g., EastGodavari -> East Godavari)
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    # Normalize '&' spacing
    s = re.sub(r"\s*&\s*", " & ", s)
    return re.sub(r"\s+", " ", s).strip()


def agg_unique(series: pd.Series) -> str:
    vals = [
        str(v).strip()
        for v in series
        if pd.notna(v) and str(v).strip() not in ("", "NA", "NaN", "nan", "None")
    ]
    return "; ".join(dict.fromkeys(vals))


def main() -> None:
    l2_path = config.GADM_L2_RAW
    l3_path = config.GADM_L3_RAW

    print("=== STEP 2: CLEANING & DISSOLVING GADM v4.1 LEVEL 2 & LEVEL 3 ===")
    print(f"Source L2 (read-only): {l2_path}")
    print(f"Source L3 (read-only): {l3_path}")

    for p in (l2_path, l3_path):
        if not p.is_file():
            print(f"[FAIL] Missing required GADM file: {p}")
            sys.exit(1)

    # -------------------------------------------------------------------------
    # PART A: GADM LEVEL 2 (DISTRICT POLYGONS)
    # -------------------------------------------------------------------------
    gdf2_raw = load_gadm_json(l2_path)
    print(f"Raw GADM L2 features: {len(gdf2_raw)} | Columns: {len(gdf2_raw.columns)}")
    assert len(gdf2_raw) == 676, f"Expected 676 raw L2 features, got {len(gdf2_raw)}"

    invalid_l2_before = int((~gdf2_raw.is_valid).sum())
    gdf2_raw["geometry"] = gdf2_raw["geometry"].apply(
        lambda g: make_valid(g) if not g.is_valid else g
    )
    assert int((~gdf2_raw.is_valid).sum()) == 0, "Invalid geometries remain in GADM L2!"
    assert int(gdf2_raw.is_empty.sum()) == 0, "Empty geometries found in GADM L2!"

    gdf2_raw["GADM_State_Raw"] = gdf2_raw["NAME_1"].astype(str).str.strip()
    gdf2_raw["GADM_District_Raw"] = gdf2_raw["NAME_2"].astype(str).str.strip()

    unmapped_states = set(gdf2_raw["GADM_State_Raw"].unique()) - set(STATE_NAME_MAP.keys())
    assert not unmapped_states, f"Unmapped GADM states: {unmapped_states}"

    gdf2_raw["State_Name_GADM"] = gdf2_raw["GADM_State_Raw"].map(STATE_NAME_MAP)
    gdf2_raw["District_Name_GADM"] = gdf2_raw["GADM_District_Raw"].apply(clean_gadm_name)
    gdf2_raw["Varname_2_Clean"] = gdf2_raw["VARNAME_2"].apply(clean_gadm_name)

    # Dissolve split border-zone polygons (Z01, Z04, Z05, Z07, Z09) sharing (State_Name_GADM, District_Name_GADM)
    dissolved2 = (
        gdf2_raw.dissolve(
            by=["State_Name_GADM", "District_Name_GADM"],
            as_index=False,
            aggfunc={
                "GID_2": agg_unique,
                "GID_0": agg_unique,
                "GID_1": agg_unique,
                "GADM_State_Raw": agg_unique,
                "GADM_District_Raw": agg_unique,
                "Varname_2_Clean": agg_unique,
                "ENGTYPE_2": agg_unique,
                "HASC_2": agg_unique,
            },
        )
        .sort_values(["State_Name_GADM", "District_Name_GADM"])
        .reset_index(drop=True)
    )

    dissolved2["Polygon_Count_Merged"] = (dissolved2["GID_2"].str.count(";") + 1).astype("int64")
    dissolved2["GADM_District_ID"] = [
        f"GADM2_{i + 1:03d}" for i in range(len(dissolved2))
    ]

    # Compute projected centroids in EPSG:7755 (metres) and geographic centroids in EPSG:4326
    proj2 = dissolved2.to_crs(config.PROJECTED_CRS)
    proj_centroids = proj2.geometry.centroid
    geo_centroids = proj_centroids.to_crs(config.GEOGRAPHIC_CRS)

    dissolved2["Centroid_X_7755"] = proj_centroids.x.round(3)
    dissolved2["Centroid_Y_7755"] = proj_centroids.y.round(3)
    dissolved2["Centroid_Lon"] = geo_centroids.x.round(6)
    dissolved2["Centroid_Lat"] = geo_centroids.y.round(6)
    dissolved2["Area_SqKm"] = (proj2.geometry.area / 1_000_000.0).round(3)

    L2_COLS = [
        "GADM_District_ID",
        "State_Name_GADM",
        "District_Name_GADM",
        "Varname_2_Clean",
        "GID_2",
        "GID_1",
        "GID_0",
        "GADM_State_Raw",
        "GADM_District_Raw",
        "ENGTYPE_2",
        "HASC_2",
        "Polygon_Count_Merged",
        "Centroid_X_7755",
        "Centroid_Y_7755",
        "Centroid_Lon",
        "Centroid_Lat",
        "Area_SqKm",
        "geometry",
    ]
    dissolved2 = dissolved2[L2_COLS]

    # Hard Validation Gates for GADM L2
    assert len(dissolved2) == 666, f"Expected 666 dissolved L2 districts, got {len(dissolved2)}"
    assert dissolved2["State_Name_GADM"].nunique() == 36, "Expected 36 States/UTs in GADM L2"
    assert not dissolved2.duplicated(subset=["State_Name_GADM", "District_Name_GADM"]).any(), (
        "Duplicate (State_Name_GADM, District_Name_GADM) remain after dissolve!"
    )
    assert int((~dissolved2.is_valid).sum()) == 0, "Invalid geometries after dissolve!"
    assert int(dissolved2.is_empty.sum()) == 0, "Empty geometries after dissolve!"
    merged_border_count = int((dissolved2["Polygon_Count_Merged"] > 1).sum())
    assert merged_border_count == 9, f"Expected 9 merged border districts, got {merged_border_count}"

    # -------------------------------------------------------------------------
    # PART B: GADM LEVEL 3 (SUB-DISTRICT / TALUK LOCALITY LOOKUP)
    # -------------------------------------------------------------------------
    gdf3_raw = load_gadm_json(l3_path)
    print(f"Raw GADM L3 features: {len(gdf3_raw)} | Columns: {len(gdf3_raw.columns)}")
    assert len(gdf3_raw) == 2347, f"Expected 2,347 raw L3 features, got {len(gdf3_raw)}"

    gdf3_raw["GADM_State_Raw"] = gdf3_raw["NAME_1"].astype(str).str.strip()
    gdf3_raw["GADM_District_Raw"] = gdf3_raw["NAME_2"].astype(str).str.strip()
    gdf3_raw["GADM_Subdistrict_Raw"] = gdf3_raw["NAME_3"].astype(str).str.strip()

    # Filter out 'n.a.(...)' placeholder entries (147 rows)
    is_na3 = gdf3_raw["GADM_Subdistrict_Raw"].str.lower().str.startswith("n.a.")
    na3_dropped_count = int(is_na3.sum())
    valid3 = gdf3_raw[~is_na3].copy()

    valid3["State_Name_GADM"] = valid3["GADM_State_Raw"].map(STATE_NAME_MAP)
    valid3["District_Name_GADM"] = valid3["GADM_District_Raw"].apply(clean_gadm_name)
    valid3["Subdistrict_Name_GADM"] = valid3["GADM_Subdistrict_Raw"].apply(clean_gadm_name)
    valid3["Varname_3_Clean"] = valid3["VARNAME_3"].apply(clean_gadm_name)

    l3_lookup = (
        valid3.groupby(
            ["State_Name_GADM", "District_Name_GADM", "Subdistrict_Name_GADM"],
            as_index=False,
        )
        .agg(
            {
                "GID_3": agg_unique,
                "GID_2": agg_unique,
                "GADM_State_Raw": agg_unique,
                "GADM_District_Raw": agg_unique,
                "GADM_Subdistrict_Raw": agg_unique,
                "Varname_3_Clean": agg_unique,
                "ENGTYPE_3": agg_unique,
            }
        )
        .sort_values(["State_Name_GADM", "District_Name_GADM", "Subdistrict_Name_GADM"])
        .reset_index(drop=True)
    )

    l2_id_map = dissolved2[["State_Name_GADM", "District_Name_GADM", "GADM_District_ID"]]
    l3_lookup = l3_lookup.merge(
        l2_id_map,
        on=["State_Name_GADM", "District_Name_GADM"],
        how="left",
        validate="many_to_one",
    )
    assert l3_lookup["GADM_District_ID"].isna().sum() == 0, "Orphaned L3 sub-districts found!"

    L3_COLS = [
        "GADM_District_ID",
        "State_Name_GADM",
        "District_Name_GADM",
        "Subdistrict_Name_GADM",
        "Varname_3_Clean",
        "GID_3",
        "GID_2",
        "GADM_Subdistrict_Raw",
        "ENGTYPE_3",
    ]
    l3_lookup = l3_lookup[L3_COLS]

    assert len(l3_lookup) == 2190, f"Expected 2,190 unique named L3 sub-districts, got {len(l3_lookup)}"
    assert int(
        l3_lookup[
            ["GADM_District_ID", "State_Name_GADM", "District_Name_GADM", "Subdistrict_Name_GADM"]
        ].isna().sum().sum()
    ) == 0

    # -------------------------------------------------------------------------
    # PART C: SAVE OUTPUTS (GPKG + CSV) & AUDIT LOGS
    # -------------------------------------------------------------------------
    interim_gpkg = config.INTERIM_DIR / "gadm41_ind2_districts_clean.gpkg"
    interim_l2_csv = config.INTERIM_DIR / "gadm41_ind2_districts_clean.csv"
    interim_l3_csv = config.INTERIM_DIR / "gadm41_ind3_subdistricts_lookup.csv"

    backup_gpkg = config.CLEANED_BACKUP_DIR / "gadm41_ind2_districts_clean.gpkg"
    backup_l2_csv = config.CLEANED_BACKUP_DIR / "gadm41_ind2_districts_clean.csv"
    backup_l3_csv = config.CLEANED_BACKUP_DIR / "gadm41_ind3_subdistricts_lookup.csv"

    dissolved2.to_file(interim_gpkg, driver="GPKG")
    dissolved2.to_file(backup_gpkg, driver="GPKG")

    l2_no_geom = pd.DataFrame(dissolved2.drop(columns=["geometry"]))
    l2_no_geom.to_csv(interim_l2_csv, index=False, encoding="utf-8")
    l2_no_geom.to_csv(backup_l2_csv, index=False, encoding="utf-8")

    l3_lookup.to_csv(interim_l3_csv, index=False, encoding="utf-8")
    l3_lookup.to_csv(backup_l3_csv, index=False, encoding="utf-8")

    audit_rows = l2_no_geom[
        (l2_no_geom["Polygon_Count_Merged"] > 1)
        | (l2_no_geom["District_Name_GADM"] != l2_no_geom["GADM_District_Raw"])
    ][
        [
            "GADM_District_ID",
            "State_Name_GADM",
            "District_Name_GADM",
            "GADM_District_Raw",
            "GID_2",
            "GID_0",
            "Polygon_Count_Merged",
        ]
    ].copy()
    audit_csv_path = config.AUDITS_DIR / "step02_gadm_dissolve_and_name_audit.csv"
    audit_rows.to_csv(audit_csv_path, index=False, encoding="utf-8")

    audit_meta = {
        "output_names": [
            "gadm41_ind2_districts_clean.gpkg",
            "gadm41_ind2_districts_clean.csv",
            "gadm41_ind3_subdistricts_lookup.csv",
        ],
        "processing_phase": "Phase 1 - Step 2 (GADM v4.1 Level 2 & Level 3 Cleaning)",
        "source_datasets": [str(l2_path), str(l3_path)],
        "source_authority": "Global Administrative Areas (GADM) v4.1",
        "processing_date_utc": datetime.now(timezone.utc).isoformat(),
        "crs_geographic": config.GEOGRAPHIC_CRS,
        "crs_projected_centroids": config.PROJECTED_CRS,
        "gadm_l2_raw_features": int(len(gdf2_raw)),
        "gadm_l2_cleaned_districts": int(len(dissolved2)),
        "gadm_l2_merged_border_districts": merged_border_count,
        "gadm_l2_invalid_geometries_repaired": invalid_l2_before,
        "gadm_l3_raw_features": int(len(gdf3_raw)),
        "gadm_l3_na_placeholders_removed": na3_dropped_count,
        "gadm_l3_cleaned_unique_subdistricts": int(len(l3_lookup)),
        "completion_status": "PASSED",
        "data_quality_warnings": [
            "GADM v4.1 geometries are linked to Census 2011 district keys via crosswalk (Step 4) and must not be described as official Census polygons.",
            "GADM v4.1 already separates Telangana from Andhra Pradesh, whereas Ladakh remains inside Jammu and Kashmir.",
        ],
    }
    audit_json_path = config.AUDITS_DIR / "step02_gadm_audit.json"
    audit_json_path.write_text(json.dumps(audit_meta, indent=2), encoding="utf-8")

    print("\n=== STEP 2 VALIDATION SUMMARY ===")
    print(f"  [PASS] GADM L2 polygons: {len(gdf2_raw)} raw -> {len(dissolved2)} unique dissolved districts (36 States/UTs)")
    print(f"  [PASS] Dissolved split border-zone districts: {merged_border_count} districts (19 polygons -> 9 districts)")
    print("  [PASS] Geometry validity: 0 invalid, 0 empty polygons")
    print(f"  [PASS] Projected centroids calculated in {config.PROJECTED_CRS} (metres)")
    print(f"  [PASS] GADM L3 sub-districts: {len(gdf3_raw)} raw -> {len(l3_lookup)} unique named sub-districts ({na3_dropped_count} 'n.a.' removed)")
    print("\nSaved Files:")
    print(f"  Primary GPKG:    {interim_gpkg}")
    print(f"  Primary L2 CSV:  {interim_l2_csv}")
    print(f"  Primary L3 CSV:  {interim_l3_csv}")
    print(f"  Backup folder:   {config.CLEANED_BACKUP_DIR}")
    print(f"  Audit logs:      {audit_csv_path} & {audit_json_path}")
    print("\nPreview GADM L2 (First 5 rows, non-geometry):")
    print(
        l2_no_geom[
            ["GADM_District_ID", "State_Name_GADM", "District_Name_GADM", "Polygon_Count_Merged", "Centroid_Lon", "Centroid_Lat", "Area_SqKm"]
        ].head(5).to_string(index=False)
    )
    print("\nPreview GADM L3 (First 5 rows):")
    print(
        l3_lookup[
            ["GADM_District_ID", "State_Name_GADM", "District_Name_GADM", "Subdistrict_Name_GADM", "ENGTYPE_3"]
        ].head(5).to_string(index=False)
    )
    print("\nVERDICT: STEP 2 PASSED 100%!")


if __name__ == "__main__":
    main()