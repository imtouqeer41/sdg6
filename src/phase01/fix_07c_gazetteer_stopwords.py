import json
import re
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CLEANED_DIR = PROJECT_ROOT / "cleaned_datasets"

STOP_TOKENS = {
    "INDUSTRIAL", "TOWNSHIP", "ESTATE", "PROJECT", "COLONY", "AREA", "CAMP",
    "RAILWAY", "CANTONMENT", "FOREST", "VALLEY", "HILL", "HILLS", "LAKE",
    "WATER", "WORKS", "PLANT", "MILL", "MILLS", "MINE", "MINES", "PORT",
    "BEACH", "GARDEN", "PARK", "MARKET", "BAZAR", "BAZAAR", "CHOWK", "GHAT",
    "BRIDGE", "BARRAGE", "DAM", "WEIR", "CANAL", "NALLAH", "NALA", "RIVER",
    "DIST", "DISTRICT", "TOWN", "CITY", "VILLAGE", "GRAM", "PANCHAYAT"
}


def clean_str(val):
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    return " ".join(str(val).replace("\xa0", " ").split()).strip()


def main():
    phys_path = PROCESSED_DIR / "nwmp_physical_stations.csv"
    master_path = PROCESSED_DIR / "nwmp_station_year_master.csv"

    phys = pd.read_csv(phys_path, dtype=str).fillna("")
    master = pd.read_csv(master_path, dtype={"station_code": str, "year": int, "State_Code": str, "District_Code": str})

    fixed_count = 0
    for idx, r in phys.iterrows():
        if r["mapping_status"] != "RESOLVED":
            continue
        tok = clean_str(r["matched_token"]).upper()
        loc = clean_str(r["all_location_aliases"]).upper()
        river = clean_str(r["canonical_river_name"]).upper()

        if tok in STOP_TOKENS:
            if r["canonical_state_name"] == "ODISHA" and "PARADEEP" in loc:
                phys.at[idx, "State_Code"] = "21"
                phys.at[idx, "District_Code"] = "380"
                phys.at[idx, "Census_State_Name"] = "ODISHA"
                phys.at[idx, "Census_District_Name"] = "JAGATSINGHAPUR"
                phys.at[idx, "match_tier"] = "TIER1B_CURATED_VARIANT_DAM"
                phys.at[idx, "matched_token"] = "PARADEEP"
                fixed_count += 1
            else:
                phys.at[idx, "State_Code"] = ""
                phys.at[idx, "District_Code"] = ""
                phys.at[idx, "Census_State_Name"] = ""
                phys.at[idx, "Census_District_Name"] = ""
                phys.at[idx, "GADM_GID_2"] = ""
                phys.at[idx, "mapping_status"] = "UNRESOLVED"
                phys.at[idx, "match_tier"] = "UNMATCHED_TEXT"
                phys.at[idx, "matched_token"] = ""
                fixed_count += 1

        elif tok and river and tok == river and f"RIVER {tok}" in loc:
            if r["canonical_state_name"] == "GUJARAT" and "PANETHA" in loc:
                phys.at[idx, "State_Code"] = "24"
                phys.at[idx, "District_Code"] = "488"
                phys.at[idx, "Census_State_Name"] = "GUJARAT"
                phys.at[idx, "Census_District_Name"] = "BHARUCH"
                phys.at[idx, "match_tier"] = "TIER1B_CURATED_VARIANT_DAM"
                phys.at[idx, "matched_token"] = "PANETHA"
                fixed_count += 1
            else:
                phys.at[idx, "State_Code"] = ""
                phys.at[idx, "District_Code"] = ""
                phys.at[idx, "Census_State_Name"] = ""
                phys.at[idx, "Census_District_Name"] = ""
                phys.at[idx, "GADM_GID_2"] = ""
                phys.at[idx, "mapping_status"] = "UNRESOLVED"
                phys.at[idx, "match_tier"] = "UNMATCHED_TEXT"
                phys.at[idx, "matched_token"] = ""
                fixed_count += 1

    cw = pd.read_csv(CLEANED_DIR / "census2011_gadm41_district_crosswalk.csv", dtype=str)
    cw["State_Code"] = cw["State_Code"].str.zfill(2)
    cw["District_Code"] = cw["District_Code"].str.zfill(3)
    gid_map = cw.drop_duplicates(["State_Code", "District_Code"]).set_index(["State_Code", "District_Code"])["GID_2"].to_dict()
    for idx, r in phys.iterrows():
        if r["mapping_status"] == "RESOLVED":
            sc = r["State_Code"].zfill(2)
            dc = r["District_Code"].zfill(3)
            phys.at[idx, "State_Code"] = sc
            phys.at[idx, "District_Code"] = dc
            if (sc, dc) in gid_map:
                phys.at[idx, "GADM_GID_2"] = gid_map[(sc, dc)]

    map_cols = [
        "station_code", "State_Code", "District_Code",
        "Census_State_Name", "Census_District_Name",
        "GADM_GID_2", "mapping_status", "match_tier"
    ]
    master = master.drop(columns=[c for c in map_cols if c != "station_code" and c in master.columns])
    master = master.merge(phys[map_cols], on="station_code", how="left")

    phys.to_csv(phys_path, index=False, encoding="utf-8")
    master.to_csv(master_path, index=False, encoding="utf-8")
    master.to_csv(CLEANED_DIR / "nwmp_station_year_master.csv", index=False, encoding="utf-8")

    n_res = int((phys["mapping_status"] == "RESOLVED").sum())
    print(f"Surgical stopword/river collision check complete: {fixed_count} rows refined.")
    print(f"Final verified resolved stations: {n_res} / {len(phys)} ({round(100*n_res/len(phys), 2)}%)")


if __name__ == "__main__":
    main()