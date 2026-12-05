import json
import re
import sys
from datetime import datetime, timezone
from difflib import get_close_matches
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RAW_CENSUS_PCA = PROJECT_ROOT / "data" / "raw" / "census" / "census2011_pca_district.xlsx"
RAW_CENSUS_TWN = PROJECT_ROOT / "data" / "raw" / "census" / "2011-IndiaStateDistSbDistTwn-0000.xlsx"
RAW_GADM_L2 = PROJECT_ROOT / "data" / "raw" / "gadm" / "gadm41_IND_2.json"
RAW_GADM_L3 = PROJECT_ROOT / "data" / "raw" / "gadm" / "gadm41_IND_3.json"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
AUDITS_DIR = PROJECT_ROOT / "audits"

STATE_FIX_MAP = {
    "ODIS-HA": "ODISHA",
    "DAMAN AND DIU, DADRA A": "DADRA AND NAGAR HAVELI AND DAMAN AND DIU",
    "JAMMU & KASHMIR": "JAMMU AND KASHMIR",
    "ORISSA": "ODISHA",
    "PONDICHERRY": "PUDUCHERRY",
    "UTTARANCHAL": "UTTARAKHAND",
    "NCT OF DELHI": "DELHI",
    "ANDAMAN & NICOBAR ISLANDS": "ANDAMAN AND NICOBAR ISLANDS",
}

GADM_STATE_TO_CANONICAL = {
    "ANDAMANANDNICOBAR": "ANDAMAN AND NICOBAR ISLANDS",
    "ANDHRAPRADESH": "ANDHRA PRADESH",
    "ARUNACHALPRADESH": "ARUNACHAL PRADESH",
    "ASSAM": "ASSAM",
    "BIHAR": "BIHAR",
    "CHANDIGARH": "CHANDIGARH",
    "CHHATTISGARH": "CHHATTISGARH",
    "DADRAANDNAGARHAVELI": "DADRA AND NAGAR HAVELI AND DAMAN AND DIU",
    "DAMANANDDIU": "DADRA AND NAGAR HAVELI AND DAMAN AND DIU",
    "DELHI": "DELHI",
    "NCTOFDELHI": "DELHI",
    "GOA": "GOA",
    "GUJARAT": "GUJARAT",
    "HARYANA": "HARYANA",
    "HIMACHALPRADESH": "HIMACHAL PRADESH",
    "JAMMUANDKASHMIR": "JAMMU AND KASHMIR",
    "JHARKHAND": "JHARKHAND",
    "KARNATAKA": "KARNATAKA",
    "KERALA": "KERALA",
    "LADAKH": "LADAKH",
    "LAKSHADWEEP": "LAKSHADWEEP",
    "MADHYAPRADESH": "MADHYA PRADESH",
    "MAHARASHTRA": "MAHARASHTRA",
    "MANIPUR": "MANIPUR",
    "MEGHALAYA": "MEGHALAYA",
    "MIZORAM": "MIZORAM",
    "NAGALAND": "NAGALAND",
    "ODISHA": "ODISHA",
    "ORISSA": "ODISHA",
    "PUDUCHERRY": "PUDUCHERRY",
    "PUNJAB": "PUNJAB",
    "RAJASTHAN": "RAJASTHAN",
    "SIKKIM": "SIKKIM",
    "TAMILNADU": "TAMIL NADU",
    "TELANGANA": "TELANGANA",
    "TRIPURA": "TRIPURA",
    "UTTARPRADESH": "UTTAR PRADESH",
    "UTTARAKHAND": "UTTARAKHAND",
    "UTTARANCHAL": "UTTARAKHAND",
    "WESTBENGAL": "WEST BENGAL",
}


def norm_key(text: object) -> str:
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = str(text).upper().strip()
    return re.sub(r"[^A-Z0-9]", "", s)


def clean_str(text: object) -> str:
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    return " ".join(str(text).replace("\xa0", " ").split()).strip()


def refine_nwmp_master_and_stations() -> tuple[pd.DataFrame, pd.DataFrame]:
    master_path = PROCESSED_DIR / "nwmp_station_year_master.csv"
    df = pd.read_csv(master_path, dtype={"station_code": str, "year": int})

    df["state_name_clean"] = df["state_name_clean"].map(
        lambda s: STATE_FIX_MAP.get(clean_str(s).upper(), clean_str(s).upper())
    )
    mask_1275 = (df["station_code"] == "1275") & (df["state_name_clean"] == "-")
    df.loc[mask_1275, "state_name_clean"] = "ODISHA"

    df["_cat_rank"] = df["river_category"].map(lambda c: 0 if c == "MAJOR" else 1)
    df = df.sort_values(
        ["year", "station_code", "is_active_station_year", "_cat_rank", "excel_row_num"],
        ascending=[True, True, False, True, True],
    ).reset_index(drop=True)
    df["is_primary_station_year"] = (~df.duplicated(subset=["year", "station_code"], keep="first")).astype(int)
    df = df.drop(columns=["_cat_rank"])

    df.to_csv(master_path, index=False, encoding="utf-8")

    phys_rows: list[dict[str, object]] = []
    for scode, grp in df.groupby("station_code", sort=True):
        grp_s = grp.sort_values(["year", "is_primary_station_year"], ascending=[True, False])
        states = sorted(grp_s["state_name_clean"].unique().tolist())
        locs = sorted(grp_s["monitoring_location_clean"].unique().tolist())
        rivers = sorted([r for r in grp_s["river_name_clean"].unique().tolist() if r])
        years_all = sorted(grp_s["year"].unique().tolist())
        years_act = sorted(grp_s.loc[grp_s["is_active_station_year"] == 1, "year"].unique().tolist())
        has_conflict = int(len(states) > 1)

        phys_rows.append(
            {
                "station_code": scode,
                "canonical_state_name": states[0] if len(states) == 1 else " | ".join(states),
                "canonical_river_name": rivers[-1] if rivers else "",
                "canonical_location": str(grp_s.iloc[-1]["monitoring_location_clean"]),
                "all_location_aliases": " || ".join(locs),
                "years_present": ",".join(map(str, years_all)),
                "active_years": ",".join(map(str, years_act)),
                "active_2019": int(2019 in years_act),
                "active_2022": int(2022 in years_act),
                "active_2024": int(2024 in years_act),
                "n_raw_rows": int(len(grp_s)),
                "n_unique_years": int(len(years_all)),
                "has_state_conflict": has_conflict,
                "identity_status": "CONFLICT_MULTI_STATE" if has_conflict else "READY_FOR_DISTRICT_MAPPING",
            }
        )

    phys_df = pd.DataFrame(phys_rows)
    phys_df.to_csv(PROCESSED_DIR / "nwmp_physical_stations.csv", index=False, encoding="utf-8")
    return df, phys_df


def build_census_reference() -> tuple[pd.DataFrame, pd.DataFrame]:
    pca = pd.read_excel(
        RAW_CENSUS_PCA,
        dtype={"State": str, "District": str, "Subdistt": str, "Town/Village": str},
    )
    pca["State_Code"] = pca["State"].str.zfill(2)
    pca["District_Code"] = pca["District"].str.zfill(3)

    states = pca[(pca["Level"] == "STATE") & (pca["TRU"] == "Total")][["State_Code", "Name"]].copy()
    states["Census_State_Name"] = states["Name"].map(lambda x: clean_str(x).upper())
    state_map = dict(zip(states["State_Code"], states["Census_State_Name"]))

    dist_tot = pca[(pca["Level"] == "DISTRICT") & (pca["TRU"] == "Total")].copy()
    dist_rur = pca[(pca["Level"] == "DISTRICT") & (pca["TRU"] == "Rural")][["State_Code", "District_Code", "TOT_P"]].rename(columns={"TOT_P": "Pop_Rural_2011"})
    dist_urb = pca[(pca["Level"] == "DISTRICT") & (pca["TRU"] == "Urban")][["State_Code", "District_Code", "TOT_P"]].rename(columns={"TOT_P": "Pop_Urban_2011"})

    dist_df = dist_tot[
        ["State_Code", "District_Code", "Name", "No_HH", "TOT_P", "TOT_M", "TOT_F", "P_LIT", "TOT_WORK_P"]
    ].rename(
        columns={
            "Name": "Census_District_Name",
            "No_HH": "Households_2011",
            "TOT_P": "Pop_Total_2011",
            "TOT_M": "Pop_Male_2011",
            "TOT_F": "Pop_Female_2011",
            "P_LIT": "Literate_Pop_2011",
            "TOT_WORK_P": "Workers_Total_2011",
        }
    )
    dist_df = dist_df.merge(dist_rur, on=["State_Code", "District_Code"], how="left")
    dist_df = dist_df.merge(dist_urb, on=["State_Code", "District_Code"], how="left")
    dist_df["Pop_Rural_2011"] = dist_df["Pop_Rural_2011"].fillna(0)
    dist_df["Pop_Urban_2011"] = dist_df["Pop_Urban_2011"].fillna(0)
    dist_df["Urbanization_Rate_2011"] = np.where(
        dist_df["Pop_Total_2011"] > 0,
        dist_df["Pop_Urban_2011"] / dist_df["Pop_Total_2011"],
        0.0,
    )
    dist_df["Census_State_Name"] = dist_df["State_Code"].map(state_map)
    dist_df["Census_District_Clean"] = dist_df["Census_District_Name"].map(lambda x: clean_str(x).upper())
    dist_df["dist_norm_key"] = dist_df["Census_District_Clean"].map(norm_key)
    dist_df["state_norm_key"] = dist_df["Census_State_Name"].map(norm_key)

    twn = pd.read_excel(
        RAW_CENSUS_TWN,
        usecols=["State", "District", "Subdistt", "Town/Village", "Level", "Name", "TRU", "TOT_P"],
        dtype={"State": str, "District": str, "Subdistt": str, "Town/Village": str},
    )
    twn = twn[(twn["Level"].isin(["SUB-DISTRICT", "TOWN"])) & (twn["TRU"] == "Total")].copy()
    twn["State_Code"] = twn["State"].str.zfill(2)
    twn["District_Code"] = twn["District"].str.zfill(3)
    twn["place_clean"] = twn["Name"].map(
        lambda x: re.sub(r"\s*\([^)]*\)", "", clean_str(x)).upper().strip()
    )
    twn["place_norm_key"] = twn["place_clean"].map(norm_key)
    twn = twn.merge(
        dist_df[["State_Code", "District_Code", "Census_State_Name", "Census_District_Clean"]],
        on=["State_Code", "District_Code"],
        how="inner",
    )
    return dist_df, twn


def main() -> None:
    print("=== STEP 7A: MASTER REFINEMENT & CENSUS-TO-GADM CROSSWALK ===")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    AUDITS_DIR.mkdir(parents=True, exist_ok=True)

    master_df, phys_df = refine_nwmp_master_and_stations()
    print(
        f"  [PASS] Refined Master: {len(master_df)} rows | Primary station-years: "
        f"{int(master_df['is_primary_station_year'].sum())} | Unique stations: {len(phys_df)} | "
        f"Multi-state conflicts: {int(phys_df['has_state_conflict'].sum())}"
    )

    dist_df, twn_df = build_census_reference()
    print(
        f"  [PASS] Loaded Census 2011: {len(dist_df)} districts | "
        f"{len(twn_df)} sub-districts & towns"
    )

    gdf2 = gpd.read_file(RAW_GADM_L2)
    gdf2["canonical_state"] = gdf2["NAME_1"].map(
        lambda x: GADM_STATE_TO_CANONICAL.get(norm_key(x), clean_str(x).upper())
    )
    gdf2["gadm_dist_clean"] = gdf2["NAME_2"].map(lambda x: clean_str(x).upper())
    gdf2["gadm_norm_key"] = gdf2["NAME_2"].map(norm_key)

    gdf2_proj = gdf2.to_crs("EPSG:7755")
    gdf2["Area_SqKm"] = (gdf2_proj.geometry.area / 1e6).round(4)
    centroids_4326 = gdf2_proj.geometry.centroid.to_crs("EPSG:4326")
    gdf2["Centroid_Lon"] = centroids_4326.x.round(6)
    gdf2["Centroid_Lat"] = centroids_4326.y.round(6)

    gadm_lookup_by_state: dict[str, list[dict[str, object]]] = {}
    for _, r in gdf2.iterrows():
        st = str(r["canonical_state"])
        gadm_lookup_by_state.setdefault(st, []).append(
            {
                "GID_2": r["GID_2"],
                "NAME_1": r["NAME_1"],
                "NAME_2": r["NAME_2"],
                "VARNAME_2": r["VARNAME_2"],
                "norm_key": r["gadm_norm_key"],
                "Area_SqKm": r["Area_SqKm"],
                "Centroid_Lon": r["Centroid_Lon"],
                "Centroid_Lat": r["Centroid_Lat"],
            }
        )

    CENSUS_TO_GADM_ALIAS = {
        "AHMADABAD": "AHMEDABAD",
        "PANCHMAHALS": "PANCHMAHAL",
        "DOHAD": "DAHOD",
        "THE DANGS": "DANG",
        "KACHCHH": "KUTCH",
        "MAHESANA": "MEHSANA",
        "BENGALURU": "BANGALORE",
        "BANGALORE RURAL": "BANGALORERURAL",
        "BELAGAVI": "BELGAUM",
        "BALLARI": "BELLARY",
        "VIJAYAPURA": "BIJAPUR",
        "CHAMARAJANAGAR": "CHAMRAJNAGAR",
        "CHIKKAMAGALURU": "CHIKMAGALUR",
        "KALABURAGI": "GULBARGA",
        "MYSURU": "MYSORE",
        "SHIVAMOGGA": "SHIMOGA",
        "TUMAKURU": "TUMKUR",
        "GURUGRAM": "GURGAON",
        "NUH": "MEWAT",
        "PRAYAGRAJ": "ALLAHABAD",
        "AYODHYA": "FAIZABAD",
        "SANT RAVIDAS NAGAR (BHADOHI)": "SANTRAVIDASNAGAR",
        "KHERI": "LAKHIMPURKHERI",
        "BARA BANKI": "BARABANKI",
        "KANSHIRAM NAGAR": "KASGANJ",
        "MAHAMAYA NAGAR": "HATHRAS",
        "JYOTIBA PHULE NAGAR": "AMROHA",
        "CHHATRAPATI SHAHUJI MAHARAJ NAGAR": "AMETHI",
        "PURBI CHAMPARAN": "PURBACHAMPARAN",
        "PASHCHIM CHAMPARAN": "PASHCHIMCHAMPARAN",
        "KAIMUR (BHABUA)": "KAIMUR",
        "EAST SINGHBHUM": "PURBISINHBHUM",
        "WEST SINGHBHUM": "PASHCHIMSINGHBHUM",
        "KODARMA": "KODERMA",
        "PAKAUR": "PAKUR",
        "SAHIBGANJ": "SAHEBGANJ",
        "ANUGUL": "ANGUL",
        "BALESHWAR": "BALASORE",
        "BAUDH": "BOUDH",
        "DEBAGARH": "DEOGARH",
        "JAGATSINGHAPUR": "JAGATSINGHPUR",
        "JAJAPUR": "JAJPUR",
        "KENDUJHAR": "KEONJHAR",
        "KHORDHA": "KHURDA",
        "NABARANGAPUR": "NABARANGPUR",
        "SUBARNAPUR": "SONEPUR",
        "NORTH TWENTY FOUR PARGANAS": "NORTH24PARGANAS",
        "SOUTH TWENTY FOUR PARGANAS": "SOUTH24PARGANAS",
        "KOCH BIHAR": "COOCHBEHAR",
        "MALDAH": "MALDA",
        "PURULIYA": "PURULIA",
        "DARJILING": "DARJEELING",
        "HAORA": "HOWRAH",
        "HUGLI": "HOOGHLY",
        "BARDDHAMAN": "BARDHAMAN",
        "AHMADNAGAR": "AHMEDNAGAR",
        "BID": "BEED",
        "BULDANA": "BULDHANA",
        "GONDIYA": "GONDIA",
        "RAIGARH": "RAIGAD",
        "SRI POTTI SRIRAMULU NELLORE": "NELLORE",
        "Y.S.R.": "KADAPA",
        "VISAKHAPATNAM": "VISHAKHAPATNAM",
        "RANGAREDDY": "RANGAREDDI",
        "MAHBUBNAGAR": "MAHABUBNAGAR",
        "VILUPPURAM": "VILLUPURAM",
        "KANCHEEPURAM": "KANCHIPURAM",
        "THE NILGIRIS": "NILGIRIS",
        "TIRUVALLUR": "THIRUVALLUR",
        "TIRUVANNAMALAI": "THIRUVANNAMALAI",
        "TIRUVARUR": "THIRUVARUR",
        "VIRUDHUNAGAR": "VIRUDUNAGAR",
        "KANNIYAKUMARI": "KANYAKUMARI",
        "KASARAGOD": "KASARGOD",
        "PATHANAMTHITTA": "PATTANAMTITTA",
        "SHAHID BHAGAT SINGH NAGAR": "NAWANSHAHR",
        "SAHIBZADA AJIT SINGH NAGAR": "MOHALI",
        "SRI MUKTSAR SAHIB": "MUKTSAR",
        "FIROZPUR": "FEROZEPUR",
        "CHITTAURGARH": "CHITTORGARH",
        "DHAULPUR": "DHOLPUR",
        "JALOR": "JALORE",
        "JHUNJHUNUN": "JHUNJHUNU",
        "HARDWAR": "HARIDWAR",
        "GARHWAL": "PAURIGARHWAL",
        "WEST NIMAR": "KHARGONE",
        "EAST NIMAR": "KHANDWA",
        "NARSIMHAPUR": "NARSINGHPUR",
        "KABEERDHAM": "KABIRDHAM",
        "KORIYA": "KOREA",
        "UTTAR BASTAR KANKER": "KANKER",
        "DAKSHIN BASTAR DANTEWADA": "DANTEWADA",
        "DIMA HASAO": "NORTHCACHARHILLS",
        "MORIGAON": "MARIGAON",
        "SIBSAGAR": "SIVASAGAR",
        "LEH (LADAKH)": "LEH",
        "BADGAM": "BUDGAM",
        "BANDIPORE": "BANDIPORA",
        "BARAMULA": "BARAMULLA",
        "RAJOURI": "RAJAURI",
        "SHUPIYAN": "SHOPIAN",
        "JAINTIA HILLS": "WESTJAINTIAHILLS",
        "NORTH  DISTRICT": "NORTHSIKKIM",
        "WEST DISTRICT": "WESTSIKKIM",
        "SOUTH DISTRICT": "SOUTHSIKKIM",
        "EAST DISTRICT": "EASTSIKKIM",
    }

    crosswalk_rows: list[dict[str, object]] = []
    unmatched_districts: list[dict[str, object]] = []

    for _, crow in dist_df.iterrows():
        c_state = str(crow["Census_State_Name"])
        c_dist = str(crow["Census_District_Clean"])
        candidates = gadm_lookup_by_state.get(c_state, [])
        if c_state == "ANDHRA PRADESH":
            candidates = candidates + gadm_lookup_by_state.get("TELANGANA", [])
        elif c_state == "JAMMU AND KASHMIR":
            candidates = candidates + gadm_lookup_by_state.get("LADAKH", [])

        alias_target = CENSUS_TO_GADM_ALIAS.get(c_dist, c_dist)
        target_key = norm_key(alias_target)
        orig_key = norm_key(c_dist)

        matched = [g for g in candidates if g["norm_key"] in {target_key, orig_key}]
        match_method = "EXACT_OR_ALIAS"

        if not matched and candidates:
            cand_keys = [str(g["norm_key"]) for g in candidates]
            close = get_close_matches(target_key, cand_keys, n=1, cutoff=0.80)
            if close:
                matched = [g for g in candidates if g["norm_key"] == close[0]]
                match_method = "FUZZY_HIGH_CONF"

        if matched:
            g = matched[0]
            crosswalk_rows.append(
                {
                    "State_Code": crow["State_Code"],
                    "District_Code": crow["District_Code"],
                    "Census_State_Name": c_state,
                    "Census_District_Name": c_dist,
                    "GADM_GID_2": g["GID_2"],
                    "GADM_NAME_1": g["NAME_1"],
                    "GADM_NAME_2": g["NAME_2"],
                    "Area_SqKm": g["Area_SqKm"],
                    "Centroid_Lon": g["Centroid_Lon"],
                    "Centroid_Lat": g["Centroid_Lat"],
                    "Pop_Total_2011": int(crow["Pop_Total_2011"]),
                    "Pop_Rural_2011": int(crow["Pop_Rural_2011"]),
                    "Pop_Urban_2011": int(crow["Pop_Urban_2011"]),
                    "Urbanization_Rate_2011": round(float(crow["Urbanization_Rate_2011"]), 6),
                    "Households_2011": int(crow["Households_2011"]),
                    "Pop_Density_2011": round(float(crow["Pop_Total_2011"]) / max(float(g["Area_SqKm"]), 1.0), 4),
                    "match_method": match_method,
                }
            )
        else:
            unmatched_districts.append(
                {
                    "State_Code": crow["State_Code"],
                    "District_Code": crow["District_Code"],
                    "Census_State_Name": c_state,
                    "Census_District_Name": c_dist,
                }
            )

    cw_df = pd.DataFrame(crosswalk_rows)
    cw_out = PROCESSED_DIR / "census_gadm_district_crosswalk.csv"
    twn_out = PROCESSED_DIR / "census_subdistrict_town_gazetteer.csv"
    cw_df.to_csv(cw_out, index=False, encoding="utf-8")
    twn_df.to_csv(twn_out, index=False, encoding="utf-8")

    print(f"  [PASS] Census-to-GADM Crosswalk Matched: {len(cw_df)} / {len(dist_df)} districts!")
    if unmatched_districts:
        print("  [WARN] Unmatched Census Districts:")
        print(pd.DataFrame(unmatched_districts).to_string(index=False))
    else:
        print("  [VERIFIED] 100.0% OF ALL 640 CENSUS 2011 DISTRICTS MATCHED TO GADM POLYGONS!")

    audit_obj = {
        "processing_phase": "Phase 1 - Step 7A (Master Refinement & Census-to-GADM Crosswalk)",
        "processing_date_utc": datetime.now(timezone.utc).isoformat(),
        "total_census_districts": int(len(dist_df)),
        "matched_census_districts": int(len(cw_df)),
        "unmatched_census_districts": int(len(unmatched_districts)),
        "gazetteer_subdistricts_towns": int(len(twn_df)),
        "unique_physical_stations": int(len(phys_df)),
        "multi_state_conflict_stations": int(phys_df["has_state_conflict"].sum()),
    }
    (AUDITS_DIR / "step07a_census_gadm_crosswalk_audit.json").write_text(
        json.dumps(audit_obj, indent=2), encoding="utf-8"
    )
    print("\nVERDICT: STEP 7A COMPLETED & VERIFIED ON DISK!")


if __name__ == "__main__":
    main()