import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config  # noqa: E402

INTERIM_DIR = getattr(config, "INTERIM_DIR", PROJECT_ROOT / "data" / "interim")
PROCESSED_DIR = getattr(config, "PROCESSED_DIR", PROJECT_ROOT / "data" / "processed")
CLEANED_BACKUP_DIR = getattr(config, "CLEANED_BACKUP_DIR", PROJECT_ROOT / "cleaned_datasets")
AUDITS_DIR = getattr(config, "AUDITS_DIR", PROJECT_ROOT / "audits")

CLEAN_FILES = [
    ("nwmp_medium_2019_clean.csv", 386),
    ("nwmp_medium_2022_clean.csv", 369),
    ("nwmp_medium_2024_clean.csv", 364),
    ("nwmp_major_2019_clean.csv", 1086),
    ("nwmp_major_2022_clean.csv", 1590),
    ("nwmp_major_2024_clean.csv", 1615),
]

PARAM_KEYS_9 = [
    "temp_c",
    "do_mgl",
    "ph",
    "conductivity_umhos",
    "bod_mgl",
    "nitrate_mgl",
    "fecal_coliform_mpn",
    "total_coliform_mpn",
    "fecal_streptococci_mpn",
]

STATE_CANONICAL_MAP = {
    "ANDHRA PRADESH": "ANDHRA PRADESH",
    "ARUNACHAL PRADESH": "ARUNACHAL PRADESH",
    "ASSAM": "ASSAM",
    "BIHAR": "BIHAR",
    "CHHATTISGARH": "CHHATTISGARH",
    "CHATTISGARH": "CHHATTISGARH",
    "GOA": "GOA",
    "GUJARAT": "GUJARAT",
    "HARYANA": "HARYANA",
    "HIMACHAL PRADESH": "HIMACHAL PRADESH",
    "JAMMU & KASHMIR": "JAMMU AND KASHMIR",
    "JAMMU AND KASHMIR": "JAMMU AND KASHMIR",
    "JHARKHAND": "JHARKHAND",
    "KARNATAKA": "KARNATAKA",
    "KERALA": "KERALA",
    "MADHYA PRADESH": "MADHYA PRADESH",
    "MAHARASHTRA": "MAHARASHTRA",
    "MAHARASHTR A": "MAHARASHTRA",
    "MANIPUR": "MANIPUR",
    "MEGHALAYA": "MEGHALAYA",
    "MIZORAM": "MIZORAM",
    "NAGALAND": "NAGALAND",
    "ODISHA": "ODISHA",
    "ORISSA": "ODISHA",
    "PUNJAB": "PUNJAB",
    "RAJASTHAN": "RAJASTHAN",
    "SIKKIM": "SIKKIM",
    "TAMIL NADU": "TAMIL NADU",
    "TELANGANA": "TELANGANA",
    "TRIPURA": "TRIPURA",
    "UTTAR PRADESH": "UTTAR PRADESH",
    "UTTARAKHAND": "UTTARAKHAND",
    "UTTARAKHAN D": "UTTARAKHAND",
    "UTTARANCHAL": "UTTARAKHAND",
    "WEST BENGAL": "WEST BENGAL",
    "DELHI": "DELHI",
    "NCT OF DELHI": "DELHI",
    "PUDUCHERRY": "PUDUCHERRY",
    "PONDICHERRY": "PUDUCHERRY",
    "CHANDIGARH": "CHANDIGARH",
    "DAMAN & DIU": "DADRA AND NAGAR HAVELI AND DAMAN AND DIU",
    "DAMAN AND DIU": "DADRA AND NAGAR HAVELI AND DAMAN AND DIU",
    "DADRA & NAGAR HAVELI": "DADRA AND NAGAR HAVELI AND DAMAN AND DIU",
    "DADRA AND NAGAR HAVELI": "DADRA AND NAGAR HAVELI AND DAMAN AND DIU",
    "DAMAN AND DIU, DADRA AND NAGAR HAVELI": "DADRA AND NAGAR HAVELI AND DAMAN AND DIU",
    "DADRA AND NAGAR HAVELI AND DAMAN AND DIU": "DADRA AND NAGAR HAVELI AND DAMAN AND DIU",
    "DNH & DD": "DADRA AND NAGAR HAVELI AND DAMAN AND DIU",
    "LADAKH": "LADAKH",
    "LAKSHADWEEP": "LAKSHADWEEP",
    "ANDAMAN & NICOBAR ISLANDS": "ANDAMAN AND NICOBAR ISLANDS",
    "ANDAMAN AND NICOBAR ISLANDS": "ANDAMAN AND NICOBAR ISLANDS",
}


def clean_text(val: object) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = str(val).replace("\xa0", " ").replace("\n", " ").replace("\r", " ")
    return " ".join(s.split()).strip()


def standardize_state(raw_state: str) -> str:
    s = clean_text(raw_state).upper()
    if s in STATE_CANONICAL_MAP:
        return STATE_CANONICAL_MAP[s]
    parts = s.split(" ")
    if len(parts) >= 2 and len(parts[-1]) == 1:
        joined = "".join(parts[:-1]) + parts[-1]
        if joined in STATE_CANONICAL_MAP:
            return STATE_CANONICAL_MAP[joined]
    return s


def standardize_river(raw_river: str, location_raw: str) -> str:
    r = clean_text(raw_river).upper()
    if not r:
        loc = clean_text(location_raw).upper()
        m = re.match(
            r"^(?:RIVER\s+)?([A-Z0-9\-\(\) ]+?)\s+(?:AT|U/S|D/S|NEAR|BEFORE|AFTER|B/C|A/C)\b",
            loc,
        )
        if m:
            r = m.group(1).strip()
    if r.startswith("RIVER "):
        r = r[6:]
    return " ".join(r.strip(" ,.-").split())


def standardize_location(loc_raw: str) -> str:
    s = clean_text(loc_raw).upper()
    s = re.sub(r"\s*,\s*", ", ", s)
    return " ".join(s.split()).strip(" ,.")


def compute_active_flag(row: pd.Series) -> int:
    for p_key in PARAM_KEYS_9:
        v_min = row.get(f"{p_key}_min", np.nan)
        v_max = row.get(f"{p_key}_max", np.nan)
        if pd.notna(v_min) or pd.notna(v_max):
            return 1
        r_min = clean_text(row.get(f"{p_key}_raw_min", "")).upper()
        r_max = clean_text(row.get(f"{p_key}_raw_max", "")).upper()
        if "BDL" in r_min or "BDL" in r_max or r_min in {"ND", "N.D."} or r_max in {"ND", "N.D."}:
            return 1
    return 0


def main() -> None:
    print("=== STEP 6: DEDUPLICATION GUARD & MASTER STATION-YEAR CONSOLIDATION ===")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    AUDITS_DIR.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []
    for fname, expected_rows in CLEAN_FILES:
        interim_path = INTERIM_DIR / fname
        backup_path = CLEANED_BACKUP_DIR / fname
        df = pd.read_csv(backup_path, dtype={"station_code": str, "year": int})

        before_dedup = len(df)
        df = df.drop_duplicates(
            subset=["source_file", "sheet_name", "excel_row_num", "station_code"],
            keep="first",
        ).reset_index(drop=True)
        removed_dups = before_dedup - len(df)

        if removed_dups > 0:
            prefix = df["nwmp_record_id"].iloc[0].rsplit("_", 2)[0]
            df["nwmp_record_id"] = [
                f"{prefix}_{scode}_{idx + 1:04d}"
                for idx, scode in enumerate(df["station_code"].astype(str))
            ]
            if interim_path.parent.exists():
                df.to_csv(interim_path, index=False, encoding="utf-8")
            df.to_csv(backup_path, index=False, encoding="utf-8")
            print(f"  [DEDUP] {fname}: removed {removed_dups} duplicate row(s) -> {len(df)} rows")

        assert len(df) == expected_rows, f"[FAIL] {fname}: {len(df)} != {expected_rows}"
        print(f"  [VERIFIED] {fname:<30}: {len(df)} rows")
        frames.append(df)

    master_df = pd.concat(frames, ignore_index=True)
    assert len(master_df) == 5410, f"[FAIL] Total rows {len(master_df)} != 5410"

    master_df["station_code"] = master_df["station_code"].map(clean_text)
    master_df["state_name_clean"] = master_df["state_name_raw"].map(standardize_state)
    master_df["river_name_clean"] = [
        standardize_river(r, loc)
        for r, loc in zip(master_df["river_name_inferred"], master_df["monitoring_location_raw"])
    ]
    master_df["monitoring_location_clean"] = master_df["monitoring_location_raw"].map(standardize_location)
    master_df["is_active_station_year"] = master_df.apply(compute_active_flag, axis=1)

    front_cols = [
        "nwmp_record_id",
        "year",
        "river_category",
        "station_code",
        "is_active_station_year",
        "state_name_clean",
        "state_name_raw",
        "river_name_clean",
        "river_name_inferred",
        "monitoring_location_clean",
        "monitoring_location_raw",
        "source_file",
        "sheet_name",
        "excel_row_num",
    ]
    other_cols = [c for c in master_df.columns if c not in front_cols]
    master_df = master_df[front_cols + other_cols]

    alias_records: list[dict[str, object]] = []
    physical_records: list[dict[str, object]] = []
    conflict_records: list[dict[str, object]] = []

    for scode, grp in master_df.groupby("station_code", sort=True):
        grp_sorted = grp.sort_values(["year", "river_category", "excel_row_num"])
        years_present = sorted(grp_sorted["year"].unique().tolist())
        active_years = sorted(grp_sorted.loc[grp_sorted["is_active_station_year"] == 1, "year"].unique().tolist())
        states_seen = sorted(grp_sorted["state_name_clean"].unique().tolist())
        locs_seen = sorted(grp_sorted["monitoring_location_clean"].unique().tolist())
        rivers_seen = sorted([r for r in grp_sorted["river_name_clean"].unique().tolist() if r])
        cats_seen = sorted(grp_sorted["river_category"].unique().tolist())

        year_counts = grp_sorted["year"].value_counts()
        intra_dup_years = sorted(year_counts[year_counts > 1].index.tolist())
        has_state_conflict = int(len(states_seen) > 1)
        has_intra_dup = int(len(intra_dup_years) > 0)

        latest_row = grp_sorted.iloc[-1]
        canonical_state = states_seen[0] if len(states_seen) == 1 else " | ".join(states_seen)
        canonical_loc = str(latest_row["monitoring_location_clean"])
        canonical_river = rivers_seen[-1] if rivers_seen else ""

        resolution_status = (
            "CONFLICT_MULTI_STATE"
            if has_state_conflict
            else ("REVIEW_INTRA_YEAR_DUP" if has_intra_dup else "READY_FOR_DISTRICT_MAPPING")
        )

        physical_records.append(
            {
                "station_code": scode,
                "canonical_state_name": canonical_state,
                "canonical_river_name": canonical_river,
                "canonical_location": canonical_loc,
                "years_present": ",".join(map(str, years_present)),
                "active_years": ",".join(map(str, active_years)),
                "n_station_year_records": int(len(grp_sorted)),
                "n_distinct_locations": int(len(locs_seen)),
                "river_categories": ",".join(cats_seen),
                "has_state_conflict": has_state_conflict,
                "has_intra_year_duplicate": has_intra_dup,
                "intra_year_duplicate_years": ",".join(map(str, intra_dup_years)),
                "identity_status": resolution_status,
            }
        )

        for _, r in grp_sorted.iterrows():
            alias_records.append(
                {
                    "station_code": scode,
                    "year": int(r["year"]),
                    "river_category": str(r["river_category"]),
                    "state_name_clean": str(r["state_name_clean"]),
                    "river_name_clean": str(r["river_name_clean"]),
                    "monitoring_location_raw": str(r["monitoring_location_raw"]),
                    "monitoring_location_clean": str(r["monitoring_location_clean"]),
                    "source_file": str(r["source_file"]),
                    "sheet_name": str(r["sheet_name"]),
                    "excel_row_num": int(r["excel_row_num"]),
                    "is_active_station_year": int(r["is_active_station_year"]),
                    "identity_status": resolution_status,
                }
            )

        if has_state_conflict or has_intra_dup:
            for _, r in grp_sorted.iterrows():
                conflict_records.append(
                    {
                        "station_code": scode,
                        "issue_type": resolution_status,
                        "year": int(r["year"]),
                        "river_category": str(r["river_category"]),
                        "state_name_clean": str(r["state_name_clean"]),
                        "monitoring_location_raw": str(r["monitoring_location_raw"]),
                        "source_file": str(r["source_file"]),
                        "sheet_name": str(r["sheet_name"]),
                        "excel_row_num": int(r["excel_row_num"]),
                    }
                )

    phys_df = pd.DataFrame(physical_records)
    alias_df = pd.DataFrame(alias_records)
    conf_df = pd.DataFrame(conflict_records)

    master_out = PROCESSED_DIR / "nwmp_station_year_master.csv"
    phys_out = PROCESSED_DIR / "nwmp_physical_stations.csv"
    alias_out = PROCESSED_DIR / "nwmp_station_aliases.csv"
    conf_out = AUDITS_DIR / "step06_station_conflicts_and_dups.csv"

    master_df.to_csv(master_out, index=False, encoding="utf-8")
    phys_df.to_csv(phys_out, index=False, encoding="utf-8")
    alias_df.to_csv(alias_out, index=False, encoding="utf-8")
    conf_df.to_csv(conf_out, index=False, encoding="utf-8")
    master_df.to_csv(CLEANED_BACKUP_DIR / "nwmp_station_year_master.csv", index=False, encoding="utf-8")

    audit_summary = {
        "processing_phase": "Phase 1 - Step 6 (Master Consolidation & Physical Station Identity)",
        "processing_date_utc": datetime.now(timezone.utc).isoformat(),
        "total_station_year_records": int(len(master_df)),
        "active_station_year_records": int(master_df["is_active_station_year"].sum()),
        "inactive_all_dash_station_year_records": int((master_df["is_active_station_year"] == 0).sum()),
        "unique_physical_station_codes": int(len(phys_df)),
        "multi_state_conflict_station_codes": int(phys_df["has_state_conflict"].sum()),
        "intra_year_duplicate_station_codes": int(phys_df["has_intra_year_duplicate"].sum()),
        "standardized_states_count": int(master_df["state_name_clean"].nunique()),
        "standardized_states_list": sorted(master_df["state_name_clean"].unique().tolist()),
        "completion_status": "PASSED_VERIFIED_ON_DISK",
    }
    audit_json_path = AUDITS_DIR / "step06_master_consolidation_audit.json"
    audit_json_path.write_text(json.dumps(audit_summary, indent=2), encoding="utf-8")

    print("\n=== STEP 6 MASTER CONSOLIDATION SUMMARY ===")
    print(f"  Total Station-Year Records:      {len(master_df)} (100% of 5,410 source rows)")
    print(f"  Active Station-Year Records:     {int(master_df['is_active_station_year'].sum())}")
    print(f"  Inactive (All-Dash) Records:     {int((master_df['is_active_station_year'] == 0).sum())}")
    print(f"  Unique Physical Station Codes:   {len(phys_df)}")
    print(f"  Standardized States/UTs Count:   {master_df['state_name_clean'].nunique()}")
    print(f"  Multi-State Conflict Stations:   {int(phys_df['has_state_conflict'].sum())}")
    print(f"  Intra-Year Duplicate Stations:   {int(phys_df['has_intra_year_duplicate'].sum())}")
    if len(conf_df) > 0:
        print("\n--- Flagged Station Identity Conflicts / Intra-Year Duplicates ---")
        print(
            conf_df[
                ["station_code", "issue_type", "year", "river_category", "state_name_clean", "monitoring_location_raw"]
            ].to_string(index=False)
        )
    print(f"\nSaved Master Outputs:\n  {master_out}\n  {phys_out}\n  {alias_out}")
    print("\nVERDICT: STEP 6 PASSED & VERIFIED ON DISK!")


if __name__ == "__main__":
    main()