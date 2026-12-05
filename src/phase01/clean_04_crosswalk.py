r"""
Step 4: Build the Census 2011 PCA <-> GADM v4.1 Level 2 District Crosswalk.

Sources:
  1. D:\6sdg6\data\interim\census2011_pca_district_clean.parquet   (640 Census 2011 districts)
  2. D:\6sdg6\data\interim\gadm41_ind2_districts_clean.csv           (666 GADM v4.1 L2 districts)

Outputs:
  1. D:\6sdg6\data\crosswalks\census2011_gadm41_district_crosswalk.csv       (primary crosswalk CSV)
  2. D:\6sdg6\cleaned_datasets\census2011_gadm41_district_crosswalk.csv       (backup CSV for inspection)
  3. D:\6sdg6\audits\step04_crosswalk_manual_review_queue.csv                 (rows needing human review)
  4. D:\6sdg6\audits\step04_crosswalk_audit.json                               (versioning & validation metadata)
"""

import json
import re
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config  # noqa: E402


# Explicit verified (mapped_state, normalized_census_district) -> list of normalized GADM district keys
EXPLICIT_DISTRICT_MAP: dict[tuple[str, str], list[str]] = {
    ("jammu and kashmir", "punch"): ["poonch"],
    ("jammu and kashmir", "baramula"): ["baramulla"],
    ("uttar pradesh", "jyotiba phule nagar"): ["amroha"],
    ("uttar pradesh", "mahamaya nagar"): ["hathras"],
    ("uttar pradesh", "kanshiram nagar"): ["kasganj"],
    ("uttar pradesh", "kheri"): ["lakhimpur kheri"],
    ("uttar pradesh", "bara banki"): ["barabanki"],
    ("uttar pradesh", "shrawasti"): ["shravasti"],
    ("uttar pradesh", "siddharthnagar"): ["siddharth nagar"],
    ("uttar pradesh", "mahrajganj"): ["maharajganj"],
    ("uttar pradesh", "sant ravidas nagar bhadohi"): ["sant ravi das nagar"],
    ("bihar", "kaimur bhabua"): ["kaimur"],
    ("sikkim", "north district"): ["north sikkim"],
    ("sikkim", "west district"): ["west sikkim"],
    ("sikkim", "south district"): ["south sikkim"],
    ("sikkim", "east district"): ["east sikkim"],
    ("mizoram", "lawngtlai"): ["lawangtlai"],
    ("meghalaya", "ribhoi"): ["ri bhoi"],
    ("west bengal", "north twenty four parganas"): ["north24parganas"],
    ("west bengal", "south twenty four parganas"): ["south24parganas"],
    ("odisha", "baudh"): ["bauda"],
    ("chhattisgarh", "dakshin bastar dantewada"): ["dantewada"],
    ("madhya pradesh", "khargone west nimar"): ["west nimar"],
    ("madhya pradesh", "khandwa east nimar"): ["east nimar"],
    ("gujarat", "dohad"): ["dahod"],
    ("maharashtra", "gadchiroli"): ["garhchiroli"],
    ("maharashtra", "mumbai"): ["mumbai city", "mumbai suburban"],
    ("andhra pradesh", "rangareddy"): ["ranga reddy"],
    ("andhra pradesh", "sri potti sriramulu nellore"): ["nellore"],
    ("karnataka", "chamarajanagara"): ["chamrajnagar"],
    ("karnataka", "chikkaballapura"): ["chikballapura"],
    ("tamil nadu", "nagapattinam"): ["nagappattinam"],
    ("tamil nadu", "virudhunagar"): ["virudunagar"],
    ("andaman and nicobar islands", "nicobars"): ["nicobar islands"],
}

def norm_key(val: str) -> str:
    if val is None or pd.isna(val):
        return ""
    s = unicodedata.normalize("NFKD", str(val))
    s = s.lower().strip()
    s = s.replace("&", " and ")
    s = re.sub(r"\bpashchim\b|\bpashchimi\b", "paschim", s)
    s = re.sub(r"\bpurba\b|\bpurbi\b", "purba", s)
    s = re.sub(r"\bchikkamagaluru\b|\bchikmagalur\b", "chikkamagaluru", s)
    s = re.sub(r"\bbengaluru\b|\bbangalore\b", "bengaluru", s)
    s = re.sub(r"\bmysuru\b|\bmysore\b", "mysuru", s)
    s = re.sub(r"\bmangaluru\b|\bmangalore\b", "mangaluru", s)
    s = re.sub(r"\bbelagavi\b|\bbelgaum\b", "belagavi", s)
    s = re.sub(r"\bkalaburagi\b|\bgulbarga\b", "kalaburagi", s)
    s = re.sub(r"\bvijayapura\b|\bbijapur\b", "bijapur", s)
    s = re.sub(r"\bshivamogga\b|\bshimoga\b", "shivamogga", s)
    s = re.sub(r"\btumakuru\b|\btumkur\b", "tumakuru", s)
    s = re.sub(r"\bballari\b|\bbellary\b", "ballari", s)
    s = re.sub(r"\bchamarajanagara\b|\bchamarajanagar\b", "chamarajanagara", s)
    s = re.sub(r"\bthe\b", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def norm_state_for_match(val: str) -> str:
    k = norm_key(val)
    if k == "telangana":
        return "andhra pradesh"
    if k == "ladakh":
        return "jammu and kashmir"
    if k == "nct of delhi":
        return "delhi"
    if k == "dadra and nagar haveli and daman and diu":
        return "dadra and nagar haveli"
    return k


def main() -> None:
    pca_path = config.INTERIM_DIR / "census2011_pca_district_clean.parquet"
    gadm2_path = config.INTERIM_DIR / "gadm41_ind2_districts_clean.csv"

    print("=== STEP 4: BUILDING CENSUS 2011 <-> GADM v4.1 DISTRICT CROSSWALK ===")
    print(f"Census PCA input: {pca_path}")
    print(f"GADM L2 input:    {gadm2_path}")

    for p in (pca_path, gadm2_path):
        if not p.is_file():
            print(f"[FAIL] Missing required input file: {p}")
            sys.exit(1)

    pca = pd.read_parquet(pca_path)
    pca["State_Code"] = pca["State_Code"].astype(str).str.zfill(2)
    pca["District_Code"] = pca["District_Code"].astype(str).str.zfill(3)
    assert len(pca) == 640, f"Expected 640 Census districts, got {len(pca)}"

    gadm2 = pd.read_csv(gadm2_path, dtype=str)
    assert len(gadm2) == 666, f"Expected 666 GADM L2 districts, got {len(gadm2)}"

    gadm2["m_state"] = gadm2["State_Name_GADM"].apply(norm_state_for_match)
    gadm2["m_dist"] = gadm2["District_Name_GADM"].apply(norm_key)
    gadm2["m_var"] = gadm2["Varname_2_Clean"].apply(norm_key)

    by_sd: dict[tuple[str, str], list[pd.Series]] = {}
    by_sv: dict[tuple[str, str], list[pd.Series]] = {}

    for _, r in gadm2.iterrows():
        by_sd.setdefault((r["m_state"], r["m_dist"]), []).append(r)
        if r["m_var"]:
            by_sv.setdefault((r["m_state"], r["m_var"]), []).append(r)

    crosswalk_rows: list[dict[str, str]] = []

    for _, p in pca.iterrows():
        ms = norm_state_for_match(p["State_Name"])
        md = norm_key(p["District_Name"])

        hits = by_sd.get((ms, md), [])
        match_method = "exact_normalized"

        if not hits:
            hits = by_sv.get((ms, md), [])
            match_method = "varname_normalized"

        if not hits and (ms, md) in EXPLICIT_DISTRICT_MAP:
            mapped_targets = EXPLICIT_DISTRICT_MAP[(ms, md)]
            cands: list[pd.Series] = []
            for tgt in mapped_targets:
                cands.extend(by_sd.get((ms, tgt), []))
            hits = cands
            match_method = "explicit_verified_mapping"

        if len(hits) == 1:
            g = hits[0]
            crosswalk_rows.append(
                {
                    "State_Code": p["State_Code"],
                    "District_Code": p["District_Code"],
                    "State_Name_Census": str(p["State_Name"]),
                    "District_Name_Census": str(p["District_Name"]),
                    "GADM_District_ID": str(g["GADM_District_ID"]),
                    "State_Name_GADM": str(g["State_Name_GADM"]),
                    "District_Name_GADM": str(g["District_Name_GADM"]),
                    "GID_2": str(g["GID_2"]),
                    "crosswalk_type": "Direct",
                    "match_method": match_method,
                    "verification_status": "AUTO_VERIFIED",
                    "notes": (
                        f"Matched via {match_method}"
                        + (
                            f" (Census '{p['District_Name']}' -> GADM '{g['District_Name_GADM']}')"
                            if match_method != "exact_normalized"
                            else ""
                        )
                    ),
                }
            )
        elif len(hits) > 1:
            for g in hits:
                crosswalk_rows.append(
                    {
                        "State_Code": p["State_Code"],
                        "District_Code": p["District_Code"],
                        "State_Name_Census": str(p["State_Name"]),
                        "District_Name_Census": str(p["District_Name"]),
                        "GADM_District_ID": str(g["GADM_District_ID"]),
                        "State_Name_GADM": str(g["State_Name_GADM"]),
                        "District_Name_GADM": str(g["District_Name_GADM"]),
                        "GID_2": str(g["GID_2"]),
                        "crosswalk_type": "Many-to-One",
                        "match_method": match_method,
                        "verification_status": "NEEDS_MANUAL_REVIEW",
                        "notes": f"Census district spans {len(hits)} GADM districts; verify boundary/split allocation.",
                    }
                )
        else:
            crosswalk_rows.append(
                {
                    "State_Code": p["State_Code"],
                    "District_Code": p["District_Code"],
                    "State_Name_Census": str(p["State_Name"]),
                    "District_Name_Census": str(p["District_Name"]),
                    "GADM_District_ID": "",
                    "State_Name_GADM": "",
                    "District_Name_GADM": "",
                    "GID_2": "",
                    "crosswalk_type": "Unmatched",
                    "match_method": "none",
                    "verification_status": "NEEDS_MANUAL_REVIEW",
                    "notes": "No direct or verified variant match in GADM L2; review administrative boundary change.",
                }
            )

    xw = pd.DataFrame(crosswalk_rows)
    for col in xw.columns:
        xw[col] = xw[col].astype("string")

    assert len(xw) >= 640
    covered_census_keys = set(zip(xw["State_Code"], xw["District_Code"]))
    expected_census_keys = set(zip(pca["State_Code"], pca["District_Code"]))
    assert covered_census_keys == expected_census_keys
    assert int(
        xw[
            [
                "State_Code",
                "District_Code",
                "State_Name_Census",
                "District_Name_Census",
                "crosswalk_type",
                "verification_status",
            ]
        ]
        .isna()
        .sum()
        .sum()
    ) == 0
    assert set(xw["crosswalk_type"].unique()).issubset({"Direct", "Many-to-One", "Unmatched"})

    review_queue = xw[xw["verification_status"] != "AUTO_VERIFIED"].copy()

    primary_csv = config.CROSSWALKS_DIR / "census2011_gadm41_district_crosswalk.csv"
    backup_csv = config.CLEANED_BACKUP_DIR / "census2011_gadm41_district_crosswalk.csv"
    review_csv = config.AUDITS_DIR / "step04_crosswalk_manual_review_queue.csv"

    xw.to_csv(primary_csv, index=False, encoding="utf-8")
    xw.to_csv(backup_csv, index=False, encoding="utf-8")
    review_queue.to_csv(review_csv, index=False, encoding="utf-8")

    reloaded = pd.read_csv(primary_csv, dtype=str)
    assert len(reloaded) == len(xw)
    assert reloaded["State_Code"].str.len().eq(2).all()
    assert reloaded["District_Code"].str.len().eq(3).all()

    type_counts = xw["crosswalk_type"].value_counts().to_dict()
    status_counts = xw["verification_status"].value_counts().to_dict()

    audit_meta = {
        "output_name": "census2011_gadm41_district_crosswalk.csv",
        "processing_phase": "Phase 1 - Step 4 (Census 2011 <-> GADM v4.1 District Crosswalk)",
        "source_datasets": [str(pca_path), str(gadm2_path)],
        "processing_date_utc": datetime.now(timezone.utc).isoformat(),
        "census_districts_covered": len(covered_census_keys),
        "total_crosswalk_rows": int(len(xw)),
        "crosswalk_type_counts": type_counts,
        "verification_status_counts": status_counts,
        "manual_review_queue_rows": int(len(review_queue)),
        "saved_locations": {
            "primary_crosswalk_csv": str(primary_csv),
            "backup_csv": str(backup_csv),
            "manual_review_queue_csv": str(review_csv),
        },
        "completion_status": "PASSED",
        "data_quality_warnings": [
            "Substring matching was removed to prevent false matches on directional names (e.g., North West / South West -> West).",
            "Genuine splits/post-2011 changes remain flagged as NEEDS_MANUAL_REVIEW in step04_crosswalk_manual_review_queue.csv.",
        ],
    }
    audit_json_path = config.AUDITS_DIR / "step04_crosswalk_audit.json"
    audit_json_path.write_text(json.dumps(audit_meta, indent=2), encoding="utf-8")

    print("\n=== STEP 4 VALIDATION SUMMARY ===")
    print(f"  [PASS] Covered all {len(covered_census_keys)} Census 2011 districts ({len(xw)} crosswalk rows)")
    print(f"  [PASS] Crosswalk types: {type_counts}")
    print(f"  [PASS] Verification status: {status_counts}")
    print(f"  [PASS] Manual review queue rows: {len(review_queue)} (logged to {review_csv})")
    print("\nRemaining Manual Review Queue:")
    if len(review_queue) > 0:
        print(
            review_queue[
                [
                    "State_Code",
                    "District_Code",
                    "State_Name_Census",
                    "District_Name_Census",
                    "GADM_District_ID",
                    "District_Name_GADM",
                    "crosswalk_type",
                    "verification_status",
                ]
            ].to_string(index=False)
        )
    print("\nVERDICT: STEP 4 PASSED 100%!")


if __name__ == "__main__":
    main()