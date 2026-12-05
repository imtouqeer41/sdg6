r"""
Step 3: Normalize and verify the Census 2011 Town / Sub-District Directory.

Source (Read-Only):
  Census of India 2011 Town / Sub-District Directory
  D:\6sdg6\data\raw\census\2011-IndiaStateDistSbDistTwn-0000.xlsx

Outputs:
  1. D:\6sdg6\data\interim\census2011_town_subdistrict_lookup.csv      (primary locality lookup CSV)
  2. D:\6sdg6\cleaned_datasets\census2011_town_subdistrict_lookup.csv  (backup CSV for inspection)
  3. D:\6sdg6\audits\step03_town_directory_unmapped_quarantine.csv     (quarantined unmapped rows, if any)
  4. D:\6sdg6\audits\step03_town_directory_audit.json                   (versioning & validation metadata)
"""

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import openpyxl
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config  # noqa: E402


def normalize_token(val) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    s = str(val).strip()
    if s.lower() in ("", "na", "nan", "none", "null"):
        return ""
    s = re.sub(r"\.0$", "", s)
    return re.sub(r"\s+", " ", s).strip()


def pick_sheet_and_header(path: Path) -> tuple[str, int, list[str]]:
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheet_names = wb.sheetnames
    assert len(sheet_names) > 0, f"No sheets found in {path}"

    best_sheet = sheet_names[0]
    best_header_idx = 0
    best_headers: list[str] = []

    for sname in sheet_names:
        ws = wb[sname]
        for idx, row in enumerate(ws.iter_rows(values_only=True)):
            if idx > 25:
                break
            non_empty = [str(c).strip() for c in row if c is not None and str(c).strip() != ""]
            joined = " ".join(non_empty).lower()
            if len(non_empty) >= 4 and ("state" in joined or "district" in joined or "level" in joined):
                best_sheet = sname
                best_header_idx = idx
                best_headers = [
                    str(c).strip() if c is not None and str(c).strip() != "" else f"Col_{i}"
                    for i, c in enumerate(row)
                ]
                break
        if best_headers:
            break

    wb.close()
    assert best_headers, f"Could not detect header row in {path}"
    return best_sheet, best_header_idx, best_headers


def main() -> None:
    raw_path = config.CENSUS_TOWN_DIR_RAW
    pca_clean_path = config.INTERIM_DIR / "census2011_pca_district_clean.parquet"

    print("=== STEP 3: NORMALIZING CENSUS 2011 TOWN / SUB-DISTRICT DIRECTORY ===")
    print(f"Source (read-only): {raw_path}")

    if not raw_path.is_file():
        print(f"[FAIL] Missing raw Town Directory file: {raw_path}")
        sys.exit(1)

    if not pca_clean_path.is_file():
        print(f"[FAIL] Missing verified Step 1 PCA output: {pca_clean_path}. Run Step 1 first.")
        sys.exit(1)

    pca_df = pd.read_parquet(pca_clean_path)
    valid_district_keys = set(
        zip(pca_df["State_Code"].astype(str), pca_df["District_Code"].astype(str))
    )
    assert len(valid_district_keys) == 640, (
        f"Expected 640 valid PCA district keys, got {len(valid_district_keys)}"
    )

    sheet_name, header_row_idx, raw_headers = pick_sheet_and_header(raw_path)
    print(f"Using sheet '{sheet_name}' with header row index {header_row_idx}")
    print(f"Detected columns ({len(raw_headers)}): {raw_headers}")

    # Read with dtype=str so zero-padded Census codes are never mangled
    df_raw = pd.read_excel(
        raw_path,
        sheet_name=sheet_name,
        skiprows=header_row_idx,
        dtype=str,
    )
    df_raw.columns = [
        str(c).strip() if str(c).strip() != "" else f"Col_{i}"
        for i, c in enumerate(df_raw.columns)
    ]
    print(f"Raw data rows read: {len(df_raw):,} | Columns: {len(df_raw.columns)}")

    col_lower = {c.lower().strip(): c for c in df_raw.columns}

    def find_col(candidates: list[str], label: str) -> str:
        for cand in candidates:
            if cand.lower() in col_lower:
                return col_lower[cand.lower()]
        for k, orig in col_lower.items():
            for cand in candidates:
                if cand.lower() in k:
                    return orig
        raise ValueError(f"Could not locate column for '{label}' among {list(df_raw.columns)}")

    state_col = find_col(["state", "state_code"], "State")
    dist_col = find_col(["district", "distt", "district_code"], "District")
    name_col = find_col(["name"], "Name")
    level_col = find_col(["level"], "Level")

    subdist_col = next(
        (col_lower[c] for c in ["subdistt", "subdist", "sub_district", "subdistrict", "tehsil", "cd_block"] if c in col_lower),
        None,
    )
    town_col = next(
        (col_lower[c] for c in ["town/village", "town", "village", "town_code"] if c in col_lower),
        None,
    )
    tru_col = col_lower.get("tru")

    work = df_raw.copy()
    work["Level_Clean"] = work[level_col].apply(normalize_token).str.upper()
    work["State_Num"] = work[state_col].apply(normalize_token)
    work["District_Num"] = work[dist_col].apply(normalize_token)
    work["Entity_Name"] = work[name_col].apply(normalize_token)

    work = work[
        work["State_Num"].str.fullmatch(r"\d+")
        & work["District_Num"].str.fullmatch(r"\d+")
    ].copy()

    work["State_Code"] = work["State_Num"].astype(int).astype(str).str.zfill(2)
    work["District_Code"] = work["District_Num"].astype(int).astype(str).str.zfill(3)

    allowed_levels = {
        "SUBDISTT", "SUB-DISTRICT", "SUBDISTRICT", "TEHSIL", "TOWN", "VILLAGE", "TOWN/VILLAGE"
    }
    if work["Level_Clean"].isin(allowed_levels).any():
        locality_df = work[work["Level_Clean"].isin(allowed_levels)].copy()
    else:
        locality_df = work[
            ~work["Level_Clean"].isin({"INDIA", "COUNTRY", "STATE", "DISTRICT", ""})
        ].copy()

    if subdist_col:
        locality_df["Subdistrict_Code"] = locality_df[subdist_col].apply(
            lambda v: normalize_token(v).zfill(5) if re.fullmatch(r"\d+", normalize_token(v)) else ""
        )
    else:
        locality_df["Subdistrict_Code"] = ""

    if town_col:
        locality_df["Locality_Code"] = locality_df[town_col].apply(
            lambda v: normalize_token(v).zfill(6) if re.fullmatch(r"\d+", normalize_token(v)) else ""
        )
    else:
        locality_df["Locality_Code"] = ""

    locality_df["TRU_Clean"] = locality_df[tru_col].apply(normalize_token) if tru_col else ""
    locality_df = locality_df[locality_df["Entity_Name"] != ""].copy()

    pca_lookup = pca_df[["State_Code", "District_Code", "State_Name", "District_Name"]].drop_duplicates()
    locality_df = locality_df.merge(
        pca_lookup,
        on=["State_Code", "District_Code"],
        how="left",
        validate="many_to_one",
    )

    unmapped_mask = locality_df["State_Name"].isna() | locality_df["District_Name"].isna()
    quarantined = locality_df[unmapped_mask].copy()
    quarantine_path = config.AUDITS_DIR / "step03_town_directory_unmapped_quarantine.csv"
    quarantined.to_csv(quarantine_path, index=False, encoding="utf-8")

    clean_loc = (
        locality_df[~unmapped_mask][
            [
                "State_Code",
                "District_Code",
                "State_Name",
                "District_Name",
                "Level_Clean",
                "TRU_Clean",
                "Subdistrict_Code",
                "Locality_Code",
                "Entity_Name",
            ]
        ]
        .rename(columns={"Level_Clean": "Locality_Level", "TRU_Clean": "TRU"})
        .drop_duplicates()
        .sort_values(["State_Code", "District_Code", "Locality_Level", "Entity_Name"])
        .reset_index(drop=True)
    )

    for col in clean_loc.columns:
        clean_loc[col] = clean_loc[col].astype("string")

    # Hard Validation Gates
    assert len(clean_loc) > 0, "No valid locality rows remained after normalization!"
    assert int(
        clean_loc[
            ["State_Code", "District_Code", "State_Name", "District_Name", "Locality_Level", "Entity_Name"]
        ]
        .isna()
        .sum()
        .sum()
    ) == 0, "Null values found in required lookup columns!"
    assert clean_loc["State_Code"].str.len().eq(2).all(), "Invalid State_Code length!"
    assert clean_loc["District_Code"].str.len().eq(3).all(), "Invalid District_Code length!"

    interim_csv = config.INTERIM_DIR / "census2011_town_subdistrict_lookup.csv"
    backup_csv = config.CLEANED_BACKUP_DIR / "census2011_town_subdistrict_lookup.csv"
    clean_loc.to_csv(interim_csv, index=False, encoding="utf-8")
    clean_loc.to_csv(backup_csv, index=False, encoding="utf-8")

    reloaded = pd.read_csv(interim_csv, dtype=str)
    assert len(reloaded) == len(clean_loc)
    assert reloaded["State_Code"].str.len().eq(2).all()
    assert reloaded["District_Code"].str.len().eq(3).all()

    audit_meta = {
        "output_name": "census2011_town_subdistrict_lookup.csv",
        "processing_phase": "Phase 1 - Step 3 (Census 2011 Town Directory Normalization)",
        "source_dataset": str(raw_path),
        "source_authority": "Census of India 2011 Town / Sub-District Directory",
        "processing_date_utc": datetime.now(timezone.utc).isoformat(),
        "raw_data_rows_read": int(len(df_raw)),
        "cleaned_lookup_rows": int(len(clean_loc)),
        "quarantined_unmapped_rows": int(len(quarantined)),
        "unique_districts_covered": int(
            clean_loc[["State_Code", "District_Code"]].drop_duplicates().shape[0]
        ),
        "locality_level_counts": clean_loc["Locality_Level"].value_counts().to_dict(),
        "saved_locations": {
            "primary_interim_csv": str(interim_csv),
            "backup_csv": str(backup_csv),
            "quarantine_csv": str(quarantine_path),
        },
        "completion_status": "PASSED",
        "data_quality_warnings": [
            "Any row whose (State_Code, District_Code) did not map cleanly to the 640 Census 2011 PCA districts was quarantined to audits/ rather than guessed.",
            "Always read this CSV with dtype=str so leading zeros in State_Code, District_Code, Subdistrict_Code, and Locality_Code are preserved.",
        ],
    }
    audit_json_path = config.AUDITS_DIR / "step03_town_directory_audit.json"
    audit_json_path.write_text(json.dumps(audit_meta, indent=2), encoding="utf-8")

    print("\n=== STEP 3 VALIDATION SUMMARY ===")
    print(
        f"  [PASS] Normalized locality lookup rows: {len(clean_loc):,} across "
        f"{clean_loc[['State_Code', 'District_Code']].drop_duplicates().shape[0]} districts"
    )
    print(f"  [PASS] Quarantined unmapped rows: {len(quarantined):,} (logged to {quarantine_path})")
    print(f"  [PASS] Locality level breakdown: {clean_loc['Locality_Level'].value_counts().to_dict()}")
    print("\nSaved Files:")
    print(f"  Primary CSV: {interim_csv}")
    print(f"  Backup CSV:  {backup_csv}")
    print(f"  Audit JSON:  {audit_json_path}")
    print("\nPreview (First 5 rows):")
    print(clean_loc.head(5).to_string(index=False))
    print("\nVERDICT: STEP 3 PASSED 100%!")


if __name__ == "__main__":
    main()