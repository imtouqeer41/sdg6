r"""
Step 5a: Normalize and Audit All 6 Raw CPCB NWMP Excel Workbooks (2019, 2022, 2024; Major & Medium/Minor).

Design & Validation Rules:
  1. Read-only access to D:\6sdg6\data\raw\nwmp_excel\*.xlsx.
  2. Skips non-data index sheets (e.g., nwmp_major_2022.xlsx 'Table 1' INDEX) and header/criteria/footer rows.
  3. Extracts non-empty ordered cell tokens per station row and enforces strict column-count alignment
     so PDF-to-Excel spacer columns never shift values across parameters. Any row with shifted/missing
     tokens (e.g., merged Conductivity cell) is quarantined to step05a_nwmp_row_anomalies_quarantine.csv.
  4. Preserves censored/non-numeric readings (BDL, <X, >X, ND, -, NA) in explicit *_raw and *_flag
     columns while parsing clean numeric values into Float64 columns.
  5. Writes outputs FIRST, then reloads from disk and runs hard assertions BEFORE printing VERDICT: PASSED 100%.
"""

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config  # noqa: E402


PARAM_DEFS_9 = [
    ("temp_c", "Temperature (C)", 0.0, 50.0),
    ("do_mgl", "Dissolved Oxygen (mg/L)", 0.0, 25.0),
    ("ph", "pH", 2.0, 13.0),
    ("conductivity_umhos", "Conductivity (umhos/cm)", 1.0, 250000.0),
    ("bod_mgl", "BOD (mg/L)", 0.0, 5000.0),
    ("nitrate_mgl", "Nitrate (mg/L)", 0.0, 1000.0),
    ("fecal_coliform_mpn", "Fecal Coliform (MPN/100mL)", 0.0, 1e9),
    ("total_coliform_mpn", "Total Coliform (MPN/100mL)", 0.0, 1e9),
    ("fecal_streptococci_mpn", "Fecal Streptococci (MPN/100mL)", 0.0, 1e9),
]

PARAM_DEFS_8 = PARAM_DEFS_9[:8]  # nwmp_medium_2019.xlsx omits Fecal Streptococci


def clean_text(val: object) -> str:
    if val is None:
        return ""
    s = str(val).replace("\xa0", " ").replace("\n", " ").replace("\r", " ")
    return re.sub(r"\s+", " ", s).strip()


def parse_wq_token(raw_val: str) -> tuple[float, str, str]:
    """
    Parse a single NWMP water quality reading token.
    Returns (numeric_value, raw_token_clean, censor_status).
    """
    s = clean_text(raw_val)
    if s == "" or s in {"-", "--", "---", "NA", "N/A", "Nil", "NIL", "ND", "N.D.", "Not Detected"}:
        if s in {"ND", "N.D.", "Not Detected"}:
            return (0.0, s, "BDL")
        return (np.nan, s, "MISSING_DASH")

    upper = s.upper().replace(" ", "")
    if upper in {"BDL", "B.D.L", "B.D.L."}:
        return (0.0, s, "BDL")

    m_lt = re.match(r"^(?:BDL\()?<\s*([0-9]+(?:\.[0-9]+)?)\)?$", upper)
    if m_lt:
        bound = float(m_lt.group(1))
        return (0.5 * bound, s, "LEFT_CENSORED")

    m_gt = re.match(r"^>\s*([0-9]+(?:\.[0-9]+)?)$", upper)
    if m_gt:
        bound = float(m_gt.group(1))
        return (bound, s, "RIGHT_CENSORED")

    num_str = s.replace(",", "").strip()
    try:
        return (float(num_str), s, "NUMERIC")
    except ValueError:
        return (np.nan, s, "UNPARSEABLE")


def extract_river_from_title(title: str, location: str) -> str:
    t = clean_text(title)
    if t:
        m = re.search(
            r"Water Quality [Oo]f (?:River |river |Tributary [Ss]treams?\s*[-–:]?\s*)?(.+?)(?:\s*\(\d{4}\)|\s*-\s*\d{4}|$)",
            t,
        )
        if m:
            return m.group(1).strip(" -–:")
    loc = clean_text(location)
    m2 = re.match(r"^(?:RIVER\s+)?([A-Z0-9\-\(\) ]+?)\s+(?:AT|U/S|D/S|NEAR|BEFORE|AFTER)\b", loc, re.IGNORECASE)
    if m2:
        return m2.group(1).strip()
    return ""


def is_station_code(tok: str) -> bool:
    t = clean_text(tok)
    return bool(re.match(r"^\d{1,6}$", t))


def main() -> None:
    nwmp_dir = config.RAW_DIR / "nwmp_excel"
    print("=== STEP 5a: NORMALIZING & AUDITING 6 RAW CPCB NWMP EXCEL WORKBOOKS ===")
    print(f"Source directory (read-only): {nwmp_dir}")

    if not nwmp_dir.is_dir():
        print(f"[FAIL] Missing NWMP Excel directory: {nwmp_dir}")
        sys.exit(1)

    expected_files = [
        ("nwmp_major_2019.xlsx", 2019, "MAJOR", False, PARAM_DEFS_9),
        ("nwmp_major_2022.xlsx", 2022, "MAJOR", False, PARAM_DEFS_9),
        ("nwmp_major_2024.xlsx", 2024, "MAJOR", False, PARAM_DEFS_9),
        ("nwmp_medium_2019.xlsx", 2019, "MEDIUM_MINOR", False, PARAM_DEFS_8),
        ("nwmp_medium_2022.xlsx", 2022, "MEDIUM_MINOR", False, PARAM_DEFS_9),
        ("nwmp_medium_2024.xlsx", 2024, "MEDIUM_MINOR", True, PARAM_DEFS_9),
    ]

    for fname, _, _, _, _ in expected_files:
        fpath = nwmp_dir / fname
        if not fpath.is_file():
            print(f"[FAIL] Missing expected NWMP workbook: {fpath}")
            sys.exit(1)

    clean_records: list[dict[str, object]] = []
    quarantine_records: list[dict[str, object]] = []
    sheet_audit_log: list[dict[str, object]] = []

    for fname, year, river_category, has_river_col, param_defs in expected_files:
        fpath = nwmp_dir / fname
        wb = openpyxl.load_workbook(fpath, read_only=True, data_only=True)
        expected_token_len = 3 + (1 if has_river_col else 0) + (2 * len(param_defs))

        active_title = ""
        file_clean_count = 0
        file_quar_count = 0

        for sname in wb.sheetnames:
            ws = wb[sname]
            if fname == "nwmp_major_2022.xlsx" and sname == "Table 1":
                sheet_audit_log.append(
                    {"file": fname, "sheet": sname, "status": "SKIPPED_INDEX", "rows_extracted": 0, "rows_quarantined": 0}
                )
                continue

            sheet_clean = 0
            sheet_quar = 0

            for r_idx, row in enumerate(ws.iter_rows(values_only=True)):
                tokens = [clean_text(v) for v in row if v is not None and clean_text(v) != ""]
                if not tokens:
                    continue

                if len(tokens) == 1 and not is_station_code(tokens[0]):
                    if re.match(r"^(Table|Water\s+Quality)", tokens[0], re.IGNORECASE):
                        active_title = tokens[0]
                    continue

                if not is_station_code(tokens[0]):
                    continue

                station_code = tokens[0]
                if len(tokens) != expected_token_len:
                    quarantine_records.append(
                        {
                            "source_file": fname,
                            "sheet_name": sname,
                            "excel_row_num": r_idx + 1,
                            "year": year,
                            "river_category": river_category,
                            "station_code": station_code,
                            "expected_tokens": expected_token_len,
                            "actual_tokens": len(tokens),
                            "reason": "TOKEN_COUNT_MISMATCH_SHIFTED_CELLS",
                            "raw_tokens_joined": " | ".join(tokens),
                        }
                    )
                    sheet_quar += 1
                    file_quar_count += 1
                    continue

                if has_river_col:
                    location_raw = tokens[1]
                    river_raw = tokens[2]
                    state_raw = tokens[3]
                    wq_tokens = tokens[4:]
                else:
                    location_raw = tokens[1]
                    state_raw = tokens[2]
                    river_raw = extract_river_from_title(active_title, location_raw)
                    wq_tokens = tokens[3:]

                rec: dict[str, object] = {
                    "nwmp_record_id": f"NWMP_{year}_{river_category[:3]}_{station_code}_{len(clean_records)+1:05d}",
                    "year": int(year),
                    "river_category": river_category,
                    "source_file": fname,
                    "sheet_name": sname,
                    "station_code": station_code,
                    "monitoring_location_raw": location_raw,
                    "river_name_raw": river_raw,
                    "state_name_raw": state_raw,
                    "table_title_context": active_title,
                }

                row_unparseable = False
                for p_idx, (p_key, _, p_min_valid, p_max_valid) in enumerate(param_defs):
                    raw_min_tok = wq_tokens[2 * p_idx]
                    raw_max_tok = wq_tokens[2 * p_idx + 1]

                    val_min, clean_min_tok, flag_min = parse_wq_token(raw_min_tok)
                    val_max, clean_max_tok, flag_max = parse_wq_token(raw_max_tok)

                    if flag_min == "UNPARSEABLE" or flag_max == "UNPARSEABLE":
                        row_unparseable = True

                    min_max_swapped = False
                    if pd.notna(val_min) and pd.notna(val_max) and val_min > val_max:
                        val_min, val_max = val_max, val_min
                        min_max_swapped = True

                    out_of_range = False
                    if pd.notna(val_min) and not (p_min_valid <= val_min <= p_max_valid):
                        out_of_range = True
                    if pd.notna(val_max) and not (p_min_valid <= val_max <= p_max_valid):
                        out_of_range = True

                    rec[f"{p_key}_min"] = val_min if not out_of_range else np.nan
                    rec[f"{p_key}_max"] = val_max if not out_of_range else np.nan
                    rec[f"{p_key}_mean"] = (
                        round(0.5 * (val_min + val_max), 4)
                        if (not out_of_range and pd.notna(val_min) and pd.notna(val_max))
                        else (
                            val_min
                            if (not out_of_range and pd.notna(val_min))
                            else (val_max if not out_of_range else np.nan)
                        )
                    )
                    rec[f"{p_key}_raw_min"] = clean_min_tok
                    rec[f"{p_key}_raw_max"] = clean_max_tok
                    rec[f"{p_key}_flag"] = (
                        "OUT_OF_PHYSICAL_RANGE"
                        if out_of_range
                        else ("MIN_MAX_SWAPPED" if min_max_swapped else f"{flag_min}|{flag_max}")
                    )

                if len(param_defs) == 8:
                    rec["fecal_streptococci_mpn_min"] = np.nan
                    rec["fecal_streptococci_mpn_max"] = np.nan
                    rec["fecal_streptococci_mpn_mean"] = np.nan
                    rec["fecal_streptococci_mpn_raw_min"] = ""
                    rec["fecal_streptococci_mpn_raw_max"] = ""
                    rec["fecal_streptococci_mpn_flag"] = "NOT_REPORTED_IN_SOURCE"

                if row_unparseable:
                    quarantine_records.append(
                        {
                            "source_file": fname,
                            "sheet_name": sname,
                            "excel_row_num": r_idx + 1,
                            "year": year,
                            "river_category": river_category,
                            "station_code": station_code,
                            "expected_tokens": expected_token_len,
                            "actual_tokens": len(tokens),
                            "reason": "UNPARSEABLE_WQ_TOKEN",
                            "raw_tokens_joined": " | ".join(tokens),
                        }
                    )
                    sheet_quar += 1
                    file_quar_count += 1
                    continue

                clean_records.append(rec)
                sheet_clean += 1
                file_clean_count += 1

            sheet_audit_log.append(
                {
                    "file": fname,
                    "sheet": sname,
                    "status": "PROCESSED",
                    "rows_extracted": sheet_clean,
                    "rows_quarantined": sheet_quar,
                }
            )

        wb.close()
        print(f"  {fname:24s} -> Extracted: {file_clean_count:4d} rows | Quarantined: {file_quar_count:2d} rows")

    df = pd.DataFrame(clean_records)
    quar_df = pd.DataFrame(quarantine_records)

    primary_csv = config.INTERIM_DIR / "nwmp_water_quality_2019_2022_2024_clean.csv"
    backup_csv = config.CLEANED_BACKUP_DIR / "nwmp_water_quality_2019_2022_2024_clean.csv"
    quar_csv = config.AUDITS_DIR / "step05a_nwmp_row_anomalies_quarantine.csv"

    df.to_csv(primary_csv, index=False, encoding="utf-8")
    df.to_csv(backup_csv, index=False, encoding="utf-8")
    quar_df.to_csv(quar_csv, index=False, encoding="utf-8")

    # =========================================================================
    # MANDATORY POST-SAVE RELOAD & CONTENT VERIFICATION GATE
    # =========================================================================
    reloaded = pd.read_csv(primary_csv, dtype={"station_code": str, "year": int})

    assert len(reloaded) == len(df) and len(reloaded) > 3000, (
        f"[FAIL] Expected >3,000 NWMP station-year rows, got {len(reloaded)}"
    )
    assert set(reloaded["year"].unique()) == {2019, 2022, 2024}, (
        f"[FAIL] Missing expected years! Found: {reloaded['year'].unique()}"
    )
    assert set(reloaded["river_category"].unique()) == {"MAJOR", "MEDIUM_MINOR"}, (
        f"[FAIL] Missing expected river categories! Found: {reloaded['river_category'].unique()}"
    )
    for req_col in [
        "nwmp_record_id",
        "year",
        "river_category",
        "station_code",
        "monitoring_location_raw",
        "state_name_raw",
    ]:
        null_cnt = int(reloaded[req_col].isna().sum())
        assert null_cnt == 0, f"[FAIL] Nulls found in required column '{req_col}': {null_cnt}"

    for p_key, p_label, p_min_v, p_max_v in PARAM_DEFS_9:
        c_min = f"{p_key}_min"
        c_max = f"{p_key}_max"
        valid_min = reloaded[c_min].dropna()
        valid_max = reloaded[c_max].dropna()
        assert ((valid_min >= p_min_v) & (valid_min <= p_max_v)).all(), (
            f"[FAIL] Out-of-range values remain in {c_min}"
        )
        assert ((valid_max >= p_min_v) & (valid_max <= p_max_v)).all(), (
            f"[FAIL] Out-of-range values remain in {c_max}"
        )
        both = reloaded[[c_min, c_max]].dropna()
        assert (both[c_min] <= both[c_max]).all(), (
            f"[FAIL] Found min > max inversion in {p_key} after saving!"
        )

    year_cat_counts = (
        reloaded.groupby(["year", "river_category"]).size().reset_index(name="row_count").to_dict(orient="records")
    )
    unique_stations = int(reloaded["station_code"].nunique())

    audit_meta = {
        "output_name": "nwmp_water_quality_2019_2022_2024_clean.csv",
        "processing_phase": "Phase 1 - Step 5a (CPCB NWMP Excel Workbooks 2019, 2022, 2024)",
        "source_directory": str(nwmp_dir),
        "processing_date_utc": datetime.now(timezone.utc).isoformat(),
        "total_clean_station_year_rows": int(len(reloaded)),
        "unique_station_codes": unique_stations,
        "quarantined_anomaly_rows": int(len(quar_df)),
        "breakdown_by_year_and_category": year_cat_counts,
        "saved_locations": {
            "primary_csv": str(primary_csv),
            "backup_csv": str(backup_csv),
            "quarantine_csv": str(quar_csv),
        },
        "sheet_audit_summary": sheet_audit_log,
        "completion_status": "PASSED_VERIFIED_ON_DISK",
    }
    audit_json_path = config.AUDITS_DIR / "step05a_nwmp_excel_audit.json"
    audit_json_path.write_text(json.dumps(audit_meta, indent=2), encoding="utf-8")

    print("\n=== STEP 5a POST-SAVE VALIDATION SUMMARY ===")
    print(f"  [PASS] Reloaded & verified {len(reloaded)} clean station-year rows ({unique_stations} unique station codes)")
    print(f"  [PASS] Quarantined shifted/anomalous rows: {len(quar_df)} (logged to {quar_csv})")
    print("  [PASS] Breakdown by Year & River Category:")
    for item in year_cat_counts:
        print(f"         Year {item['year']} | {item['river_category']:12s} -> {item['row_count']} rows")
    print("\nSaved Files:")
    print(f"  Primary CSV:    {primary_csv}")
    print(f"  Backup CSV:     {backup_csv}")
    print(f"  Quarantine CSV: {quar_csv}")
    print(f"  Audit JSON:     {audit_json_path}")
    print("\nPreview (First 5 rows - core identifiers & BOD/DO/pH):")
    preview_cols = [
        "nwmp_record_id",
        "year",
        "river_category",
        "station_code",
        "state_name_raw",
        "do_mgl_min",
        "do_mgl_max",
        "ph_min",
        "ph_max",
        "bod_mgl_min",
        "bod_mgl_max",
    ]
    print(reloaded[preview_cols].head(5).to_string(index=False))
    print("\nVERDICT: STEP 5a PASSED 100% (VERIFIED ON DISK)!")


if __name__ == "__main__":
    main()