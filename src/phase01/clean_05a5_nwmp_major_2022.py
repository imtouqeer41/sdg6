r"""
Step 5a-5: Normalize & Audit Single Workbook -> nwmp_major_2022.xlsx

Source (read-only):
  D:\6sdg6\data\raw\nwmp_excel\nwmp_major_2022.xlsx

Sheets:
  41 sheets ('Table 1' through 'Table 41'):
    - 'Table 1': Table of Contents / Index (explicitly skipped as non-data index rows)
    - 'Table 2' through 'Table 41': Major Rivers & Tributary Streams (2022)

Layout & Safety Rules:
  - Fixed Excel column indices 0..20 ([Station Code, Location, State] + 18 Min/Max values
    for 9 parameters), preserving blank unmonitored cells in place without shifting.
  - If any sheet contains PDF-to-Excel spacer columns (non-empty values beyond col index 20),
    falls back to strict 21-token alignment and quarantines mismatched rows.
  - Tracks active table title across continuation sheets for river-name inference.

Outputs:
  1. D:\6sdg6\data\interim\nwmp_major_2022_clean.csv
  2. D:\6sdg6\cleaned_datasets\nwmp_major_2022_clean.csv
  3. D:\6sdg6\audits\step05a5_nwmp_major_2022_quarantine.csv
  4. D:\6sdg6\audits\step05a5_nwmp_major_2022_audit.json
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


def clean_text(val: object) -> str:
    if val is None:
        return ""
    s = str(val).replace("\xa0", " ").replace("\n", " ").replace("\r", " ")
    return re.sub(r"\s+", " ", s).strip()


def parse_wq_token(raw_val: str) -> tuple[float, str, str]:
    s = clean_text(raw_val)
    if s == "":
        return (np.nan, "", "MISSING_BLANK")
    if s in {"-", "--", "---", "_", "__", "NA", "N/A", "Nil", "NIL"}:
        return (np.nan, s, "MISSING_DASH")
    if s in {"ND", "N.D.", "Not Detected"}:
        return (0.0, s, "BDL")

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


def extract_river_from_context(title: str, location: str) -> str:
    loc = clean_text(location)
    m_loc = re.match(
        r"^(?:RIVER\s+)?([A-Z0-9\-\(\) ]+?)\s+(?:AT|U/S|D/S|NEAR|BEFORE|AFTER)\b",
        loc,
        re.IGNORECASE,
    )
    if m_loc:
        return m_loc.group(1).strip()

    t = clean_text(title)
    m_title = re.search(
        r"Water Quality [Oo]f (?:[Rr]iver\s+|[Tt]ributary [Ss]treams?\s*[-–:]?\s*)?(.+?)(?:\s*\(\d{4}\)|\s*-\s*\d{4}|$)",
        t,
    )
    if m_title:
        return m_title.group(1).strip(" -–:")
    return ""


def is_station_code(tok: str) -> bool:
    return bool(re.match(r"^\d{1,6}$", clean_text(tok)))


def main() -> None:
    fname = "nwmp_major_2022.xlsx"
    fpath = config.RAW_DIR / "nwmp_excel" / fname

    print(f"=== STEP 5a-5: NORMALIZING & AUDITING {fname} ===")
    print(f"Source (read-only): {fpath}")

    if not fpath.is_file():
        print(f"[FAIL] File not found: {fpath}")
        sys.exit(1)

    wb = openpyxl.load_workbook(fpath, read_only=True, data_only=True)
    assert len(wb.sheetnames) == 41, f"[FAIL] Expected 41 sheets in {fname}, found {len(wb.sheetnames)}"

    expected_token_len = 3 + (2 * len(PARAM_DEFS_9))  # 21

    clean_records: list[dict[str, object]] = []
    quarantine_records: list[dict[str, object]] = []
    skipped_rows_count = 0
    empty_rows_count = 0
    total_raw_rows = 0
    active_title = ""

    for sname in wb.sheetnames:
        ws = wb[sname]
        sheet_max_row = int(ws.max_row)
        total_raw_rows += sheet_max_row

        # Table 1 is the Table of Contents / Index sheet
        if sname == "Table 1":
            for row in ws.iter_rows(values_only=True):
                cells = [clean_text(v) for v in row]
                if not any(cells):
                    empty_rows_count += 1
                else:
                    skipped_rows_count += 1
            continue

        for r_idx, row in enumerate(ws.iter_rows(values_only=True)):
            cells = [clean_text(v) for v in row]
            tokens = [c for c in cells if c != ""]
            if not tokens:
                empty_rows_count += 1
                continue

            if len(tokens) == 1 and not is_station_code(tokens[0]):
                if re.match(r"^(Table|Water\s+Quality)", tokens[0], re.IGNORECASE):
                    active_title = tokens[0]
                skipped_rows_count += 1
                continue

            if not is_station_code(tokens[0]):
                skipped_rows_count += 1
                continue

            station_code = tokens[0]
            has_trailing_beyond_20 = any(c != "" for c in cells[21:])

            # Case A: Standard 21-column layout (cols 0..20 hold exact positions, blanks stay in place)
            if not has_trailing_beyond_20 and len(cells) >= 3 and is_station_code(cells[0]):
                padded = cells[:21] + [""] * max(0, 21 - len(cells))
                location_raw = padded[1]
                state_raw = padded[2]
                wq_cells = padded[3:21]
                if location_raw == "" or state_raw == "":
                    quarantine_records.append(
                        {
                            "source_file": fname,
                            "sheet_name": sname,
                            "excel_row_num": r_idx + 1,
                            "station_code": station_code,
                            "expected_tokens": expected_token_len,
                            "actual_tokens": len(tokens),
                            "reason": "MISSING_LOCATION_OR_STATE_IN_FIXED_COLS",
                            "raw_tokens_joined": " | ".join(tokens),
                        }
                    )
                    continue
            # Case B: Wide spacer-column sheet -> require exact 21 tokens
            else:
                if len(tokens) != expected_token_len:
                    quarantine_records.append(
                        {
                            "source_file": fname,
                            "sheet_name": sname,
                            "excel_row_num": r_idx + 1,
                            "station_code": station_code,
                            "expected_tokens": expected_token_len,
                            "actual_tokens": len(tokens),
                            "reason": "WIDE_SHEET_TOKEN_COUNT_MISMATCH",
                            "raw_tokens_joined": " | ".join(tokens),
                        }
                    )
                    continue
                location_raw = tokens[1]
                state_raw = tokens[2]
                wq_cells = tokens[3:]

            river_raw = extract_river_from_context(active_title, location_raw)

            rec: dict[str, object] = {
                "nwmp_record_id": f"NWMP_2022_MAJ_{station_code}_{len(clean_records)+1:04d}",
                "year": 2022,
                "river_category": "MAJOR",
                "source_file": fname,
                "sheet_name": sname,
                "excel_row_num": r_idx + 1,
                "station_code": station_code,
                "monitoring_location_raw": location_raw,
                "river_name_inferred": river_raw,
                "state_name_raw": state_raw,
            }

            row_unparseable = False
            for p_idx, (p_key, _, p_min_valid, p_max_valid) in enumerate(PARAM_DEFS_9):
                raw_min_tok = wq_cells[2 * p_idx]
                raw_max_tok = wq_cells[2 * p_idx + 1]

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

            if row_unparseable:
                quarantine_records.append(
                    {
                        "source_file": fname,
                        "sheet_name": sname,
                        "excel_row_num": r_idx + 1,
                        "station_code": station_code,
                        "expected_tokens": expected_token_len,
                        "actual_tokens": len(tokens),
                        "reason": "UNPARSEABLE_WQ_TOKEN",
                        "raw_tokens_joined": " | ".join(tokens),
                    }
                )
                continue

            clean_records.append(rec)

    wb.close()

    df = pd.DataFrame(clean_records)
    quar_df = pd.DataFrame(
        quarantine_records,
        columns=[
            "source_file",
            "sheet_name",
            "excel_row_num",
            "station_code",
            "expected_tokens",
            "actual_tokens",
            "reason",
            "raw_tokens_joined",
        ],
    )

    primary_csv = config.INTERIM_DIR / "nwmp_major_2022_clean.csv"
    backup_csv = config.CLEANED_BACKUP_DIR / "nwmp_major_2022_clean.csv"
    quar_csv = config.AUDITS_DIR / "step05a5_nwmp_major_2022_quarantine.csv"

    df.to_csv(primary_csv, index=False, encoding="utf-8")
    df.to_csv(backup_csv, index=False, encoding="utf-8")
    quar_df.to_csv(quar_csv, index=False, encoding="utf-8")

    # =========================================================================
    # MANDATORY POST-SAVE RELOAD & CONTENT VERIFICATION GATE
    # =========================================================================
    reloaded = pd.read_csv(primary_csv, dtype={"station_code": str, "year": int})

    accounted_rows = len(reloaded) + len(quar_df) + skipped_rows_count + empty_rows_count
    assert accounted_rows == total_raw_rows, (
        f"[FAIL] Row accounting mismatch: {accounted_rows} != {total_raw_rows}!"
    )
    assert len(reloaded) == len(df) and len(reloaded) > 1000, (
        f"[FAIL] Unexpected clean row count: {len(reloaded)}"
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

    for p_key, _, p_min_v, p_max_v in PARAM_DEFS_9:
        c_min = f"{p_key}_min"
        c_max = f"{p_key}_max"
        v_min = reloaded[c_min].dropna()
        v_max = reloaded[c_max].dropna()
        assert ((v_min >= p_min_v) & (v_min <= p_max_v)).all(), f"[FAIL] Out-of-range in {c_min}"
        assert ((v_max >= p_min_v) & (v_max <= p_max_v)).all(), f"[FAIL] Out-of-range in {c_max}"
        both = reloaded[[c_min, c_max]].dropna()
        assert (both[c_min] <= both[c_max]).all(), f"[FAIL] Found min > max inversion in {p_key}"

    audit_meta = {
        "output_name": "nwmp_major_2022_clean.csv",
        "processing_phase": "Phase 1 - Step 5a-5 (Single File: nwmp_major_2022.xlsx)",
        "source_file": str(fpath),
        "processing_date_utc": datetime.now(timezone.utc).isoformat(),
        "sheets_processed": 41,
        "raw_sheet_rows_total": total_raw_rows,
        "skipped_non_data_rows": skipped_rows_count,
        "empty_rows_count": empty_rows_count,
        "clean_station_rows": int(len(reloaded)),
        "unique_station_codes": int(reloaded["station_code"].nunique()),
        "quarantined_anomaly_rows": int(len(quar_df)),
        "saved_locations": {
            "primary_csv": str(primary_csv),
            "backup_csv": str(backup_csv),
            "quarantine_csv": str(quar_csv),
        },
        "completion_status": "PASSED_VERIFIED_ON_DISK",
    }
    audit_json_path = config.AUDITS_DIR / "step05a5_nwmp_major_2022_audit.json"
    audit_json_path.write_text(json.dumps(audit_meta, indent=2), encoding="utf-8")

    print("\n=== STEP 5a-5 POST-SAVE VALIDATION SUMMARY ===")
    print(
        f"  [PASS] Row accounting: {skipped_rows_count} header/index + {empty_rows_count} blank + "
        f"{len(reloaded)} clean + {len(quar_df)} quarantined = {total_raw_rows} total raw rows"
    )
    print(f"  [PASS] Unique station codes: {reloaded['station_code'].nunique()}")
    print(f"  [PASS] Quarantined shifted/anomalous rows: {len(quar_df)} (logged to {quar_csv})")
    print("\nSaved Files:")
    print(f"  Primary CSV:    {primary_csv}")
    print(f"  Backup CSV:     {backup_csv}")
    print(f"  Quarantine CSV: {quar_csv}")
    print(f"  Audit JSON:     {audit_json_path}")
    print("\nPreview (First 5 rows):")
    preview_cols = [
        "nwmp_record_id",
        "sheet_name",
        "station_code",
        "river_name_inferred",
        "state_name_raw",
        "do_mgl_min",
        "do_mgl_max",
        "bod_mgl_min",
        "bod_mgl_max",
    ]
    print(reloaded[preview_cols].head(5).to_string(index=False))
    if len(quar_df) > 0:
        print("\nQuarantined Anomaly Rows:")
        print(
            quar_df[["sheet_name", "excel_row_num", "station_code", "actual_tokens", "reason"]].to_string(
                index=False
            )
        )
    print("\nVERDICT: STEP 5a-5 (nwmp_major_2022.xlsx) PASSED 100% (VERIFIED ON DISK)!")


if __name__ == "__main__":
    main()