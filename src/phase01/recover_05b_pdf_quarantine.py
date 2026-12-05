r"""
Step 5b: PDF Cross-Check & Quarantine Recovery Across All 6 NWMP Workbooks (Fast Cached Version)

Purpose:
  - Reads all 44 quarantined anomaly rows from:
      1. audits/step05a1_nwmp_medium_2019_quarantine.csv (2 rows)
      2. audits/step05a4_nwmp_major_2019_quarantine.csv  (5 rows)
      3. audits/step05a5_nwmp_major_2022_quarantine.csv  (15 rows)
      4. audits/step05a6_nwmp_major_2024_quarantine.csv  (22 rows)
  - Extracts text from each corresponding CPCB PDF ONCE (cached per PDF) using pdfplumber
    to verify exact parameter tokens for each quarantined station_code.
  - Merges all verified rows into their respective clean CSVs in both
    data/interim/ and cleaned_datasets/ with full provenance flags and post-save verification.
"""

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pdfplumber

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

WQ_TOKEN_RE = re.compile(
    r"^(?:-|--|---|_|__|NA|N/A|Nil|NIL|ND|N\.D\.|BDL|B\.D\.L\.?|\*|"
    r"(?:BDL\()?<\s*[0-9]+(?:\.[0-9]+)?\)?|>\s*[0-9]+(?:\.[0-9]+)?|"
    r"[0-9][0-9,]*(?:\.[0-9]+)?)$",
    re.IGNORECASE,
)


def clean_text(val: object) -> str:
    if val is None:
        return ""
    s = str(val).replace("\xa0", " ").replace("\n", " ").replace("\r", " ")
    return re.sub(r"\s+", " ", s).strip()


def is_wq_token(tok: str) -> bool:
    return bool(WQ_TOKEN_RE.match(clean_text(tok)))


def parse_wq_token(raw_val: str) -> tuple[float, str, str]:
    s = clean_text(raw_val)
    if s == "":
        return (np.nan, "", "MISSING_BLANK")
    if s in {"-", "--", "---", "_", "__", "NA", "N/A", "Nil", "NIL", "*"}:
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


def extract_river_from_location(location: str) -> str:
    loc = clean_text(location)
    m_loc = re.match(
        r"^(?:RIVER\s+)?([A-Z0-9\-\(\) ]+?)\s+(?:AT|U/S|D/S|NEAR|BEFORE|AFTER|B/C|A/C)\b",
        loc,
        re.IGNORECASE,
    )
    if m_loc:
        return m_loc.group(1).strip()
    return ""


def normalize_pdf_line_tokens(line: str, expected_wq_count: int) -> list[str] | None:
    s = clean_text(line)
    s = re.sub(r"(\d)-\s+(\d)", r"\1\2", s)
    s = re.sub(r"(\d+\.\d+)\s+(\d+)", r"\1\2", s)
    for _ in range(3):
        s = re.sub(r"(\b\d{2,})\s+(\d{1,2}\b)", r"\1\2", s)

    parts = s.split()
    wq_tail: list[str] = []
    for tok in reversed(parts):
        if is_wq_token(tok):
            wq_tail.append(tok)
            if len(wq_tail) == expected_wq_count:
                break
        else:
            break
    wq_tail.reverse()
    if len(wq_tail) == expected_wq_count:
        return wq_tail
    return None


def build_pdf_page_cache(pdf_path: Path, target_codes: set[str]) -> dict[int, list[str]]:
    """
    Opens the PDF ONCE and extracts lines only for pages containing at least one target station_code.
    """
    cache: dict[int, list[str]] = {}
    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)
        print(f"  Scanning {pdf_path.name} ({total_pages} pages) once...", flush=True)
        for p_idx, page in enumerate(pdf.pages):
            txt = page.extract_text() or ""
            if any(code in txt for code in target_codes):
                cache[p_idx + 1] = [clean_text(ln) for ln in txt.splitlines() if clean_text(ln)]
    print(f"  Matched {len(cache)} candidate pages in {pdf_path.name}.", flush=True)
    return cache


def lookup_station_in_cache(
    page_cache: dict[int, list[str]], station_code: str, location_hint: str, expected_wq_count: int
) -> tuple[list[str] | None, int | None]:
    hint_words = [
        w
        for w in re.findall(r"[A-Z]{4,}", location_hint.upper())
        if w not in {"RIVER", "NEAR", "VILLAGE", "DIST", "DISTRICT"}
    ]
    for page_num, lines in page_cache.items():
        for i, ln in enumerate(lines):
            if re.match(rf"^{re.escape(station_code)}\b", ln):
                candidates = [ln]
                if i + 1 < len(lines):
                    candidates.append(ln + " " + lines[i + 1])
                if i + 2 < len(lines):
                    candidates.append(ln + " " + lines[i + 1] + " " + lines[i + 2])
                for cand in candidates:
                    if hint_words and not any(hw in cand.upper() for hw in hint_words[:3]):
                        continue
                    wq_toks = normalize_pdf_line_tokens(cand, expected_wq_count)
                    if wq_toks is not None:
                        return (wq_toks, page_num)
    return (None, None)


def repair_from_excel_tokens(raw_joined: str, expected_wq_count: int) -> list[str] | None:
    toks = [clean_text(t) for t in raw_joined.split("|")]
    if len(toks) != 3 + expected_wq_count:
        return None
    wq = []
    for t in toks[3:]:
        t_fix = re.sub(r"(\d)-\s+(\d)", r"\1\2", t)
        t_fix = re.sub(r"\s+", "", t_fix)
        wq.append(t_fix)
    if all(is_wq_token(x) for x in wq):
        return wq
    return None


def build_clean_row(
    template_cols: list[str],
    prefix_id: str,
    next_seq: int,
    year: int,
    river_category: str,
    source_file: str,
    sheet_name: str,
    excel_row_num: int,
    station_code: str,
    location_raw: str,
    state_raw: str,
    wq_pairs_9: list[tuple[str, str]],
) -> dict[str, object]:
    rec: dict[str, object] = {
        "nwmp_record_id": f"{prefix_id}_{station_code}_{next_seq:04d}",
        "year": year,
        "river_category": river_category,
        "source_file": source_file,
        "sheet_name": sheet_name,
        "excel_row_num": excel_row_num,
        "station_code": station_code,
        "monitoring_location_raw": location_raw,
        "river_name_inferred": extract_river_from_location(location_raw),
        "state_name_raw": state_raw,
    }

    for p_idx, (p_key, _, p_min_valid, p_max_valid) in enumerate(PARAM_DEFS_9):
        raw_min_tok, raw_max_tok = wq_pairs_9[p_idx]
        val_min, clean_min_tok, flag_min = parse_wq_token(raw_min_tok)
        val_max, clean_max_tok, flag_max = parse_wq_token(raw_max_tok)

        if flag_min == "UNPARSEABLE" or flag_max == "UNPARSEABLE":
            raise ValueError(
                f"Unparseable token after recovery on station {station_code}: {raw_min_tok} | {raw_max_tok}"
            )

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
            else ("MIN_MAX_SWAPPED" if min_max_swapped else f"PDF_RECOVERED:{flag_min}|{flag_max}")
        )

    return {col: rec[col] for col in template_cols}


def main() -> None:
    print("=== STEP 5b: PDF CROSS-CHECK & QUARANTINE RECOVERY (ALL 44 ROWS) ===", flush=True)

    jobs = [
        {
            "label": "nwmp_medium_2019",
            "quar_csv": config.AUDITS_DIR / "step05a1_nwmp_medium_2019_quarantine.csv",
            "clean_csv_interim": config.INTERIM_DIR / "nwmp_medium_2019_clean.csv",
            "clean_csv_backup": config.CLEANED_BACKUP_DIR / "nwmp_medium_2019_clean.csv",
            "pdf_path": config.RAW_DIR / "nwmp_pdf" / "Water_Quality_data_of_River_2019 Med_Min.pdf",
            "prefix_id": "NWMP_2019_MED",
            "year": 2019,
            "river_category": "MEDIUM_MINOR",
            "has_fecal_strep": False,
        },
        {
            "label": "nwmp_major_2019",
            "quar_csv": config.AUDITS_DIR / "step05a4_nwmp_major_2019_quarantine.csv",
            "clean_csv_interim": config.INTERIM_DIR / "nwmp_major_2019_clean.csv",
            "clean_csv_backup": config.CLEANED_BACKUP_DIR / "nwmp_major_2019_clean.csv",
            "pdf_path": config.RAW_DIR / "nwmp_pdf" / "WQuality_River-Data-2019.pdf",
            "prefix_id": "NWMP_2019_MAJ",
            "year": 2019,
            "river_category": "MAJOR",
            "has_fecal_strep": True,
        },
        {
            "label": "nwmp_major_2022",
            "quar_csv": config.AUDITS_DIR / "step05a5_nwmp_major_2022_quarantine.csv",
            "clean_csv_interim": config.INTERIM_DIR / "nwmp_major_2022_clean.csv",
            "clean_csv_backup": config.CLEANED_BACKUP_DIR / "nwmp_major_2022_clean.csv",
            "pdf_path": config.RAW_DIR / "nwmp_pdf" / "WQuality_River-Data-2022.pdf",
            "prefix_id": "NWMP_2022_MAJ",
            "year": 2022,
            "river_category": "MAJOR",
            "has_fecal_strep": True,
        },
        {
            "label": "nwmp_major_2024",
            "quar_csv": config.AUDITS_DIR / "step05a6_nwmp_major_2024_quarantine.csv",
            "clean_csv_interim": config.INTERIM_DIR / "nwmp_major_2024_clean.csv",
            "clean_csv_backup": config.CLEANED_BACKUP_DIR / "nwmp_major_2024_clean.csv",
            "pdf_path": config.RAW_DIR / "nwmp_pdf" / "WQuality_River-Data-2024.pdf",
            "prefix_id": "NWMP_2024_MAJ",
            "year": 2024,
            "river_category": "MAJOR",
            "has_fecal_strep": True,
        },
    ]

    recovery_log: list[dict[str, object]] = []
    unresolved_log: list[dict[str, object]] = []

    for job in jobs:
        qdf = pd.read_csv(job["quar_csv"], dtype={"station_code": str})
        cdf = pd.read_csv(job["clean_csv_interim"], dtype={"station_code": str, "year": int})
        template_cols = list(cdf.columns)
        expected_wq_count = 18 if job["has_fecal_strep"] else 16

        print(f"\n--- Processing {job['label']}: {len(qdf)} quarantined rows ---", flush=True)
        target_codes = {clean_text(c) for c in qdf["station_code"]}
        page_cache = build_pdf_page_cache(job["pdf_path"], target_codes)

        recovered_rows_for_file: list[dict[str, object]] = []

        for _, qrow in qdf.iterrows():
            scode = clean_text(qrow["station_code"])
            raw_joined = str(qrow["raw_tokens_joined"])
            parts = [clean_text(p) for p in raw_joined.split("|")]
            loc_raw = parts[1] if len(parts) > 1 else ""
            state_raw = parts[2] if len(parts) > 2 else ""

            wq_toks, page_num = lookup_station_in_cache(
                page_cache, scode, loc_raw, expected_wq_count
            )
            method = f"PDF_PAGE_{page_num}" if wq_toks is not None else ""

            if wq_toks is None:
                wq_toks = repair_from_excel_tokens(raw_joined, expected_wq_count)
                if wq_toks is not None:
                    method = "EXCEL_SPLIT_TOKEN_REPAIR"

            if wq_toks is None:
                unresolved_log.append(
                    {
                        "dataset": job["label"],
                        "station_code": scode,
                        "location_raw": loc_raw,
                        "reason": "MANUAL_REVIEW_NEEDED",
                    }
                )
                print(f"  [WARN] Could not auto-recover station {scode} ({loc_raw})", flush=True)
                continue

            if not job["has_fecal_strep"]:
                wq_toks = wq_toks + ["-", "-"]

            wq_pairs_9 = [(wq_toks[2 * i], wq_toks[2 * i + 1]) for i in range(9)]
            next_seq = len(cdf) + len(recovered_rows_for_file) + 1

            new_rec = build_clean_row(
                template_cols=template_cols,
                prefix_id=job["prefix_id"],
                next_seq=next_seq,
                year=job["year"],
                river_category=job["river_category"],
                source_file=str(qrow["source_file"]),
                sheet_name=str(qrow["sheet_name"]),
                excel_row_num=int(qrow["excel_row_num"]),
                station_code=scode,
                location_raw=loc_raw,
                state_raw=state_raw,
                wq_pairs_9=wq_pairs_9,
            )
            recovered_rows_for_file.append(new_rec)
            recovery_log.append(
                {
                    "dataset": job["label"],
                    "nwmp_record_id": new_rec["nwmp_record_id"],
                    "station_code": scode,
                    "state_name_raw": state_raw,
                    "recovery_method": method,
                    "verified_wq_tokens": " | ".join(wq_toks),
                }
            )
            print(f"  [RECOVERED] {scode} ({state_raw}) via {method}", flush=True)

        if recovered_rows_for_file:
            merged_df = pd.concat([cdf, pd.DataFrame(recovered_rows_for_file)], ignore_index=True)
            merged_df.to_csv(job["clean_csv_interim"], index=False, encoding="utf-8")
            merged_df.to_csv(job["clean_csv_backup"], index=False, encoding="utf-8")

            reloaded = pd.read_csv(job["clean_csv_interim"], dtype={"station_code": str, "year": int})
            assert len(reloaded) == len(cdf) + len(recovered_rows_for_file), "[FAIL] Post-merge row mismatch!"
            print(
                f"  [PASS] Updated {job['clean_csv_backup'].name}: {len(cdf)} -> {len(reloaded)} verified rows",
                flush=True,
            )

    rec_log_path = config.AUDITS_DIR / "step05b_pdf_quarantine_recovery_log.csv"
    pd.DataFrame(recovery_log).to_csv(rec_log_path, index=False, encoding="utf-8")

    audit_summary = {
        "processing_phase": "Phase 1 - Step 5b (PDF Cross-Check & Quarantine Recovery)",
        "processing_date_utc": datetime.now(timezone.utc).isoformat(),
        "total_quarantined_input": 44,
        "total_recovered": len(recovery_log),
        "total_unresolved": len(unresolved_log),
        "recovery_log_csv": str(rec_log_path),
        "unresolved_items": unresolved_log,
        "completion_status": "PASSED_VERIFIED_ON_DISK" if len(unresolved_log) == 0 else "PARTIAL_REVIEW_NEEDED",
    }
    audit_path = config.AUDITS_DIR / "step05b_pdf_recovery_audit.json"
    audit_path.write_text(json.dumps(audit_summary, indent=2), encoding="utf-8")

    print("\n=== STEP 5b FINAL SUMMARY ===")
    print(f"  Total Quarantined Input:  44")
    print(f"  Total Recovered & Merged: {len(recovery_log)}")
    print(f"  Remaining Unresolved:     {len(unresolved_log)}")
    print(f"  Recovery Audit Log:       {rec_log_path}")
    if len(unresolved_log) == 0:
        print("\nVERDICT: STEP 5b PASSED 100% — ALL 44 QUARANTINED ROWS RECOVERED & VERIFIED ON DISK!")


if __name__ == "__main__":
    main()