r"""
Step 5a (Part 1 - Read-Only Audit): Inspect all raw CPCB NWMP Excel workbooks.
Scans sheets, header rows, column names, and row counts before normalization.
"""

import sys
from pathlib import Path
import openpyxl

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config  # noqa: E402


def main() -> None:
    nwmp_dir = config.RAW_DIR / "nwmp_excel"
    print("=== STEP 5a-1: READ-ONLY AUDIT OF RAW NWMP EXCEL WORKBOOKS ===")
    print(f"Scanning directory: {nwmp_dir}")

    if not nwmp_dir.is_dir():
        print(f"[FAIL] Directory not found: {nwmp_dir}")
        sys.exit(1)

    xlsx_files = sorted(nwmp_dir.glob("*.xlsx"))
    print(f"Found {len(xlsx_files)} Excel files: {[f.name for f in xlsx_files]}\n")
    if len(xlsx_files) == 0:
        print("[FAIL] No .xlsx files found in data/raw/nwmp!")
        sys.exit(1)

    for fpath in xlsx_files:
        print("=" * 80)
        print(f"FILE: {fpath.name}")
        wb = openpyxl.load_workbook(fpath, read_only=True, data_only=True)
        print(f"Sheets ({len(wb.sheetnames)}): {wb.sheetnames}")
        for sname in wb.sheetnames:
            ws = wb[sname]
            preview_rows = []
            for idx, row in enumerate(ws.iter_rows(values_only=True)):
                if idx < 8:
                    non_empty = [
                        (i, str(v).strip())
                        for i, v in enumerate(row)
                        if v is not None and str(v).strip() != ""
                    ]
                    preview_rows.append((idx, non_empty))
                else:
                    break
            print(f"  Sheet '{sname}' (max_row={ws.max_row}, max_col={ws.max_column}):")
            for idx, ne in preview_rows:
                print(f"    Row {idx}: {ne[:12]}{' ...' if len(ne) > 12 else ''}")
        wb.close()
        print()


if __name__ == "__main__":
    main()