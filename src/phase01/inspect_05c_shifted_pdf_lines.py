
r"""
Step 5c: Fast PyPDF Raw-Stream Lookup & Recovery for the Remaining 11 Shifted Rows

Purpose:
  - Uses fast C-level stream/text search (pypdf or pdfplumber on matched pages only)
    to extract the exact raw lines for the 11 remaining shifted-cell rows from:
      1. data/raw/nwmp_pdf/Water_Quality_data_of_River_2019 Med_Min.pdf (stations 2878, 2870)
      2. data/raw/nwmp_pdf/WQuality_River-Data-2019.pdf (stations 1236, 2100, 2114, 3305)
      3. data/raw/nwmp_pdf/WQuality_River-Data-2022.pdf (stations 1409, 2, 2419, 3925, 1184)
  - Prints the exact PDF lines on screen so you can inspect and verify every value before merging.
"""

import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config  # noqa: E402


def clean_text(val: object) -> str:
    if val is None:
        return ""
    s = str(val).replace("\xa0", " ").replace("\n", " ").replace("\r", " ")
    return re.sub(r"\s+", " ", s).strip()


def fast_find_pages_with_codes(pdf_path: Path, codes: set[str], keywords: set[str]) -> dict[int, str]:
    matched_pages: dict[int, str] = {}
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(pdf_path))
        print(f"Scanning {pdf_path.name} ({len(reader.pages)} pages) via pypdf...", flush=True)
        for idx, page in enumerate(reader.pages):
            txt = page.extract_text() or ""
            upper_txt = txt.upper()
            if any(kw in upper_txt for kw in keywords) and any(c in txt for c in codes):
                matched_pages[idx + 1] = txt
        return matched_pages
    except ImportError:
        import pdfplumber
        with pdfplumber.open(pdf_path) as pdf:
            print(f"Scanning {pdf_path.name} ({len(pdf.pages)} pages) via pdfplumber...", flush=True)
            for idx, page in enumerate(pdf.pages):
                raw_chars = "".join(c.get("text", "") for c in page.chars)
                upper_raw = raw_chars.upper()
                if any(kw in upper_raw for kw in keywords) and any(c in raw_chars for c in codes):
                    matched_pages[idx + 1] = page.extract_text() or ""
        return matched_pages


def main() -> None:
    print("=== STEP 5c: TARGETED PDF LOOKUP FOR THE 11 SHIFTED-CELL STATIONS ===")

    targets = [
        {
            "pdf": config.RAW_DIR / "nwmp_pdf" / "Water_Quality_data_of_River_2019 Med_Min.pdf",
            "codes": {"2878", "2870"},
            "keywords": {"LOKCHAO", "THOUBAL", "MANIPUR"},
        },
        {
            "pdf": config.RAW_DIR / "nwmp_pdf" / "WQuality_River-Data-2019.pdf",
            "codes": {"1236", "2100", "2114", "3305"},
            "keywords": {"CHOTA TAWA", "GOUR", "KUNDA", "BANJAR"},
        },
        {
            "pdf": config.RAW_DIR / "nwmp_pdf" / "WQuality_River-Data-2022.pdf",
            "codes": {"1409", "2419", "3925", "1184"},
            "keywords": {"SABARMATI", "KHARASROTA", "LINGIRA", "BHIMA"},
        },
    ]

    for t in targets:
        pages = fast_find_pages_with_codes(t["pdf"], t["codes"], t["keywords"])
        print(f"\n>>> {t['pdf'].name} -> Matched Pages: {list(pages.keys())}")
        for pno, txt in pages.items():
            print(f"--- Page {pno} ---")
            for ln in txt.splitlines():
                s = clean_text(ln)
                if any(re.search(rf"\b{re.escape(c)}\b", s) for c in t["codes"] | {"2"}) or any(
                    kw in s.upper() for kw in t["keywords"]
                ):
                    print(f"  {s}")


if __name__ == "__main__":
    main()