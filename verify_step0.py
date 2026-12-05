import json
import sys
import importlib
from pathlib import Path

BASE_DIR = Path(r"D:\6sdg6")

REQUIRED_DIRS = [
    "data/raw/nwmp_excel",
    "data/raw/nwmp_pdf",
    "data/raw/census",
    "data/raw/gadm",
    "data/raw/phase3_risk",
    "data/interim",
    "data/crosswalks",
    "data/processed/phase01",
    "audits",
    "src/phase01",
]

PHASE1_PACKAGES = [
    "pandas",
    "numpy",
    "openpyxl",
    "pyarrow",
    "geopandas",
    "shapely",
    "pyproj",
    "pdfplumber",
]

errors = []
warnings = []
lines = []

def log(msg=""):
    print(msg)
    lines.append(msg)

log(f"=== STEP 0 VERIFICATION REPORT: {BASE_DIR} ===\n")

# 1. Directory Check
log("1. Checking folder structure...")
if not BASE_DIR.exists():
    log(f"  [FAIL] Base directory not found: {BASE_DIR}")
    sys.exit(1)

for rel in REQUIRED_DIRS:
    p = BASE_DIR / rel
    if p.is_dir():
        log(f"  [PASS] {rel}")
    else:
        log(f"  [FAIL] Missing folder: {rel}")
        errors.append(f"Missing folder: {rel}")

# Check config.py & requirements.txt
for rel in ["src/config.py", "requirements.txt"]:
    p = BASE_DIR / rel
    if p.is_file() and p.stat().st_size > 0:
        log(f"  [PASS] {rel} ({p.stat().st_size:,} bytes)")
    else:
        log(f"  [WARN] Missing or empty: {rel}")
        warnings.append(f"Missing or empty: {rel}")

# 2. Check Raw Files
log("\n2. Checking raw datasets...")

def list_real_files(folder_rel):
    p = BASE_DIR / folder_rel
    if not p.exists():
        return []
    return sorted([f for f in p.iterdir() if f.is_file() and not f.name.startswith("~$")])

# 2a. NWMP Excel (must be exactly 6)
nwmp_xls = [f for f in list_real_files("data/raw/nwmp_excel") if f.suffix.lower() == ".xlsx"]
log(f"  NWMP Excel files ({len(nwmp_xls)}/6):")
for f in nwmp_xls:
    log(f"    - {f.name} ({f.stat().st_size:,} bytes)")
if len(nwmp_xls) != 6:
    errors.append(f"Expected exactly 6 NWMP .xlsx files, found {len(nwmp_xls)}")

# 2b. NWMP PDFs (must be 6)
nwmp_pdfs = [f for f in list_real_files("data/raw/nwmp_pdf") if f.suffix.lower() == ".pdf"]
log(f"  NWMP PDF files ({len(nwmp_pdfs)}/6):")
for f in nwmp_pdfs:
    log(f"    - {f.name}")
if len(nwmp_pdfs) != 6:
    warnings.append(f"Expected 6 NWMP reference PDFs, found {len(nwmp_pdfs)}")

# 2c. Census (1 PCA + 1 Town Directory)
census_files = list_real_files("data/raw/census")
log(f"  Census files ({len(census_files)}):")
for f in census_files:
    log(f"    - {f.name} ({f.stat().st_size:,} bytes)")
pca_like = [f for f in census_files if "pca" in f.name.lower()]
if len(pca_like) > 1:
    warnings.append(f"Multiple PCA-like files in data/raw/census: {[f.name for f in pca_like]}. Keep only 1 canonical PCA.")
if len(census_files) < 2:
    errors.append("Expected 2 files in data/raw/census (1 District PCA + 1 Census 2011 Town Directory Option #4).")

# 2d. GADM (Level 2 + unzipped Level 3)
gadm_files = list_real_files("data/raw/gadm")
log(f"  GADM files ({len(gadm_files)}):")
for f in gadm_files:
    log(f"    - {f.name} ({f.stat().st_size:,} bytes)")
if any(f.suffix.lower() == ".zip" for f in gadm_files):
    errors.append("Found .zip file in data/raw/gadm — unzip gadm41_IND_3.json first and remove the .zip.")
gadm_l2 = [f for f in gadm_files if "ind_2" in f.name.lower() and f.suffix.lower() in (".geojson", ".json", ".gpkg")]
gadm_l3 = [f for f in gadm_files if "ind_3" in f.name.lower() and f.suffix.lower() in (".geojson", ".json", ".gpkg")]
if not gadm_l2:
    errors.append("Missing GADM Level 2 file (gadm41_IND_2.geojson) in data/raw/gadm.")
if not gadm_l3:
    errors.append("Missing unzipped GADM Level 3 file (gadm41_IND_3.json) in data/raw/gadm.")

# 2e. Phase 3 Risk files
p3_files = list_real_files("data/raw/phase3_risk")
log(f"  Phase 3 Risk files ({len(p3_files)}):")
for f in p3_files:
    log(f"    - {f.name}")
if len(p3_files) < 4:
    warnings.append(f"Found only {len(p3_files)} files in data/raw/phase3_risk (expected Polluted Stretches 2022, CEPI 2016, Audit 2020, AR 2022-23).")

# 3. Scan for banned/out-of-scope files
log("\n3. Scanning for out-of-scope or temporary files...")
raw_root = BASE_DIR / "data/raw"
if raw_root.exists():
    for f in raw_root.rglob("*"):
        if f.is_file():
            lname = f.name.lower()
            if "lake" in lname:
                errors.append(f"Out-of-scope file found (remove it): {f.relative_to(BASE_DIR)}")
            if f.name.startswith("~$"):
                warnings.append(f"Open Excel lock file detected (close Excel): {f.relative_to(BASE_DIR)}")

# 4. Python packages & CRS check
log("\n4. Checking Phase 1 Python packages & Projected CRS...")
log(f"  Python: {sys.version.split()[0]}")
installed_ok = {}
for pkg in PHASE1_PACKAGES:
    try:
        mod = importlib.import_module(pkg)
        ver = getattr(mod, "__version__", "installed")
        log(f"  [PASS] {pkg} == {ver}")
        installed_ok[pkg] = True
    except ImportError:
        log(f"  [FAIL] Missing package: {pkg}")
        errors.append(f"Missing Python package: {pkg}")
        installed_ok[pkg] = False

if installed_ok.get("pyproj"):
    try:
        import pyproj
        crs = pyproj.CRS.from_epsg(7755)
        log(f"  [PASS] CRS EPSG:7755 -> {crs.name}")
    except Exception as e:
        errors.append(f"CRS EPSG:7755 check failed: {e}")

# 5. Smoke-test reading NWMP Excel & GADM JSON files (read-only)
log("\n5. Smoke-testing raw file readability (read-only)...")
if installed_ok.get("openpyxl"):
    import openpyxl
    for f in nwmp_xls:
        try:
            wb = openpyxl.load_workbook(f, read_only=True)
            log(f"  [PASS] {f.name}: {len(wb.sheetnames)} sheet(s)")
            wb.close()
        except Exception as e:
            errors.append(f"Cannot read Excel file {f.name}: {e}")

for label, flist, expected in [("GADM L2", gadm_l2, 676), ("GADM L3", gadm_l3, 2347)]:
    if flist and flist[0].suffix.lower() in (".json", ".geojson"):
        try:
            with open(flist[0], "r", encoding="utf-8") as fp:
                obj = json.load(fp)
            cnt = len(obj.get("features", []))
            status = "PASS" if cnt == expected else "WARN"
            log(f"  [{status}] {label} ({flist[0].name}): {cnt} features (expected {expected})")
            if cnt != expected:
                warnings.append(f"{label} feature count is {cnt}, expected {expected}")
        except Exception as e:
            errors.append(f"Failed to read {label} ({flist[0].name}): {e}")

# 6. Final Verdict & Save Audit Log
log("\n" + "=" * 60)
if warnings:
    log(f"WARNINGS ({len(warnings)}):")
    for w in warnings:
        log(f"  - {w}")
if errors:
    log(f"ERRORS ({len(errors)}):")
    for e in errors:
        log(f"  - {e}")
    log("\nVERDICT: FIX ERRORS ABOVE BEFORE STARTING STEP 1.")
else:
    log("VERDICT: ALL STEP 0 CHECKS PASSED! Ready for Step 1 (Census PCA Normalization).")

audit_dir = BASE_DIR / "audits"
if audit_dir.is_dir():
    out_file = audit_dir / "step0_setup_verification.txt"
    out_file.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved audit report to: {out_file}")

if errors:
    sys.exit(1)