
import os
import sys
import shutil
import subprocess
from pathlib import Path

BASE = Path(r"D:\6sdg6")
SOURCE = Path(r"C:\Users\DELL\Desktop\main EL src\final el\final sources")

# 1. Required project folders
FOLDERS = [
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

print("\n=== PHASE 1 AUTOMATED SETUP ===")

BASE.mkdir(parents=True, exist_ok=True)

for folder in FOLDERS:
    (BASE / folder).mkdir(parents=True, exist_ok=True)
    print("[OK] Folder:", folder)

# 2. Create config.py only if absent or empty
config = BASE / "src" / "config.py"

if not config.exists() or config.stat().st_size == 0:
    config.write_text(
        'from pathlib import Path\n'
        'BASE_DIR = Path(r"D:\\6sdg6")\n'
        'DATA_DIR = BASE_DIR / "data"\n'
        'RAW_DIR = DATA_DIR / "raw"\n'
        'INTERIM_DIR = DATA_DIR / "interim"\n'
        'PROCESSED_DIR = DATA_DIR / "processed"\n'
        'AUDIT_DIR = BASE_DIR / "audits"\n',
        encoding="utf-8"
    )
print("[OK] config.py")

# 3. Create requirements.txt only if absent or empty
requirements = BASE / "requirements.txt"

packages = [
    "pandas",
    "numpy",
    "openpyxl",
    "pyarrow",
    "geopandas",
    "shapely",
    "pyproj",
    "pdfplumber",
]

if not requirements.exists() or requirements.stat().st_size == 0:
    requirements.write_text("\n".join(packages) + "\n", encoding="utf-8")
print("[OK] requirements.txt")

# 4. Install missing Phase 1 packages
print("\nChecking/installing required packages...")

for package in packages:
    module = package.replace("-", "_")
    result = subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        print("[INSTALLING]", package)
        install = subprocess.run(
            [sys.executable, "-m", "pip", "install", package]
        )
        if install.returncode != 0:
            print("[ERROR] Installation failed:", package)
    else:
        print("[PASS]", package)

# 5. Discover possible source datasets.
# Copy only files whose names clearly identify their category.
# Never move or delete source files.

search_roots = [SOURCE, Path(r"C:\Users\DELL\Desktop")]
search_roots = [p for p in search_roots if p.exists()]

def classify(name):
    n = name.lower()
    ext = Path(n).suffix

    if "gadm41_ind_2" in n and ext in (".json", ".geojson", ".gpkg"):
        return "data/raw/gadm"

    if "gadm41_ind_3" in n and ext in (".json", ".geojson", ".gpkg"):
        return "data/raw/gadm"

    if ext == ".xlsx" and (
        ("major" in n or "medium" in n or "minor" in n)
        and any(y in n for y in ("2019", "2022", "2024"))
        and ("river" in n or "nwmp" in n or "cpcb" in n)
    ):
        return "data/raw/nwmp_excel"

    if ext == ".pdf" and (
        ("major" in n or "medium" in n or "minor" in n)
        and any(y in n for y in ("2019", "2022", "2024"))
        and ("river" in n or "nwmp" in n or "cpcb" in n)
    ):
        return "data/raw/nwmp_pdf"

    if ext in (".xls", ".xlsx", ".csv") and "pca" in n:
        return "data/raw/census"

    if ext in (".xls", ".xlsx", ".csv", ".pdf") and (
        "town" in n and "director" in n
    ):
        return "data/raw/census"

    if ext == ".pdf" and (
        "polluted river" in n or "polluted_river" in n
        or "pr_stretch" in n
    ):
        return "data/raw/phase3_risk"

    if ext == ".pdf" and "cepi" in n and (
        "2016" in n or "revised" in n
    ):
        return "data/raw/phase3_risk"

    if ext == ".pdf" and (
        "performance audit" in n or "audit report" in n
    ):
        return "data/raw/phase3_risk"

    if ext == ".pdf" and (
        "annual report" in n and ("2022" in n or "2023" in n)
    ):
        return "data/raw/phase3_risk"

    return None

found = {}

print("\nSearching for identifiable source files...")

for root in search_roots:
    for path in root.rglob("*"):
        if not path.is_file() or path.name.startswith("~$"):
            continue
        try:
            if BASE.resolve() in path.resolve().parents:
                continue
        except OSError:
            continue

        destination = classify(path.name)
        if destination:
            found.setdefault((destination, path.name.lower()), path)

copied = set()

for (destination, filename), source_file in found.items():
    target_dir = BASE / destination
    target = target_dir / source_file.name

    if target.exists():
        print("[EXISTS - PRESERVED]", target)
        continue

    try:
        shutil.copy2(source_file, target)
        copied.add((destination, filename))
        print("[COPIED]", source_file.name, "->", destination)
    except Exception as exc:
        print("[COPY ERROR]", source_file, exc)

# 6. Report dataset counts without inventing missing files
print("\n=== DATASET INVENTORY ===")

checks = {
    "NWMP Excel": ("data/raw/nwmp_excel", ".xlsx"),
    "NWMP PDFs": ("data/raw/nwmp_pdf", ".pdf"),
    "Census": ("data/raw/census", None),
    "GADM": ("data/raw/gadm", None),
    "Phase 3 Risk": ("data/raw/phase3_risk", None),
}

for label, (folder, suffix) in checks.items():
    directory = BASE / folder
    files = [
        p for p in directory.iterdir()
        if p.is_file() and not p.name.startswith("~$")
        and (suffix is None or p.suffix.lower() == suffix)
    ]
    print(f"{label}: {len(files)} file(s)")
    for f in files:
        print("   ", f.name)

# 7. GADM ZIP archive is preserved.
# Do not delete it or move it automatically.
print("\nGADM ZIP files are preserved; no source files were deleted.")

print("\n=== SETUP SCRIPT FINISHED ===")
print("Run the verification script separately after reviewing the inventory.")
