"""Central configuration for the India-Wide Water Quality Monitoring Equity Gap Analyzer."""

from pathlib import Path

# Project Root
BASE_DIR = Path(r"D:\6sdg6")

# Raw Data Directories (STRICTLY READ-ONLY — NEVER WRITE CLEANED FILES HERE)
RAW_DIR = BASE_DIR / "data" / "raw"
RAW_NWMP_EXCEL_DIR = RAW_DIR / "nwmp_excel"
RAW_NWMP_PDF_DIR = RAW_DIR / "nwmp_pdf"
RAW_CENSUS_DIR = RAW_DIR / "census"
RAW_GADM_DIR = RAW_DIR / "gadm"
RAW_PHASE3_DIR = RAW_DIR / "phase3_risk"

# Working & Output Directories
INTERIM_DIR = BASE_DIR / "data" / "interim"
CROSSWALKS_DIR = BASE_DIR / "data" / "crosswalks"
PROCESSED_PHASE01_DIR = BASE_DIR / "data" / "processed" / "phase01"
AUDITS_DIR = BASE_DIR / "audits"

# Backup / Inspection Copy Directory
CLEANED_BACKUP_DIR = BASE_DIR / "cleaned_datasets"

# Canonical Raw Input File Paths (Phase 1)
CENSUS_PCA_RAW = RAW_CENSUS_DIR / "census2011_pca_district.xlsx"
CENSUS_TOWN_DIR_RAW = RAW_CENSUS_DIR / "2011-IndiaStateDistSbDistTwn-0000.xlsx"
GADM_L2_RAW = RAW_GADM_DIR / "gadm41_IND_2.json"
GADM_L3_RAW = RAW_GADM_DIR / "gadm41_IND_3.json"

NWMP_WORKBOOKS = {
    ("major", 2019): RAW_NWMP_EXCEL_DIR / "nwmp_major_2019.xlsx",
    ("major", 2022): RAW_NWMP_EXCEL_DIR / "nwmp_major_2022.xlsx",
    ("major", 2024): RAW_NWMP_EXCEL_DIR / "nwmp_major_2024.xlsx",
    ("medium_minor", 2019): RAW_NWMP_EXCEL_DIR / "nwmp_medium_2019.xlsx",
    ("medium_minor", 2022): RAW_NWMP_EXCEL_DIR / "nwmp_medium_2022.xlsx",
    ("medium_minor", 2024): RAW_NWMP_EXCEL_DIR / "nwmp_medium_2024.xlsx",
}

# Spatial & Reproducibility Constants
PROJECTED_CRS = "EPSG:7755"  # WGS 84 / India NSF LCC (metres)
GEOGRAPHIC_CRS = "EPSG:4326"
RANDOM_SEED = 42

# Ensure writable output directories exist (never modifies raw/)
for _d in [
    INTERIM_DIR,
    CROSSWALKS_DIR,
    PROCESSED_PHASE01_DIR,
    AUDITS_DIR,
    CLEANED_BACKUP_DIR,
]:
    _d.mkdir(parents=True, exist_ok=True)