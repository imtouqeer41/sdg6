# India SDG 6.3.2 Surface Water Quality & Spatial Econometric Risk Analysis (2019–2024)

[![Python 3.14](https://img.shields.io/badge/Python-3.14-blue.svg)](https://www.python.org/)
[![Coverage](https://img.shields.io/badge/Census%202011%20Districts-640%20%2F%20640-brightgreen.svg)](#project-overview--sdg-632-spatial-econometric-scope)
[![NWMP Stations](https://img.shields.io/badge/Resolved%20NWMP%20Stations-1%2C556%20%2F%202%2C101-teal.svg)](#project-overview--sdg-632-spatial-econometric-scope)
[![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

## Project Overview & SDG 6.3.2 Spatial Econometric Scope

This repository implements an end-to-end, reproducible geospatial and spatial econometric pipeline evaluating **UN Sustainable Development Goal 6.3.2** (*proportion of bodies of water with good ambient water quality*) across India from **2019 to 2024**. The pipeline harmonizes Central Pollution Control Board (**CPCB**) National Water Quality Monitoring Programme (**NWMP**) station records with **Census of India 2011** Primary Census Abstract (**PCA**) demographics and **GADM 4.1** administrative boundaries.

- **Canonical Geographic Frame:** **640 / 640** Census-2011 districts (`0` NaN demographic values across all 640 districts).
- **Monitoring Network Coverage:** **1,556 / 2,101** resolved NWMP physical stations across **2019**, **2022**, and **2024**, with **1,402** active stations populated in 2024 (`1,468` primary station-year records) covering **368** monitored districts (`272` unmonitored).
- **Water Quality & Compliance:** Weighted Arithmetic Water Quality Index (**WQI**) and 4-parameter **CPCB Class B Outdoor Bathing** compliance (`DO >= 5.0 mg/L`, `BOD <= 3.0 mg/L`, `pH 6.5–8.5`, `Fecal Coliform <= 2,500 MPN/100mL`).

---

## Key Empirical Findings

### 1. National WQI Temporal Evolution (2019–2024)
- **Balanced Panel (`n = 299` districts observed in both 2019 & 2024):**
  - **2019 Mean WQI:** `76.19` (Median `70.10`)
  - **2024 Mean WQI:** `75.32` (Median `69.57`)
  - **Mean Change (`2024 - 2019`):** `-0.87`
  - **Paired *t*-test:** `t = -0.884`, `p = 0.3774` (no statistically significant national improvement)
  - **Wilcoxon Signed-Rank Test:** `W = 21,799.0`, `p = 0.6757`
- **Cross-Sectional Snapshots:**
  - **2019 (`n = 315` districts):** Mean WQI = `75.94` (SD `29.54`), `15.24%` Class B compliant (`48` districts).
  - **2022 (`n = 361` districts):** Mean WQI = `74.69` (SD `28.10`), `14.13%` Class B compliant (`51` districts).
  - **2024 (`n = 368` districts):** Mean WQI = `74.73` (SD `27.65`), `10.33%` Class B compliant (`38` districts).
- **4-Parameter Class B Bottlenecks (2024):** `272` unmonitored, `230` compliant (`MEETS_CLASS_B_BATHING`), and `138` non-compliant across BOD, Fecal Coliform, Low DO, and pH.

### 2. Spatial Autocorrelation, LISA Hotspots & Spatial Lag (SAR) Econometrics
- **Global Spatial Autocorrelation (Queen Contiguity, 2024 WQI):**
  - **Global Moran's *I*:** `0.4467` (`p = 0.001`, `n = 364` connected districts)
- **2024 LISA Cluster Breakdown (`640` Districts):**
  - **Low-Low (Clean Cluster):** `182`
  - **High-High (Pollution Hotspot):** `86`
  - **Low-High (Clean Pocket in Polluted Zone):** `49`
  - **High-Low (Localized Outlier):** `47`
  - **Island / No Neighbor:** `4`
  - **Unmonitored District in 2024:** `272`
- **Maximum-Likelihood Spatial Lag (SAR) Model (`n = 364` connected districts):**
  - **Primary Queen Contiguity (100m buffer):** `Rho = 0.4459`, total spillover multiplier = `1.8047` (Direct `1.0703`, Indirect `0.7344`, LR test = `72.731`, `p < 0.0001`).
  - **k-Nearest Neighbors (`k = 4`, `n = 364`):** `Rho = 0.5109`, total spillover multiplier = `2.0445` (Moran's `I = 0.4254`, `p = 0.001`).
  - **k-Nearest Neighbors (`k = 6`, `n = 364`):** `Rho = 0.5959`, total spillover multiplier = `2.4746` (Moran's `I = 0.3737`, `p = 0.001`).

---

## End-to-End 6-Phase Pipeline Architecture & Directory Structure

| Phase | Script(s) | Purpose |
| --- | --- | --- |
| **Phase 1** | `src/phase01/` (`clean_01_*` to `map_07_*`, `recover_05b_*`, `fix_07c_*`) | Clean Census 2011 PCA, GADM 4.1 boundaries, NWMP Excel/PDF tables; build crosswalk; resolve stations to canonical districts |
| **Phase 2** | `src/phase02/compute_08_wqi_and_compliance.py` | Compute station-level and district-level Weighted Arithmetic WQI and CPCB Class B bathing compliance |
| **Phase 3** | `src/phase03/spatial_09_join_morans_and_maps.py`, `enrich_10_socioeconomic_and_lisa_map.py` | Spatial polygon joins, centroids, Global Moran's *I*, LISA clustering, and socioeconomic correlations |
| **Phase 4** | `src/phase04/model_11_spatial_econometrics_and_risk.py` | OLS vs. Maximum-Likelihood SAR spatial lag modeling, trajectory classification, and population-weighted exposure |
| **Phase 5** | `src/phase05/build_13_interactive_map.py`, `patch_14_audit_fixes.py`, `sync_exposure_lisa_and_maps.py` | Build offline interactive HTML explorer, apply Phase 6 audit fixes (640 districts, 1,556 stations), sync exposure/LISA, and regenerate 300-DPI PNG maps |
| **Phase 6** | `src/phase06/generate_publication_tables_and_robustness.py` | Generate publication-ready CSV/Markdown tables, k-NN spatial robustness checks, and final SHA-256 verification audit |

### Repository Layout

```text
D:\6sdg6\
├── audits/                                  # Phase 1–6 JSON/CSV audit logs & SHA-256 checksums
├── audits_locked_backup/                    # Read-only locked audit snapshots
├── cleaned_datasets/                        # Read-only cleaned Census PCA, GADM, and crosswalk files
├── data/
│   ├── raw/                                 # Read-only raw CPCB NWMP PDFs/Excels, Census, GADM
│   ├── interim/                             # Intermediate cleaned NWMP station tables
│   ├── processed/                           # Final GeoPackage (.gpkg), panel CSVs, and station masters
│   └── processed_locked_backup/             # Read-only locked processed snapshots
├── outputs/
│   ├── maps/                                # 4 static 300-DPI PNG maps + offline interactive HTML explorer
│   └── tables/                              # 4 publication-ready summary tables (.csv and .md)
├── src/
│   ├── phase01/ ... src/phase06/            # Modular 6-phase pipeline scripts
│   └── config.py
├── PIPELINE_RULES.md                        # Interpreter lock, read-only data & metric lock guardrails
├── requirements.txt                         # Python package dependencies
├── verify_all_deliverables.py               # Master end-to-end deliverable & metric verification script
└── README.md
```

---

## Key Deliverables

- **Spatial & Panel Datasets (`data/processed/`):**
  - `india_districts_sdg6_spatial.gpkg` (640 Census-2011 district polygons + all WQI, LISA, demographic, and exposure attributes)
  - `district_sdg6_panel_2019_2024.csv` & `district_sdg6_risk_and_trajectories.csv`
  - `nwmp_physical_stations.csv` & `nwmp_station_year_master.csv`
- **Maps (`outputs/maps/`):**
  - `india_sdg6_interactive_explorer.html` (100% offline self-contained interactive GIS explorer)
  - `map01_india_district_wqi_2024.png` (300 DPI)
  - `map02_india_wqi_comparison_2019_vs_2024.png` (300 DPI)
  - `map03_india_bathing_compliance_2024.png` (300 DPI)
  - `map04_india_lisa_hotspots_2024.png` (300 DPI)
- **Publication Tables (`outputs/tables/`):**
  - `table01_national_wqi_temporal_summary.{csv,md}`
  - `table02_spatial_econometrics_and_robustness.{csv,md}`
  - `table03_state_compliance_and_exposure_2024.{csv,md}`
  - `table04_top25_priority_districts_2024.{csv,md}`

---

## Reproducibility & Environment Setup

Per [PIPELINE_RULES.md](PIPELINE_RULES.md), execute all scripts exclusively using the project virtual environment interpreter (`D:\6sdg6\venv\Scripts\python.exe`) and treat `data/raw/`, `cleaned_datasets/`, `data/processed_locked_backup/`, and `audits_locked_backup/` as strictly read-only.

```cmd
:: 1. Create and activate virtual environment (if setting up fresh)
python -m venv D:\6sdg6\venv
D:\6sdg6\venv\Scripts\activate.bat

:: 2. Install dependencies
D:\6sdg6\venv\Scripts\python.exe -m pip install -r requirements.txt

:: 3. Verify all deliverables, locked metrics, and zero-NaN invariants
D:\6sdg6\venv\Scripts\python.exe verify_all_deliverables.py
```
