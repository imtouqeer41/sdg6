import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MAPS_DIR = PROJECT_ROOT / "outputs" / "maps"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
AUDITS_DIR = PROJECT_ROOT / "audits"


def assert_file_exists_nonempty(path: Path) -> None:
    assert path.exists(), f"Missing deliverable: {path}"
    assert path.is_file(), f"Not a file: {path}"
    size = path.stat().st_size
    assert size > 0, f"Empty deliverable (0 bytes): {path}"


def main() -> None:
    print("=== MASTER DELIVERABLE & LOCKED METRIC VERIFICATION ===")

    # 1. Verify existence & non-zero size of all deliverables
    processed_files = [
        PROCESSED_DIR / "india_districts_sdg6_spatial.gpkg",
        PROCESSED_DIR / "district_sdg6_panel_2019_2024.csv",
        PROCESSED_DIR / "district_sdg6_risk_and_trajectories.csv",
        PROCESSED_DIR / "india_districts_sdg6_spatial_summary.csv",
        PROCESSED_DIR / "nwmp_physical_stations.csv",
        PROCESSED_DIR / "nwmp_station_year_master.csv",
        PROCESSED_DIR / "district_year_wqi_panel.csv",
        PROCESSED_DIR / "state_year_wqi_panel.csv",
        PROCESSED_DIR / "nwmp_primary_station_year_wqi.csv",
        PROCESSED_DIR / "nwmp_station_aliases.csv",
    ]
    map_files = [
        MAPS_DIR / "map01_india_district_wqi_2024.png",
        MAPS_DIR / "map02_india_wqi_comparison_2019_vs_2024.png",
        MAPS_DIR / "map03_india_bathing_compliance_2024.png",
        MAPS_DIR / "map04_india_lisa_hotspots_2024.png",
        MAPS_DIR / "india_sdg6_interactive_explorer.html",
    ]
    table_files = [
        TABLES_DIR / "table01_national_wqi_temporal_summary.csv",
        TABLES_DIR / "table01_national_wqi_temporal_summary.md",
        TABLES_DIR / "table02_spatial_econometrics_and_robustness.csv",
        TABLES_DIR / "table02_spatial_econometrics_and_robustness.md",
        TABLES_DIR / "table03_state_compliance_and_exposure_2024.csv",
        TABLES_DIR / "table03_state_compliance_and_exposure_2024.md",
        TABLES_DIR / "table04_top25_priority_districts_2024.csv",
        TABLES_DIR / "table04_top25_priority_districts_2024.md",
    ]
    audit_files = [
        AUDITS_DIR / "phase02_wqi_compliance_audit.json",
        AUDITS_DIR / "phase03_spatial_analysis_audit.json",
        AUDITS_DIR / "phase03b_socioeconomic_lisa_audit.json",
        AUDITS_DIR / "phase04_spatial_econometrics_and_risk.json",
        AUDITS_DIR / "phase05_interactive_explorer_audit.json",
        AUDITS_DIR / "phase06_unified_audit_fixes.json",
        AUDITS_DIR / "phase06_publication_tables_audit.json",
    ]
    doc_files = [PROJECT_ROOT / "README.md"]

    all_deliverables = processed_files + map_files + table_files + audit_files + doc_files
    for p in all_deliverables:
        assert_file_exists_nonempty(p)
    print(f"  [PASS] Verified {len(all_deliverables)} deliverable files exist and are non-empty.")

    # 2. Verify GeoPackage & panel/risk CSVs (640 districts, 0 NaN demographics/exposure/LISA)
    gdf = gpd.read_file(PROCESSED_DIR / "india_districts_sdg6_spatial.gpkg")
    panel_df = pd.read_csv(PROCESSED_DIR / "district_sdg6_panel_2019_2024.csv")
    risk_df = pd.read_csv(PROCESSED_DIR / "district_sdg6_risk_and_trajectories.csv")

    assert len(gdf) == 640, f"Expected 640 districts in GPKG, got {len(gdf)}"
    assert len(panel_df) == 640, f"Expected 640 rows in panel CSV, got {len(panel_df)}"
    assert len(risk_df) == 640, f"Expected 640 rows in risk CSV, got {len(risk_df)}"

    demo_cols = [
        "census2011_total_pop",
        "census2011_urban_pop",
        "census2011_urbanization_pct",
        "census2011_effective_literacy_pct",
        "pop_density_per_sqkm",
    ]
    for col in demo_cols + ["pop_weighted_exposure_2024", "lisa_quadrant"]:
        assert gdf[col].isna().sum() == 0, f"NaN found in GPKG column {col}"
        assert panel_df[col].isna().sum() == 0, f"NaN found in panel CSV column {col}"
        assert risk_df[col].isna().sum() == 0, f"NaN found in risk CSV column {col}"

    mon24 = gdf[gdf["wqi_2024"].notna()]
    assert len(mon24) == 368, f"Expected 368 monitored 2024 districts, got {len(mon24)}"
    assert mon24["pop_weighted_exposure_2024"].isna().sum() == 0
    assert mon24["lisa_quadrant"].isna().sum() == 0
    print("  [PASS] 640 districts and 0 NaN in demographics, pop_weighted_exposure_2024, and lisa_quadrant.")

    # 3. Verify 1,556 resolved stations
    phys = pd.read_csv(PROCESSED_DIR / "nwmp_physical_stations.csv", dtype=str).fillna("")
    total_resolved = int((phys["mapping_status"] == "RESOLVED").sum())
    assert total_resolved == 1556, f"Expected 1556 resolved stations, got {total_resolved}"
    print(f"  [PASS] Resolved NWMP stations: {total_resolved} / {len(phys)}.")

    # 4. Verify Balanced Panel (n=299)
    bal = gdf[gdf["wqi_2019"].notna() & gdf["wqi_2024"].notna()].copy()
    t_stat, p_val_t = stats.ttest_rel(bal["wqi_2024"], bal["wqi_2019"])
    _, p_val_w = stats.wilcoxon(bal["wqi_2024"], bal["wqi_2019"])
    assert len(bal) == 299, f"Expected 299 balanced panel districts, got {len(bal)}"
    assert round(float(bal["wqi_2019"].mean()), 2) == 76.19
    assert round(float(bal["wqi_2024"].mean()), 2) == 75.32
    assert round(float(t_stat), 3) == -0.884
    assert round(float(p_val_t), 4) == 0.3774
    assert round(float(p_val_w), 4) == 0.6757
    print("  [PASS] Balanced panel metrics verified (n=299, 76.19 -> 75.32, t=-0.884, p=0.3774, Wilcoxon p=0.6757).")

    # 5. Verify 0 NaN across all 4 publication CSV tables & locked SAR/Moran metrics
    for csv_path in [p for p in table_files if p.suffix == ".csv"]:
        df_t = pd.read_csv(csv_path)
        assert df_t.isna().sum().sum() == 0, f"NaN values in {csv_path}"

    t2 = pd.read_csv(TABLES_DIR / "table02_spatial_econometrics_and_robustness.csv")
    queen_row = t2[t2["specification"].str.startswith("Primary: Queen Contiguity")].iloc[0]
    assert int(queen_row["n_districts"]) == 364
    assert round(float(queen_row["rho"]), 4) == 0.4459
    assert round(float(queen_row["total_spillover_multiplier"]), 4) == 1.8047
    assert round(float(queen_row["morans_i"]), 4) == 0.4467
    assert round(float(queen_row["morans_p_value"]), 4) == 0.001

    audit_p6 = json.loads((AUDITS_DIR / "phase06_unified_audit_fixes.json").read_text(encoding="utf-8"))
    audit_pub = json.loads((AUDITS_DIR / "phase06_publication_tables_audit.json").read_text(encoding="utf-8"))
    assert audit_p6["total_canonical_census_districts"] == 640
    assert audit_p6["total_stations_resolved"] == 1556
    assert audit_p6["updated_sar_rho"] == 0.4459
    assert audit_pub["locked_baseline_assertions"]["queen_sar_n"] == 364
    assert audit_pub["locked_baseline_assertions"]["queen_sar_rho"] == 0.4459
    assert audit_pub["locked_baseline_assertions"]["queen_morans_i_2024"] == 0.4467
    print("  [PASS] All 4 publication tables (0 NaNs) and audit JSONs match locked SAR/Moran's I metrics.")
    print("VERDICT: ALL DELIVERABLES & LOCKED METRICS VERIFIED!")


if __name__ == "__main__":
    main()
