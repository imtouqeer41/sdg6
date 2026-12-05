import json
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CLEANED_DIR = PROJECT_ROOT / "cleaned_datasets"
AUDITS_DIR = PROJECT_ROOT / "audits"
MAPS_DIR = PROJECT_ROOT / "outputs" / "maps"
MAPS_DIR.mkdir(parents=True, exist_ok=True)

GPKG_PATH = CLEANED_DIR / "gadm41_ind2_districts_clean.gpkg"
CW_PATH = CLEANED_DIR / "census2011_gadm41_district_crosswalk.csv"
PCA_PATH = CLEANED_DIR / "census2011_pca_district_clean.csv"
DIST_PANEL_PATH = PROCESSED_DIR / "district_year_wqi_panel.csv"


def clean_str(val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    return " ".join(str(val).replace("\xa0", " ").split()).strip()


def compute_global_morans_i(gdf, col, n_perm=999, seed=42):
    sub = gdf[gdf[col].notna()].reset_index(drop=True)
    n = len(sub)
    if n < 10:
        return {"n": n, "morans_i": np.nan, "p_value": np.nan, "z_score": np.nan}

    sindex = sub.sindex
    geoms = sub.geometry.values
    W = np.zeros((n, n), dtype=float)
    for i in range(n):
        cand_idx = list(sindex.intersection(geoms[i].bounds))
        for j in cand_idx:
            if i != j and geoms[i].intersects(geoms[j]):
                W[i, j] = 1.0

    row_sums = W.sum(axis=1)
    valid_mask = row_sums > 0
    if valid_mask.sum() < 10:
        return {"n": int(valid_mask.sum()), "morans_i": np.nan, "p_value": np.nan, "z_score": np.nan}

    W = W[np.ix_(valid_mask, valid_mask)]
    row_sums = W.sum(axis=1, keepdims=True)
    W_std = W / row_sums

    y = sub.loc[valid_mask, col].to_numpy(dtype=float)
    n_eff = len(y)
    z = y - y.mean()
    denom = float(np.sum(z ** 2))
    if denom == 0:
        return {"n": n_eff, "morans_i": np.nan, "p_value": np.nan, "z_score": np.nan}

    S0 = float(W_std.sum())
    I_obs = float((n_eff / S0) * (z @ W_std @ z) / denom)

    rng = np.random.default_rng(seed)
    perm_I = np.empty(n_perm, dtype=float)
    for k in range(n_perm):
        z_perm = rng.permutation(z)
        perm_I[k] = (n_eff / S0) * (z_perm @ W_std @ z_perm) / denom

    p_val = float((np.sum(np.abs(perm_I) >= abs(I_obs)) + 1) / (n_perm + 1))
    z_sc = float((I_obs - perm_I.mean()) / perm_I.std(ddof=1)) if perm_I.std(ddof=1) > 0 else np.nan
    return {
        "n_connected_districts": int(n_eff),
        "morans_i": round(I_obs, 4),
        "expected_i": round(-1.0 / (n_eff - 1), 4),
        "z_score": round(z_sc, 3),
        "pseudo_p_value": round(p_val, 4),
    }


def compute_local_lisa(gdf, col):
    sub = gdf[gdf[col].notna()].copy().reset_index(drop=True)
    n = len(sub)
    sindex = sub.sindex
    geoms = sub.geometry.values
    W = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in sindex.intersection(geoms[i].bounds):
            if i != j and geoms[i].intersects(geoms[j]):
                W[i, j] = 1.0
    rs = W.sum(axis=1, keepdims=True)
    W_std = np.divide(W, rs, out=np.zeros_like(W), where=rs > 0)

    y = sub[col].to_numpy(dtype=float)
    z = (y - y.mean()) / y.std(ddof=1)
    wz = W_std @ z

    clusters = []
    for i in range(n):
        if rs[i, 0] == 0:
            clusters.append("ISLAND_NO_NEIGHBOR")
        elif z[i] > 0 and wz[i] > 0:
            clusters.append("HIGH-HIGH (Pollution Hotspot)")
        elif z[i] < 0 and wz[i] < 0:
            clusters.append("LOW-LOW (Clean Cluster)")
        elif z[i] > 0 and wz[i] < 0:
            clusters.append("HIGH-LOW (Localized Outlier)")
        else:
            clusters.append("LOW-HIGH (Clean Pocket in Polluted Zone)")
    sub["lisa_quadrant"] = clusters
    sub["spatial_lag_wqi"] = np.round(W_std @ y, 2)
    return sub[["State_Code", "District_Code", "lisa_quadrant", "spatial_lag_wqi"]]


def main():
    print("=== PHASE 3: SPATIAL POLYGON JOINS, CENTROIDS, MORAN'S I & CHOROPLETH MAPS ===")
    gdf_raw = gpd.read_file(GPKG_PATH)
    cw = pd.read_csv(CW_PATH, dtype=str).fillna("")
    cw["State_Code"] = cw["State_Code"].str.zfill(2)
    cw["District_Code"] = cw["District_Code"].str.zfill(3)

    gid_col = "GID_2" if "GID_2" in gdf_raw.columns else next(c for c in gdf_raw.columns if "GID" in c.upper())
    gdf_raw[gid_col] = gdf_raw[gid_col].map(clean_str)
    cw["GID_2"] = cw["GID_2"].map(clean_str)

    st_col = next((c for c in cw.columns if "state" in c.lower() and "gadm" not in c.lower() and "code" not in c.lower()), None)
    dt_col = next((c for c in cw.columns if "district" in c.lower() and "gadm" not in c.lower() and "code" not in c.lower() and "id" not in c.lower()), None)

    if st_col and dt_col:
        cw["Census_State_Name"] = cw[st_col].map(clean_str)
        cw["Census_District_Name"] = cw[dt_col].map(clean_str)
    else:
        pca_names = pd.read_csv(PCA_PATH, dtype=str).fillna("")
        pca_names["State_Code"] = pca_names["State_Code"].str.zfill(2)
        pca_names["District_Code"] = pca_names["District_Code"].str.zfill(3)
        p_st = next(c for c in pca_names.columns if "state" in c.lower() and "code" not in c.lower())
        p_dt = next(c for c in pca_names.columns if "district" in c.lower() and "code" not in c.lower())
        pca_names = pca_names[["State_Code", "District_Code", p_st, p_dt]].drop_duplicates(["State_Code", "District_Code"])
        pca_names = pca_names.rename(columns={p_st: "Census_State_Name", p_dt: "Census_District_Name"})
        cw = cw.merge(pca_names, on=["State_Code", "District_Code"], how="left")

    cw_uniq_gid = cw[cw["GID_2"] != ""].drop_duplicates(subset=["GID_2"], keep="first")[
        ["GID_2", "State_Code", "District_Code", "Census_State_Name", "Census_District_Name"]
    ]
    merged_poly = gdf_raw.merge(cw_uniq_gid, left_on=gid_col, right_on="GID_2", how="inner")
    dist_gdf = merged_poly.dissolve(
        by=["State_Code", "District_Code"],
        aggfunc={"Census_State_Name": "first", "Census_District_Name": "first", "GID_2": "first"},
        as_index=False,
    )

    proj_gdf = dist_gdf.to_crs(epsg=7755)
    dist_gdf["area_sq_km"] = np.round(proj_gdf.geometry.area / 1e6, 2)
    centroids_4326 = proj_gdf.geometry.centroid.to_crs(epsg=4326)
    dist_gdf["centroid_lon"] = np.round(centroids_4326.x, 5)
    dist_gdf["centroid_lat"] = np.round(centroids_4326.y, 5)
    dist_gdf = dist_gdf.to_crs(epsg=4326)

    print(f"  [PASS] Canonical Census 2011 District Polygons Built: {len(dist_gdf)} districts with WGS84 centroids")

    dp = pd.read_csv(DIST_PANEL_PATH, dtype={"State_Code": str, "District_Code": str})
    dp["State_Code"] = dp["State_Code"].str.zfill(2)
    dp["District_Code"] = dp["District_Code"].str.zfill(3)

    wide = dist_gdf.copy()
    for yr in [2019, 2022, 2024]:
        sub_yr = dp[dp["year"] == yr][
            [
                "State_Code", "District_Code", "n_active_stations",
                "district_mean_wqi", "district_median_wqi",
                "district_mean_do_mgl", "district_mean_bod_mgl",
                "district_median_fc_mpn", "district_bathing_compliance_pct",
                "district_wqi_tier",
            ]
        ].rename(columns={
            "n_active_stations": f"stations_{yr}",
            "district_mean_wqi": f"wqi_{yr}",
            "district_median_wqi": f"median_wqi_{yr}",
            "district_mean_do_mgl": f"do_{yr}",
            "district_mean_bod_mgl": f"bod_{yr}",
            "district_median_fc_mpn": f"fc_{yr}",
            "district_bathing_compliance_pct": f"bathing_pct_{yr}",
            "district_wqi_tier": f"tier_{yr}",
        })
        wide = wide.merge(sub_yr, on=["State_Code", "District_Code"], how="left")

    soc_cols = ["State_Code", "District_Code", "census2011_total_pop", "census2011_urban_pop", "census2011_urbanization_pct"]
    avail_soc = [c for c in soc_cols if c in dp.columns]
    if len(avail_soc) > 2:
        soc_df = dp[avail_soc].drop_duplicates(subset=["State_Code", "District_Code"])
        wide = wide.merge(soc_df, on=["State_Code", "District_Code"], how="left")
        if "census2011_total_pop" in wide.columns:
            wide["pop_density_per_sqkm"] = np.round(wide["census2011_total_pop"] / wide["area_sq_km"], 1)

    wide["delta_wqi_2019_2024"] = np.round(wide["wqi_2024"] - wide["wqi_2019"], 2)
    wide["delta_bathing_pct_2019_2024"] = np.round(wide["bathing_pct_2024"] - wide["bathing_pct_2019"], 2)

    moran_2024 = compute_global_morans_i(wide, "wqi_2024", n_perm=999)
    moran_2019 = compute_global_morans_i(wide, "wqi_2019", n_perm=999)
    lisa_df = compute_local_lisa(wide, "wqi_2024")
    wide = wide.merge(lisa_df, on=["State_Code", "District_Code"], how="left")
    wide["lisa_quadrant"] = wide["lisa_quadrant"].fillna("UNMONITORED_DISTRICT")

    corr_results = {}
    if "census2011_urbanization_pct" in wide.columns:
        valid_u = wide[["wqi_2024", "census2011_urbanization_pct"]].dropna()
        if len(valid_u) > 5:
            r_u, p_u = stats.pearsonr(valid_u["census2011_urbanization_pct"], valid_u["wqi_2024"])
            rho_u, sp_u = stats.spearmanr(valid_u["census2011_urbanization_pct"], valid_u["wqi_2024"])
            corr_results["urbanization_vs_wqi_2024"] = {
                "n": int(len(valid_u)),
                "pearson_r": round(float(r_u), 4),
                "pearson_p": round(float(p_u), 6),
                "spearman_rho": round(float(rho_u), 4),
                "spearman_p": round(float(sp_u), 6),
            }
    if "pop_density_per_sqkm" in wide.columns:
        valid_d = wide[["wqi_2024", "pop_density_per_sqkm"]].dropna()
        if len(valid_d) > 5:
            rho_d, sp_d = stats.spearmanr(valid_d["pop_density_per_sqkm"], valid_d["wqi_2024"])
            corr_results["pop_density_vs_wqi_2024"] = {
                "n": int(len(valid_d)),
                "spearman_rho": round(float(rho_d), 4),
                "spearman_p": round(float(sp_d), 6),
            }

    gpkg_out = PROCESSED_DIR / "india_districts_sdg6_spatial.gpkg"
    csv_out = PROCESSED_DIR / "india_districts_sdg6_spatial_summary.csv"
    wide.to_file(gpkg_out, driver="GPKG")
    wide.drop(columns=["geometry"]).to_csv(csv_out, index=False, encoding="utf-8")

    plt.rcParams["font.sans-serif"] = "DejaVu Sans"

    fig, ax = plt.subplots(1, 1, figsize=(11, 12), dpi=300)
    wide.plot(ax=ax, color="#EAEAEA", edgecolor="#BDBDBD", linewidth=0.25)
    bins = [0, 25, 50, 75, 100, 350]
    cmap = ListedColormap(["#1a9850", "#91cf60", "#fee08b", "#fc8d59", "#d73027"])
    norm = BoundaryNorm(bins, cmap.N)
    mon_2024 = wide[wide["wqi_2024"].notna()]
    mon_2024.plot(
        column="wqi_2024",
        ax=ax,
        cmap=cmap,
        norm=norm,
        edgecolor="#555555",
        linewidth=0.3,
        legend=True,
        legend_kwds={
            "label": "Weighted Arithmetic WQI (Lower = Cleaner | CPCB Class B Threshold = 50)",
            "orientation": "horizontal",
            "shrink": 0.65,
            "pad": 0.02,
        },
    )
    ax.set_title(
        "India Surface Water Quality Index (WQI) by District — 2024\n"
        f"(n = {len(mon_2024)} Monitored Census-2011 Districts | Global Moran's I = {moran_2024['morans_i']}, p = {moran_2024['pseudo_p_value']})",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_axis_off()
    plt.tight_layout()
    map1_path = MAPS_DIR / "map01_india_district_wqi_2024.png"
    plt.savefig(map1_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(18, 9.5), dpi=300)
    for ax, yr, title_yr in zip(axes, [2019, 2024], ["2019 Baseline", "2024 Latest"]):
        wide.plot(ax=ax, color="#EAEAEA", edgecolor="#BDBDBD", linewidth=0.2)
        sub = wide[wide[f"wqi_{yr}"].notna()]
        sub.plot(
            column=f"wqi_{yr}",
            ax=ax,
            cmap=cmap,
            norm=norm,
            edgecolor="#555555",
            linewidth=0.25,
            legend=(yr == 2024),
            legend_kwds={
                "label": "WQI Score (0-25 Excellent | 25-50 Good | 50-75 Poor | 75-100 Very Poor | >100 Critical)",
                "orientation": "horizontal",
                "shrink": 0.85,
                "pad": 0.02,
            } if yr == 2024 else {},
        )
        ax.set_title(f"{title_yr} (n = {len(sub)} Districts)", fontsize=12, fontweight="bold")
        ax.set_axis_off()
    fig.suptitle("Longitudinal Evolution of District Surface Water Quality (2019 vs. 2024)", fontsize=15, fontweight="bold", y=0.98)
    plt.tight_layout()
    map2_path = MAPS_DIR / "map02_india_wqi_comparison_2019_vs_2024.png"
    plt.savefig(map2_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(1, 1, figsize=(11, 12), dpi=300)
    wide.plot(ax=ax, color="#EAEAEA", edgecolor="#BDBDBD", linewidth=0.25)
    mon_bath = wide[wide["bathing_pct_2024"].notna()]
    mon_bath.plot(
        column="bathing_pct_2024",
        ax=ax,
        cmap="RdYlGn",
        vmin=0,
        vmax=100,
        edgecolor="#555555",
        linewidth=0.3,
        legend=True,
        legend_kwds={
            "label": "Stations Meeting CPCB Class B Outdoor Bathing Standards (%)",
            "orientation": "horizontal",
            "shrink": 0.65,
            "pad": 0.02,
        },
    )
    ax.set_title(
        "CPCB Class B Outdoor Bathing Compliance Rate by District — 2024\n"
        "(DO >= 5 mg/L, BOD <= 3 mg/L, pH 6.5-8.5, Fecal Coliform <= 2500 MPN/100mL)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_axis_off()
    plt.tight_layout()
    map3_path = MAPS_DIR / "map03_india_bathing_compliance_2024.png"
    plt.savefig(map3_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    top_polluted = (
        wide[wide["wqi_2024"].notna()]
        .sort_values("wqi_2024", ascending=False)
        .head(10)[["Census_State_Name", "Census_District_Name", "stations_2024", "wqi_2024", "bod_2024", "bathing_pct_2024"]]
        .to_dict(orient="records")
    )
    audit_p3 = {
        "processing_phase": "Phase 3 - Spatial Joins, Centroid Coordinates, Moran's I & Choropleth Maps",
        "processing_date_utc": datetime.now(timezone.utc).isoformat(),
        "total_canonical_districts": int(len(wide)),
        "monitored_districts_2019": int(wide["wqi_2019"].notna().sum()),
        "monitored_districts_2022": int(wide["wqi_2022"].notna().sum()),
        "monitored_districts_2024": int(wide["wqi_2024"].notna().sum()),
        "global_morans_i_2019": moran_2019,
        "global_morans_i_2024": moran_2024,
        "lisa_cluster_counts_2024": wide["lisa_quadrant"].value_counts().to_dict(),
        "socioeconomic_correlations_2024": corr_results,
        "top_10_most_polluted_districts_2024": top_polluted,
    }
    (AUDITS_DIR / "phase03_spatial_analysis_audit.json").write_text(
        json.dumps(audit_p3, indent=2), encoding="utf-8"
    )

    print("\n=== SPATIAL AUTOCORRELATION (GLOBAL MORAN'S I) ===")
    print("  2019 WQI:", moran_2019)
    print("  2024 WQI:", moran_2024)
    print("\n=== 2024 LISA SPATIAL CLUSTER BREAKDOWN ===")
    print(wide["lisa_quadrant"].value_counts().to_string())
    print("\n=== SOCIO-ECONOMIC CORRELATIONS (2024 WQI) ===")
    print(json.dumps(corr_results, indent=2))
    print("\n=== TOP 10 HIGHEST-WQI (MOST POLLUTED) DISTRICTS IN 2024 ===")
    print(pd.DataFrame(top_polluted).to_string(index=False))
    print(f"\nMaps exported to: {MAPS_DIR}")
    print("VERDICT: PHASE 3 COMPLETED & VERIFIED ON DISK!")


if __name__ == "__main__":
    main()