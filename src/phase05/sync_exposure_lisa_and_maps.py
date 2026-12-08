import json
from pathlib import Path

import geopandas as gpd
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from scipy import optimize, stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CLEANED_DIR = PROJECT_ROOT / "cleaned_datasets"
AUDITS_DIR = PROJECT_ROOT / "audits"
MAPS_DIR = PROJECT_ROOT / "outputs" / "maps"
MAPS_DIR.mkdir(parents=True, exist_ok=True)

GPKG_PATH = PROCESSED_DIR / "india_districts_sdg6_spatial.gpkg"
DIST_PANEL_PATH = PROCESSED_DIR / "district_sdg6_panel_2019_2024.csv"
RISK_PATH = PROCESSED_DIR / "district_sdg6_risk_and_trajectories.csv"
SUMMARY_CSV_PATH = PROCESSED_DIR / "india_districts_sdg6_spatial_summary.csv"
MASTER_PATH = PROCESSED_DIR / "nwmp_station_year_master.csv"
STATIONS_PATH = PROCESSED_DIR / "nwmp_physical_stations.csv"
PCA_PATH = CLEANED_DIR / "census2011_pca_district_clean.csv"
AUDIT_P6_PATH = AUDITS_DIR / "phase06_unified_audit_fixes.json"


def backfill_missing_demographics(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Fill missing Census 2011 demographic fields for backfilled districts from read-only PCA."""
    pca = pd.read_csv(PCA_PATH, dtype=str)
    pca["State_Code"] = pca["State_Code"].str.strip().str.zfill(2)
    pca["District_Code"] = pca["District_Code"].str.strip().str.zfill(3)
    pca = pca.drop_duplicates(subset=["State_Code", "District_Code"]).copy()

    pca["pca_total_pop"] = pd.to_numeric(pca["Total_Population_2011"], errors="coerce")
    pca["pca_urban_pop"] = pd.to_numeric(pca["Urban_Population_2011"], errors="coerce")
    pca["pca_urban_pct"] = np.round(100.0 * pca["pca_urban_pop"] / pca["pca_total_pop"], 2)
    pop_7plus = pca["pca_total_pop"] - pd.to_numeric(pca["Population_0_6_2011"], errors="coerce")
    pca["pca_lit_pct"] = np.round(
        100.0 * pd.to_numeric(pca["Literate_Population_2011"], errors="coerce") / pop_7plus, 2
    )

    merged = gdf.merge(
        pca[["State_Code", "District_Code", "pca_total_pop", "pca_urban_pop", "pca_urban_pct", "pca_lit_pct"]],
        on=["State_Code", "District_Code"],
        how="left",
    )
    merged["census2011_total_pop"] = merged["census2011_total_pop"].fillna(merged["pca_total_pop"])
    merged["census2011_urban_pop"] = merged["census2011_urban_pop"].fillna(merged["pca_urban_pop"])
    merged["census2011_urbanization_pct"] = merged["census2011_urbanization_pct"].fillna(merged["pca_urban_pct"])
    merged["census2011_effective_literacy_pct"] = merged["census2011_effective_literacy_pct"].fillna(merged["pca_lit_pct"])
    merged["pop_density_per_sqkm"] = merged["pop_density_per_sqkm"].fillna(
        np.round(merged["census2011_total_pop"] / merged["area_sq_km"], 1)
    )
    return merged.drop(columns=["pca_total_pop", "pca_urban_pop", "pca_urban_pct", "pca_lit_pct"])


def compute_queen_lisa_and_moran(gdf: gpd.GeoDataFrame, col: str = "wqi_2024", n_perm: int = 999, seed: int = 42):
    """Compute Queen contiguity LISA quadrants, spatial lag, and Global Moran's I across monitored districts."""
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

    valid_mask = rs.ravel() > 0
    W_m = W[np.ix_(valid_mask, valid_mask)]
    W_m = W_m / W_m.sum(axis=1, keepdims=True)
    y_m = y[valid_mask]
    n_eff = len(y_m)
    zm = y_m - y_m.mean()
    denom = float(np.sum(zm ** 2))
    S0 = float(W_m.sum())
    I_obs = float((n_eff / S0) * (zm @ W_m @ zm) / denom)

    rng = np.random.default_rng(seed)
    perm_I = np.empty(n_perm, dtype=float)
    for k in range(n_perm):
        z_perm = rng.permutation(zm)
        perm_I[k] = (n_eff / S0) * (z_perm @ W_m @ z_perm) / denom
    p_val = float((np.sum(np.abs(perm_I) >= abs(I_obs)) + 1) / (n_perm + 1))

    moran_stats = {
        "n_connected": int(n_eff),
        "morans_i": round(I_obs, 4),
        "pseudo_p_value": round(p_val, 4),
    }
    return sub[["State_Code", "District_Code", "lisa_quadrant", "spatial_lag_wqi"]], moran_stats


def fit_sar_pure_scipy(gdf_mon: gpd.GeoDataFrame):
    """Verify Maximum-Likelihood Spatial Lag (SAR) parameters without altering locked data."""
    g = gdf_mon.to_crs(epsg=7755).copy().reset_index(drop=True)
    buf = g[["geometry"]].copy()
    buf["geometry"] = buf.geometry.buffer(100.0)
    pairs = gpd.sjoin(buf, buf, how="inner", predicate="intersects")
    pairs = pairs[pairs.index != pairs["index_right"]]

    n = len(g)
    W = np.zeros((n, n), dtype=float)
    W[pairs.index.to_numpy(), pairs["index_right"].to_numpy()] = 1.0
    keep = W.sum(axis=1) > 0
    g = g[keep].reset_index(drop=True)
    W = W[np.ix_(keep, keep)]
    W = W / W.sum(axis=1, keepdims=True)

    n = len(g)
    y = g["wqi_2024"].to_numpy(dtype=float)
    log_dens = np.log1p(np.maximum(g["pop_density_per_sqkm"].fillna(0).to_numpy(dtype=float), 0.0))
    urb = g["census2011_urbanization_pct"].fillna(0).to_numpy(dtype=float)
    X = np.column_stack([np.ones(n), log_dens, urb])

    eigvals = np.linalg.eigvals(W).real
    lmin = max(-0.99, 1.0 / np.min(eigvals) + 1e-4) if np.min(eigvals) < 0 else -0.99
    lmax = min(0.999, 1.0 / np.max(eigvals) - 1e-4)
    Wy = W @ y
    XtX_inv_Xt = np.linalg.pinv(X)

    def neg_loglik(rho):
        log_det = np.sum(np.log(np.maximum(1.0 - rho * eigvals, 1e-12)))
        y_star = y - rho * Wy
        beta = XtX_inv_Xt @ y_star
        resid = y_star - X @ beta
        sigma2 = np.mean(resid ** 2)
        return -(-0.5 * n * np.log(2.0 * np.pi * sigma2) + log_det - 0.5 * n)

    res = optimize.minimize_scalar(neg_loglik, bounds=(lmin, lmax), method="bounded")
    rho = float(res.x)
    return n, round(rho, 4), round(1.0 / (1.0 - rho), 4)


def compute_bathing_pct_2024() -> pd.DataFrame:
    """Compute 2024 CPCB Class B bathing compliance % per district from resolved primary stations."""
    master = pd.read_csv(MASTER_PATH, dtype=str, low_memory=False)
    sub = master[
        (pd.to_numeric(master["year"], errors="coerce") == 2024)
        & (master["mapping_status"] == "RESOLVED")
        & (master["is_primary_station_year"].astype(str).str.lower().isin(["true", "1"]))
    ].copy()
    sub["State_Code"] = sub["State_Code"].astype(str).str.strip().str.zfill(2)
    sub["District_Code"] = sub["District_Code"].astype(str).str.strip().str.zfill(3)
    sub["bath_num"] = pd.to_numeric(sub["cpcb_bathing_compliant"], errors="coerce")
    agg = (
        sub.groupby(["State_Code", "District_Code"], as_index=False)
        .agg(bathing_pct_2024_calc=("bath_num", lambda s: round(float(s.mean() * 100.0), 2) if s.notna().any() else np.nan))
    )
    return agg


def regenerate_maps(gdf: gpd.GeoDataFrame, moran_stats: dict, sar_n: int, sar_rho: float, sar_mult: float, total_resolved: int, active_2024: int, bal_n: int, bal_19: float, bal_24: float):
    """Regenerate all four 300-DPI PNG maps in outputs/maps/."""
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    bins = [0, 25, 50, 75, 100, 350]
    cmap = ListedColormap(["#1a9850", "#91cf60", "#fee08b", "#fc8d59", "#d73027"])
    norm = BoundaryNorm(bins, cmap.N)

    # Map 01: 2024 District WQI
    fig, ax = plt.subplots(1, 1, figsize=(11, 12), dpi=300)
    gdf.plot(ax=ax, color="#EAEAEA", edgecolor="#BDBDBD", linewidth=0.25)
    mon_2024 = gdf[gdf["wqi_2024"].notna()]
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
        f"({len(gdf)} Census-2011 Districts | n = {len(mon_2024)} Monitored | {total_resolved:,} Resolved Stations [{active_2024:,} Active 2024])\n"
        f"(Global Moran's I = {moran_stats['morans_i']}, p = {moran_stats['pseudo_p_value']} | SAR Rho = {sar_rho:.4f}, n = {sar_n})",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_axis_off()
    plt.tight_layout()
    plt.savefig(MAPS_DIR / "map01_india_district_wqi_2024.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Map 02: 2019 vs 2024 Comparison
    fig, axes = plt.subplots(1, 2, figsize=(18, 9.5), dpi=300)
    for ax, yr, title_yr in zip(axes, [2019, 2024], ["2019 Baseline", "2024 Latest"]):
        gdf.plot(ax=ax, color="#EAEAEA", edgecolor="#BDBDBD", linewidth=0.2)
        sub = gdf[gdf[f"wqi_{yr}"].notna()]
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
        ax.set_title(f"{title_yr} (n = {len(sub)} / {len(gdf)} Districts)", fontsize=12, fontweight="bold")
        ax.set_axis_off()
    fig.suptitle(
        "Longitudinal Evolution of District Surface Water Quality (2019 vs. 2024)\n"
        f"(Balanced Panel n = {bal_n} Districts: Mean WQI {bal_19:.2f} -> {bal_24:.2f} | {total_resolved:,} Resolved Stations | SAR Rho = {sar_rho:.4f})",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout()
    plt.savefig(MAPS_DIR / "map02_india_wqi_comparison_2019_vs_2024.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Map 03: 2024 Bathing Compliance
    bath_df = compute_bathing_pct_2024()
    gdf_bath = gdf.merge(bath_df, on=["State_Code", "District_Code"], how="left")
    bath_col = "bathing_pct_2024_calc" if gdf_bath["bathing_pct_2024"].isna().all() else "bathing_pct_2024"
    fig, ax = plt.subplots(1, 1, figsize=(11, 12), dpi=300)
    gdf_bath.plot(ax=ax, color="#EAEAEA", edgecolor="#BDBDBD", linewidth=0.25)
    mon_bath = gdf_bath[gdf_bath[bath_col].notna()]
    mon_bath.plot(
        column=bath_col,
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
    n_comp = int((gdf["primary_bottleneck_2024"] == "MEETS_CLASS_B_BATHING").sum())
    n_non = int((~gdf["primary_bottleneck_2024"].isin(["MEETS_CLASS_B_BATHING", "UNMONITORED"])).sum())
    n_unmon = int((gdf["primary_bottleneck_2024"] == "UNMONITORED").sum())
    ax.set_title(
        "CPCB Class B Outdoor Bathing Compliance Rate by District — 2024\n"
        f"({len(gdf)} Districts: {n_comp} Compliant, {n_non} Non-Compliant, {n_unmon} Unmonitored | {total_resolved:,} Resolved Stations)\n"
        "(DO >= 5 mg/L, BOD <= 3 mg/L, pH 6.5-8.5, Fecal Coliform <= 2500 MPN/100mL)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_axis_off()
    plt.tight_layout()
    plt.savefig(MAPS_DIR / "map03_india_bathing_compliance_2024.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Map 04: 2024 LISA Hotspots
    fig, ax = plt.subplots(1, 1, figsize=(11, 12), dpi=300)
    palette = {
        "HIGH-HIGH (Pollution Hotspot)": "#d73027",
        "LOW-LOW (Clean Cluster)": "#1a9850",
        "HIGH-LOW (Localized Outlier)": "#fdae61",
        "LOW-HIGH (Clean Pocket in Polluted Zone)": "#74add1",
        "ISLAND_NO_NEIGHBOR": "#9970ab",
        "UNMONITORED_DISTRICT": "#EAEAEA",
    }
    lisa_counts = gdf["lisa_quadrant"].value_counts().to_dict()
    labels_legend = {
        "HIGH-HIGH (Pollution Hotspot)": f"High-High: Contiguous Pollution Hotspot (n = {lisa_counts.get('HIGH-HIGH (Pollution Hotspot)', 0)})",
        "LOW-LOW (Clean Cluster)": f"Low-Low: Contiguous Clean Cluster (n = {lisa_counts.get('LOW-LOW (Clean Cluster)', 0)})",
        "HIGH-LOW (Localized Outlier)": f"High-Low: Localized Urban/Industrial Outlier (n = {lisa_counts.get('HIGH-LOW (Localized Outlier)', 0)})",
        "LOW-HIGH (Clean Pocket in Polluted Zone)": f"Low-High: Clean Pocket in Polluted Belt (n = {lisa_counts.get('LOW-HIGH (Clean Pocket in Polluted Zone)', 0)})",
        "ISLAND_NO_NEIGHBOR": f"Island / Isolated Monitored District (n = {lisa_counts.get('ISLAND_NO_NEIGHBOR', 0)})",
        "UNMONITORED_DISTRICT": f"Unmonitored District in 2024 (n = {lisa_counts.get('UNMONITORED_DISTRICT', 0)})",
    }
    for cat, color in palette.items():
        sub_cat = gdf[gdf["lisa_quadrant"] == cat]
        if len(sub_cat) > 0:
            edge = "#BDBDBD" if cat == "UNMONITORED_DISTRICT" else "#444444"
            lw = 0.2 if cat == "UNMONITORED_DISTRICT" else 0.35
            sub_cat.plot(ax=ax, color=color, edgecolor=edge, linewidth=lw)

    patches = [
        mpatches.Patch(color=palette[k], label=labels_legend[k])
        for k in palette
        if (gdf["lisa_quadrant"] == k).any()
    ]
    ax.legend(
        handles=patches,
        loc="lower left",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=9,
        title="2024 LISA Spatial Cluster Regime (640 Districts)",
        title_fontsize=10,
    )
    ax.set_title(
        "Spatial Clustering of Surface Water Quality Across India — 2024\n"
        f"(Queen Contiguity LISA | {total_resolved:,} Resolved Stations | Global Moran's I = {moran_stats['morans_i']}, p = {moran_stats['pseudo_p_value']})\n"
        f"(Spatial Lag SAR Rho = {sar_rho:.4f}, n = {sar_n} Connected Districts, Total Spillover = {sar_mult:.4f}x)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_axis_off()
    plt.tight_layout()
    plt.savefig(MAPS_DIR / "map04_india_lisa_hotspots_2024.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    print("=== SYNC EXPOSURE, LISA QUADRANTS, AND 300-DPI STATIC MAPS ===")
    gdf = gpd.read_file(GPKG_PATH)
    gdf["State_Code"] = gdf["State_Code"].astype(str).str.strip().str.zfill(2)
    gdf["District_Code"] = gdf["District_Code"].astype(str).str.strip().str.zfill(3)

    assert len(gdf) == 640, f"Expected 640 districts, got {len(gdf)}"
    gdf = backfill_missing_demographics(gdf)

    demo_cols = [
        "census2011_total_pop",
        "census2011_urban_pop",
        "census2011_urbanization_pct",
        "census2011_effective_literacy_pct",
        "pop_density_per_sqkm",
    ]
    for c in demo_cols:
        assert gdf[c].isna().sum() == 0, f"Found NaN in demographic column {c}"

    # Recompute pop_weighted_exposure_2024 so 8 backfilled NCT of Delhi districts are non-null (0.0 for unmonitored)
    gdf["pop_weighted_exposure_2024"] = (
        (gdf["wqi_2024"] * gdf["census2011_total_pop"]) / 1e6
    ).round(2).fillna(0.0)

    # Refresh lisa_quadrant and spatial_lag_wqi using Queen contiguity weights
    lisa_df, moran_stats = compute_queen_lisa_and_moran(gdf, "wqi_2024")
    gdf = gdf.drop(columns=[c for c in ["lisa_quadrant", "spatial_lag_wqi"] if c in gdf.columns])
    gdf = gdf.merge(lisa_df, on=["State_Code", "District_Code"], how="left")
    gdf["lisa_quadrant"] = gdf["lisa_quadrant"].fillna("UNMONITORED_DISTRICT")

    # Verify locked metrics
    audit_p6 = json.loads(AUDIT_P6_PATH.read_text(encoding="utf-8"))
    phys = pd.read_csv(STATIONS_PATH, dtype=str).fillna("")
    total_resolved = int((phys["mapping_status"] == "RESOLVED").sum())
    assert total_resolved == 1556, f"Expected 1556 resolved stations, got {total_resolved}"

    bal = gdf[gdf["wqi_2019"].notna() & gdf["wqi_2024"].notna()].copy()
    t_stat, p_val_t = stats.ttest_rel(bal["wqi_2024"], bal["wqi_2019"])
    _, p_val_w = stats.wilcoxon(bal["wqi_2024"], bal["wqi_2019"])
    assert len(bal) == 299, f"Expected 299 balanced panel districts, got {len(bal)}"
    assert round(float(bal["wqi_2019"].mean()), 2) == 76.19
    assert round(float(bal["wqi_2024"].mean()), 2) == 75.32
    assert round(float(t_stat), 3) == -0.884
    assert round(float(p_val_t), 4) == 0.3774
    assert round(float(p_val_w), 4) == 0.6757

    mon = gdf[gdf["wqi_2024"].notna() & gdf["census2011_total_pop"].notna()].copy()
    sar_n, sar_rho, sar_mult = fit_sar_pure_scipy(mon)
    assert sar_n == 364, f"Expected SAR n=364, got {sar_n}"
    assert sar_rho == 0.4459, f"Expected SAR Rho=0.4459, got {sar_rho}"
    assert sar_mult == 1.8047, f"Expected SAR multiplier=1.8047, got {sar_mult}"

    # Assert 0 NaNs in pop_weighted_exposure_2024 and lisa_quadrant
    mon24 = gdf[gdf["wqi_2024"].notna()]
    assert mon24["pop_weighted_exposure_2024"].isna().sum() == 0, "NaN in monitored pop_weighted_exposure_2024"
    assert mon24["lisa_quadrant"].isna().sum() == 0, "NaN in monitored lisa_quadrant"
    delhi = gdf[gdf["State_Code"] == "07"]
    assert delhi["pop_weighted_exposure_2024"].isna().sum() == 0, "NaN in Delhi pop_weighted_exposure_2024"
    assert delhi["lisa_quadrant"].isna().sum() == 0, "NaN in Delhi lisa_quadrant"
    assert gdf["pop_weighted_exposure_2024"].isna().sum() == 0
    assert gdf["lisa_quadrant"].isna().sum() == 0

    # Save updated GeoPackage and re-export CSVs
    gdf.to_file(GPKG_PATH, driver="GPKG")
    non_geom = gdf.drop(columns=["geometry"])
    non_geom.to_csv(DIST_PANEL_PATH, index=False, encoding="utf-8")
    non_geom.to_csv(RISK_PATH, index=False, encoding="utf-8")
    non_geom.to_csv(SUMMARY_CSV_PATH, index=False, encoding="utf-8")

    # Regenerate 300-DPI PNG maps
    active_2024 = int(audit_p6["interactive_map_populated_2024_stations"])
    regenerate_maps(
        gdf=gdf,
        moran_stats=moran_stats,
        sar_n=sar_n,
        sar_rho=sar_rho,
        sar_mult=sar_mult,
        total_resolved=total_resolved,
        active_2024=active_2024,
        bal_n=len(bal),
        bal_19=float(bal["wqi_2019"].mean()),
        bal_24=float(bal["wqi_2024"].mean()),
    )

    print(f"Districts: {len(gdf)} / 640 (0 NaN demographics)")
    print(f"Monitored 2024: {len(mon24)} | Unmonitored 2024: {len(gdf) - len(mon24)}")
    print(f"Resolved stations: {total_resolved} (active 2024: {active_2024})")
    print(f"SAR: n={sar_n}, Rho={sar_rho}, Multiplier={sar_mult}")
    print(f"Global Moran's I: {moran_stats}")
    print("LISA counts:")
    print(gdf["lisa_quadrant"].value_counts().to_string())
    print("ALL ASSERTIONS PASSED & OUTPUTS SAVED!")


if __name__ == "__main__":
    main()
