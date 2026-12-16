"""
V2 Pipeline Phase 1: Statistical Repairs, Spatial Econometric Benchmark,
MAUP Masking Forensics, State Confidence Flags & NMF/GMM Source Archetyping.

Read-only on all v1.0.0-final datasets and audits.
Writes exclusively to:
  - outputs/v2_pipeline/
  - audits/v2_phase1_audit.json
"""

from __future__ import annotations

import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import esda
import geopandas as gpd
import libpysal
import numpy as np
import pandas as pd
import spreg
from sklearn.decomposition import NMF
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from statsmodels.stats.multitest import multipletests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
AUDITS_DIR = PROJECT_ROOT / "audits"
OUT_DIR = PROJECT_ROOT / "outputs" / "v2_pipeline"
OUT_AUDIT = AUDITS_DIR / "v2_phase1_audit.json"

GPKG_IN = PROCESSED_DIR / "india_districts_sdg6_spatial.gpkg"
PHYS_IN = PROCESSED_DIR / "nwmp_physical_stations.csv"
MASTER_IN = PROCESSED_DIR / "nwmp_station_year_master.csv"
STATE_UNRES_IN = AUDITS_DIR / "step07_state_unresolved_summary.csv"


def load_active_2024_stations(gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    """Return the exact 1,402 active, district-resolved 2024 stations."""
    phys = pd.read_csv(PHYS_IN, dtype=str).fillna("")
    master = pd.read_csv(MASTER_IN, low_memory=False)
    master["station_code"] = master["station_code"].astype(str).str.strip()

    res_st = phys[phys["mapping_status"] == "RESOLVED"].copy()
    res_st["State_Code"] = res_st["State_Code"].str.strip().str.zfill(2)
    res_st["District_Code"] = res_st["District_Code"].str.strip().str.zfill(3)
    res_st["station_code"] = res_st["station_code"].str.strip()

    m24 = master[
        (master["year"] == 2024)
        & (master["is_primary_station_year"].astype(str).str.lower().isin(["true", "1"]))
    ].drop_duplicates("station_code")

    drop_overlap = [
        c for c in m24.columns
        if c in res_st.columns and c != "station_code"
    ]
    m24_clean = m24.drop(columns=drop_overlap)

    merged = res_st.merge(m24_clean, on="station_code", how="left")
    dist_keys = gdf[["State_Code", "District_Code"]].drop_duplicates()
    merged = merged.merge(dist_keys, on=["State_Code", "District_Code"], how="inner")

    active24 = merged[merged["wqi_score"].notna()].copy().reset_index(drop=True)
    assert len(active24) == 1402, f"Expected 1402 active 2024 stations, got {len(active24)}"
    return active24


def task1_parameter_inventory(active24: pd.DataFrame) -> list[dict]:
    """Compute exact non-null counts and percentages for water-quality columns."""
    param_specs = [
        ("rep_do_mgl", "Dissolved Oxygen (mg/L)"),
        ("rep_bod_mgl", "Biochemical Oxygen Demand (mg/L)"),
        ("rep_ph", "pH"),
        ("rep_fc_mpn", "Faecal Coliform (MPN/100mL)"),
        ("rep_fs_mpn", "Faecal Streptococci (MPN/100mL)"),
        ("rep_cond_umhos", "Electrical Conductivity (umhos/cm)"),
        ("rep_nitrate_mgl", "Nitrate (mg/L)"),
        ("rep_tc_mpn", "Total Coliform (MPN/100mL)"),
        ("rep_temp_c", "Temperature (C)"),
        ("wqi_score", "WQI Score"),
        ("cpcb_bathing_compliant", "CPCB Class B Bathing Compliant"),
    ]
    n_total = len(active24)
    inventory = []
    for col, label in param_specs:
        non_null = int(active24[col].notna().sum())
        pct = round(100.0 * non_null / n_total, 2)
        inventory.append({
            "column": col,
            "parameter": label,
            "non_null_count": non_null,
            "missing_count": int(n_total - non_null),
            "availability_pct": pct,
        })
    return inventory


def build_queen_weights_364(gdf: gpd.GeoDataFrame):
    """Build row-standardized Queen contiguity weights (EPSG:7755, 100m buffer) matching Phase 6."""
    mon = gdf[gdf["wqi_2024"].notna() & gdf["census2011_total_pop"].notna()].copy()
    g = mon.to_crs(epsg=7755).copy().reset_index(drop=True)

    buf = g[["geometry"]].copy()
    buf["geometry"] = buf.geometry.buffer(100.0)
    pairs = gpd.sjoin(buf, buf, how="inner", predicate="intersects")
    pairs = pairs[pairs.index != pairs["index_right"]]

    n = len(g)
    W_np = np.zeros((n, n), dtype=float)
    W_np[pairs.index.to_numpy(), pairs["index_right"].to_numpy()] = 1.0
    keep = W_np.sum(axis=1) > 0

    g_conn = g.loc[keep].reset_index(drop=True)
    g_islands = g.loc[~keep].reset_index(drop=True)
    W_sub = W_np[np.ix_(keep, keep)]
    W_std = W_sub / W_sub.sum(axis=1, keepdims=True)

    assert len(mon) == 368, f"Expected 368 monitored districts, got {len(mon)}"
    assert len(g_conn) == 364, f"Expected 364 connected districts, got {len(g_conn)}"
    assert len(g_islands) == 4, f"Expected 4 island districts, got {len(g_islands)}"
    return mon, g_conn, g_islands, W_std


def task2_fdr_lisa(
    gdf: gpd.GeoDataFrame,
    g_conn: gpd.GeoDataFrame,
    g_islands: gpd.GeoDataFrame,
    W_std: np.ndarray,
) -> tuple[gpd.GeoDataFrame, dict]:
    """Run Moran_Local (perm=999, seed=42) and apply Benjamini-Hochberg FDR control."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        w_lib = libpysal.weights.full2W(W_std)
        w_lib.transform = "r"

    y = g_conn["wqi_2024"].to_numpy(dtype=float)
    lisa = esda.Moran_Local(y, w_lib, permutations=999, seed=42)
    _, p_fdr, _, _ = multipletests(lisa.p_sim, alpha=0.05, method="fdr_bh")

    q_map = {1: "HH", 2: "LH", 3: "LL", 4: "HL"}
    raw_labels = [
        q_map[int(q)] if p < 0.05 else "Not Significant"
        for q, p in zip(lisa.q, lisa.p_sim)
    ]
    fdr_labels = [
        q_map[int(q)] if p < 0.05 else "Not Significant"
        for q, p in zip(lisa.q, p_fdr)
    ]

    conn_df = pd.DataFrame({
        "State_Code": g_conn["State_Code"].values,
        "District_Code": g_conn["District_Code"].values,
        "lisa_i": np.round(lisa.Is, 6),
        "lisa_p_sim": np.round(lisa.p_sim, 6),
        "lisa_p_fdr": np.round(p_fdr, 6),
        "lisa_raw_cluster": raw_labels,
        "lisa_fdr_cluster": fdr_labels,
    })

    island_df = pd.DataFrame({
        "State_Code": g_islands["State_Code"].values,
        "District_Code": g_islands["District_Code"].values,
        "lisa_raw_cluster": "Island",
        "lisa_fdr_cluster": "Island",
    })

    lisa_all = pd.concat([conn_df, island_df], ignore_index=True)
    out = gdf.merge(lisa_all, on=["State_Code", "District_Code"], how="left")
    out["lisa_raw_cluster"] = out["lisa_raw_cluster"].fillna("Unmonitored")
    out["lisa_fdr_cluster"] = out["lisa_fdr_cluster"].fillna("Unmonitored")

    assert len(out) == 640, f"Expected 640 districts, got {len(out)}"
    assert out["lisa_fdr_cluster"].isna().sum() == 0, "NaNs in lisa_fdr_cluster"
    assert int((out["lisa_fdr_cluster"] == "Island").sum()) == 4
    assert int((out["lisa_fdr_cluster"] == "Unmonitored").sum()) == 272

    summary = {
        "connected_districts": int(len(g_conn)),
        "island_districts": 4,
        "unmonitored_districts": 272,
        "raw_significant_count_p05": int((lisa.p_sim < 0.05).sum()),
        "fdr_significant_count_p05": int((p_fdr < 0.05).sum()),
        "raw_cluster_counts": out["lisa_raw_cluster"].value_counts().to_dict(),
        "fdr_cluster_counts": out["lisa_fdr_cluster"].value_counts().to_dict(),
    }
    return out, summary


def task3_spatial_benchmark(g_conn: gpd.GeoDataFrame, W_std: np.ndarray) -> tuple[pd.DataFrame, dict]:
    """Estimate OLS, SLX, SEM, SAR, SDM via spreg and compute exact LeSage-Pace decomposition."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        w_lib = libpysal.weights.full2W(W_std)
        w_lib.transform = "r"

    n = len(g_conn)
    y = g_conn["wqi_2024"].to_numpy(dtype=float).reshape(-1, 1)
    x_names = ["log1p_pop_density", "urbanization_pct"]
    X = np.column_stack([
        np.log1p(np.maximum(g_conn["pop_density_per_sqkm"].fillna(0).to_numpy(dtype=float), 0.0)),
        g_conn["census2011_urbanization_pct"].fillna(0).to_numpy(dtype=float),
    ])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m_ols = spreg.OLS(y, X, name_y="wqi_2024", name_x=x_names)
        m_slx = spreg.OLS(y, X, w=w_lib, slx_lags=1, name_y="wqi_2024", name_x=x_names)
        m_sem = spreg.ML_Error(y, X, w=w_lib, name_y="wqi_2024", name_x=x_names)
        m_sar = spreg.ML_Lag(y, X, w=w_lib, name_y="wqi_2024", name_x=x_names)
        m_sdm = spreg.ML_Lag(y, X, w=w_lib, slx_lags=1, name_y="wqi_2024", name_x=x_names)

    def extract_row(name: str, mod, spatial_param_name: str, spatial_param_val: float | None) -> dict:
        betas = mod.betas.ravel()
        return {
            "model": name,
            "n": int(mod.n),
            "k_params": int(len(betas)),
            "log_likelihood": round(float(mod.logll), 4),
            "aic": round(float(mod.aic), 4),
            "spatial_param_name": spatial_param_name,
            "spatial_param_value": round(float(spatial_param_val), 6) if spatial_param_val is not None else np.nan,
            "beta_intercept": round(float(betas[0]), 4),
            "beta_log1p_pop_density": round(float(betas[1]), 4),
            "beta_urbanization_pct": round(float(betas[2]), 4),
            "beta_wx_log1p_pop_density": round(float(betas[3]), 4) if "SLX" in name or "SDM" in name else np.nan,
            "beta_wx_urbanization_pct": round(float(betas[4]), 4) if "SLX" in name or "SDM" in name else np.nan,
        }

    rows = [
        extract_row("OLS", m_ols, "none", None),
        extract_row("SLX", m_slx, "none", None),
        extract_row("SEM", m_sem, "lambda", m_sem.lam),
        extract_row("SAR", m_sar, "rho", m_sar.rho),
        extract_row("SDM", m_sdm, "rho", m_sdm.rho),
    ]
    comp_df = pd.DataFrame(rows)
    best_model = comp_df.loc[comp_df["aic"].idxmin(), "model"]

    # Exact LeSage & Pace (2009) decomposition for SAR
    rho = float(m_sar.rho)
    S_inv = np.linalg.inv(np.eye(n) - rho * W_std)
    direct_impact = float(np.trace(S_inv) / n)
    total_impact = float(1.0 / (1.0 - rho))
    indirect_impact = total_impact - direct_impact
    true_amp_ratio = total_impact / direct_impact

    # Save W and (I - rho*W)^-1 plus district ID order
    np.savez_compressed(
        OUT_DIR / "sar_matrices.npz",
        W=np.round(W_std, 4),
        S_inv=np.round(S_inv, 4),
        rho=np.array([round(rho, 6)]),
        state_codes=g_conn["State_Code"].to_numpy(dtype=str),
        district_codes=g_conn["District_Code"].to_numpy(dtype=str),
        gid_2=g_conn["GID_2"].to_numpy(dtype=str),
    )

    sar_summary = {
        "best_aic_model": str(best_model),
        "sar_rho": round(rho, 6),
        "sar_rho_4dec": round(rho, 4),
        "lesage_pace_direct_impact": round(direct_impact, 6),
        "lesage_pace_indirect_impact": round(indirect_impact, 6),
        "lesage_pace_total_impact": round(total_impact, 6),
        "true_total_to_direct_ratio": round(true_amp_ratio, 6),
        "unadjusted_multiplier_baseline": 1.8047,
        "direct_feedback_pct": round(100.0 * (direct_impact - 1.0), 4),
        "indirect_share_of_total_pct": round(100.0 * (indirect_impact / total_impact), 2),
        "model_comparison": rows,
    }
    return comp_df, sar_summary


def task4_maup_confidence_and_archetyping(
    gdf: gpd.GeoDataFrame,
    active24: pd.DataFrame,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame, dict]:
    """Compute district MAUP masking, state confidence flags, and NMF/GMM station archetypes."""
    # --- 4a. MAUP Masking ---
    st = active24.copy()
    st["fails_class_b"] = (
        (pd.to_numeric(st["cpcb_bathing_compliant"], errors="coerce") == 0)
        | (pd.to_numeric(st["rep_do_mgl"], errors="coerce") < 5.0)
        | (pd.to_numeric(st["rep_bod_mgl"], errors="coerce") > 3.0)
        | (pd.to_numeric(st["rep_fc_mpn"], errors="coerce") > 2500.0)
        | (pd.to_numeric(st["rep_ph"], errors="coerce") < 6.5)
        | (pd.to_numeric(st["rep_ph"], errors="coerce") > 8.5)
    )

    dist_agg = (
        st.groupby(["State_Code", "District_Code"], as_index=False)
        .agg(
            active_stations_2024_v2=("station_code", "nunique"),
            max_station_wqi_2024=("wqi_score", "max"),
            min_station_wqi_2024=("wqi_score", "min"),
            any_station_fails_class_b_2024=("fails_class_b", "any"),
        )
    )
    dist_agg["intra_district_wqi_spread_2024"] = np.round(
        dist_agg["max_station_wqi_2024"] - dist_agg["min_station_wqi_2024"], 2
    )
    dist_agg["max_station_wqi_2024"] = np.round(dist_agg["max_station_wqi_2024"], 2)
    dist_agg["min_station_wqi_2024"] = np.round(dist_agg["min_station_wqi_2024"], 2)

    gdf = gdf.merge(dist_agg, on=["State_Code", "District_Code"], how="left")
    gdf["any_station_fails_class_b_2024"] = gdf["any_station_fails_class_b_2024"].fillna(False).astype(bool)
    gdf["maup_masking_flag"] = (
        gdf["wqi_2024"].notna()
        & (gdf["wqi_2024"] <= 100.0)
        & ((gdf["max_station_wqi_2024"] > 120.0) | gdf["any_station_fails_class_b_2024"])
    )

    # --- 4b. State Confidence Flags from 2,101-station resolution dataset ---
    phys = pd.read_csv(PHYS_IN, dtype=str).fillna("")
    assert len(phys) == 2101, f"Expected 2101 physical stations, got {len(phys)}"
    state_unres = pd.read_csv(STATE_UNRES_IN)
    state_unres["state_key"] = state_unres["canonical_state_name"].astype(str).str.strip().str.upper()

    # Also compute full 2,101-station state totals for audit transparency
    phys_state = (
        phys.assign(
            state_key=phys["canonical_state_name"].str.strip().str.upper(),
            is_unres=(phys["mapping_status"] != "RESOLVED").astype(int),
        )
        .groupby("state_key", as_index=False)
        .agg(
            total_physical_stations=("station_code", "count"),
            unresolved_physical_stations=("is_unres", "sum"),
        )
    )
    phys_state["physical_unresolved_share"] = np.round(
        phys_state["unresolved_physical_stations"] / phys_state["total_physical_stations"], 4
    )

    state_lookup = state_unres.merge(phys_state, on="state_key", how="outer")
    state_lookup["unresolved_share"] = state_lookup["unresolved_share"].fillna(
        state_lookup["physical_unresolved_share"]
    )
    state_lookup["state_lower_confidence"] = state_lookup["unresolved_share"] > 0.15

    gdf["state_key"] = gdf["Census_State_Name"].astype(str).str.strip().str.upper()
    gdf = gdf.merge(
        state_lookup[["state_key", "unresolved_share", "state_lower_confidence"]].rename(
            columns={"unresolved_share": "state_unresolved_share"}
        ),
        on="state_key",
        how="left",
    ).drop(columns=["state_key"])
    gdf["state_unresolved_share"] = gdf["state_unresolved_share"].fillna(0.0)
    gdf["state_lower_confidence"] = gdf["state_lower_confidence"].fillna(False).astype(bool)

    # --- 4c. NMF & GMM Source Archetyping on 1,402 active 2024 stations ---
    feat_df = pd.DataFrame({
        "do_deficit": np.clip(8.0 - pd.to_numeric(st["rep_do_mgl"], errors="coerce"), 0.0, None),
        "bod": np.clip(pd.to_numeric(st["rep_bod_mgl"], errors="coerce"), 0.0, None),
        "log1p_fc": np.log1p(np.clip(pd.to_numeric(st["rep_fc_mpn"], errors="coerce"), 0.0, None)),
        "ph_dev": np.abs(pd.to_numeric(st["rep_ph"], errors="coerce") - 7.0),
        "log1p_ec": np.log1p(np.clip(pd.to_numeric(st["rep_cond_umhos"], errors="coerce"), 0.0, None)),
        "nitrate": np.clip(pd.to_numeric(st["rep_nitrate_mgl"], errors="coerce"), 0.0, None),
    })
    feat_imputed = feat_df.copy()
    for col in feat_imputed.columns:
        feat_imputed[col] = feat_imputed[col].fillna(feat_imputed[col].median())

    # Min-max scale to [0, 1] so all parameters contribute on a comparable non-negative scale
    mm_scaler = MinMaxScaler()
    X_nmf = mm_scaler.fit_transform(feat_imputed.to_numpy(dtype=float))
    nmf = NMF(n_components=3, init="nndsvda", max_iter=1000, random_state=42)
    W_nmf = nmf.fit_transform(X_nmf)
    H_nmf = nmf.components_

    # GaussianMixture with BIC selection over k in 2..4 on standardized features
    std_scaler = StandardScaler()
    X_gmm = std_scaler.fit_transform(feat_imputed.to_numpy(dtype=float))
    gmm_models = {}
    gmm_bics = {}
    for k in [2, 3, 4]:
        gm = GaussianMixture(n_components=k, random_state=42, n_init=5)
        gm.fit(X_gmm)
        gmm_models[k] = gm
        gmm_bics[k] = round(float(gm.bic(X_gmm)), 2)

    best_k = min(gmm_bics, key=gmm_bics.get)
    best_gmm = gmm_models[best_k]
    gmm_clusters = best_gmm.predict(X_gmm)

    # Identify NMF component semantics from H_nmf loadings
    feat_names = list(feat_df.columns)
    comp_profiles = {
        f"comp_{i}": {fn: round(float(H_nmf[i, j]), 4) for j, fn in enumerate(feat_names)}
        for i in range(3)
    }

    # Assign human-readable archetype per station using WQI + dominant stressor ratios
    st["nmf_comp_0"] = np.round(W_nmf[:, 0], 4)
    st["nmf_comp_1"] = np.round(W_nmf[:, 1], 4)
    st["nmf_comp_2"] = np.round(W_nmf[:, 2], 4)
    st["nmf_dominant_component"] = np.argmax(W_nmf, axis=1)
    st["gmm_cluster"] = gmm_clusters

    # Compute standardized z-scores for interpretable archetype assignment
    z_df = pd.DataFrame(X_gmm, columns=feat_names)
    sewage_score = z_df["bod"] + z_df["log1p_fc"] + z_df["do_deficit"]
    ind_saline_score = z_df["log1p_ec"] + z_df["ph_dev"] + 0.5 * z_df["nitrate"]

    archetypes = []
    for idx in range(len(st)):
        wqi_val = float(st.loc[idx, "wqi_score"])
        fails = bool(st.loc[idx, "fails_class_b"])
        sev = float(sewage_score.iloc[idx])
        ind = float(ind_saline_score.iloc[idx])
        if wqi_val <= 50.0 and not fails and sev < 1.0 and ind < 1.5:
            archetypes.append("Clean/Background")
        elif sev > 2.5 and ind > 2.0:
            archetypes.append("Mixed Severe")
        elif ind > sev and ind > 1.0:
            archetypes.append("Industrial/Saline-Dominated")
        elif sev >= 0.0 or fails:
            archetypes.append("Sewage-Dominated")
        else:
            archetypes.append("Clean/Background")

    st["pollution_archetype"] = archetypes

    summary = {
        "maup_masked_districts_count": int(gdf["maup_masking_flag"].sum()),
        "maup_masked_top5": (
            gdf[gdf["maup_masking_flag"]]
            .sort_values("intra_district_wqi_spread_2024", ascending=False)
            .head(5)[
                ["Census_State_Name", "Census_District_Name", "wqi_2024", "max_station_wqi_2024", "intra_district_wqi_spread_2024"]
            ]
            .to_dict(orient="records")
        ),
        "lower_confidence_states_count": int(state_lookup["state_lower_confidence"].sum()),
        "lower_confidence_districts_count": int(gdf["state_lower_confidence"].sum()),
        "nmf_reconstruction_err": round(float(nmf.reconstruction_err_), 4),
        "nmf_component_profiles": comp_profiles,
        "gmm_bic_scores": gmm_bics,
        "gmm_selected_k": int(best_k),
        "station_archetype_counts": st["pollution_archetype"].value_counts().to_dict(),
    }
    return gdf, st, summary


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== V2 PIPELINE PHASE 1: REPAIRS & FORENSICS ===")

    gdf = gpd.read_file(GPKG_IN)
    gdf["State_Code"] = gdf["State_Code"].astype(str).str.strip().str.zfill(2)
    gdf["District_Code"] = gdf["District_Code"].astype(str).str.strip().str.zfill(3)

    active24 = load_active_2024_stations(gdf)

    # Task 1
    param_inv = task1_parameter_inventory(active24)
    print("\n--- [1] PARAMETER AVAILABILITY INVENTORY (n = 1,402 active 2024 stations) ---")
    print(pd.DataFrame(param_inv).to_string(index=False))

    # Task 2
    _, g_conn, g_islands, W_std = build_queen_weights_364(gdf)
    gdf_lisa, lisa_summary = task2_fdr_lisa(gdf, g_conn, g_islands, W_std)
    print("\n--- [2] FDR-CORRECTED LISA CLUSTERS (n = 640 districts) ---")
    print(f"  Raw p<0.05: {lisa_summary['raw_significant_count_p05']} | FDR p<0.05: {lisa_summary['fdr_significant_count_p05']}")
    print("  FDR Cluster Counts:", lisa_summary["fdr_cluster_counts"])

    # Task 3
    comp_df, sar_summary = task3_spatial_benchmark(g_conn, W_std)
    print("\n--- [3] SPATIAL ECONOMETRIC BENCHMARK & LESAGE-PACE DECOMPOSITION ---")
    print(comp_df[["model", "log_likelihood", "aic", "spatial_param_name", "spatial_param_value"]].to_string(index=False))
    print(
        f"  SAR rho={sar_summary['sar_rho_4dec']} | Direct={sar_summary['lesage_pace_direct_impact']:.4f} | "
        f"Indirect={sar_summary['lesage_pace_indirect_impact']:.4f} | Total={sar_summary['lesage_pace_total_impact']:.4f} | "
        f"True Total/Direct={sar_summary['true_total_to_direct_ratio']:.4f}x (vs unadjusted 1/(1-rho)={sar_summary['unadjusted_multiplier_baseline']}x)"
    )

    # Task 4
    gdf_final, st_final, forensics_summary = task4_maup_confidence_and_archetyping(gdf_lisa, active24)
    print("\n--- [4] MAUP MASKING, STATE CONFIDENCE & STATION ARCHETYPING ---")
    print(f"  MAUP Masked Districts (mean<=100 & max>120 or Class B fail): {forensics_summary['maup_masked_districts_count']}")
    print(f"  Lower-Confidence States (>15% unresolved): {forensics_summary['lower_confidence_states_count']} ({forensics_summary['lower_confidence_districts_count']} districts)")
    print(f"  GMM BIC scores: {forensics_summary['gmm_bic_scores']} -> selected k={forensics_summary['gmm_selected_k']}")
    print("  Station Archetype Counts (n=1,402):", forensics_summary["station_archetype_counts"])

    # Task 5: Save outputs (CSV, GPKG, NPZ, JSON only — NO parquet)
    dist_csv_path = OUT_DIR / "districts_repaired_forensics.csv"
    dist_gpkg_path = OUT_DIR / "districts_repaired_forensics.gpkg"
    st_csv_path = OUT_DIR / "stations_archetyped_2024.csv"
    comp_csv_path = OUT_DIR / "spatial_model_comparison.csv"

    gdf_final.drop(columns=["geometry"]).to_csv(dist_csv_path, index=False, encoding="utf-8")
    gdf_final.to_file(dist_gpkg_path, driver="GPKG")
    st_final.to_csv(st_csv_path, index=False, encoding="utf-8")
    comp_df.to_csv(comp_csv_path, index=False, encoding="utf-8")

    audit_payload = {
        "processing_phase": "V2 Pipeline Phase 1 - Statistical Repairs & Forensics",
        "processing_date_utc": datetime.now(timezone.utc).isoformat(),
        "active_2024_stations": int(len(st_final)),
        "total_districts": int(len(gdf_final)),
        "task1_parameter_inventory": param_inv,
        "task2_fdr_lisa": lisa_summary,
        "task3_spatial_benchmark_and_lesage_pace": sar_summary,
        "task4_maup_confidence_and_archetyping": forensics_summary,
        "outputs_written": [
            "outputs/v2_pipeline/districts_repaired_forensics.csv",
            "outputs/v2_pipeline/districts_repaired_forensics.gpkg",
            "outputs/v2_pipeline/stations_archetyped_2024.csv",
            "outputs/v2_pipeline/spatial_model_comparison.csv",
            "outputs/v2_pipeline/sar_matrices.npz",
            "audits/v2_phase1_audit.json",
        ],
    }
    OUT_AUDIT.write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")
    print(f"\nSaved all v2_pipeline outputs and {OUT_AUDIT}")


if __name__ == "__main__":
    main()
