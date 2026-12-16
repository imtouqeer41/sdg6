"""
V2 Pipeline Phase 2: Leak-Free Spatial ML Benchmark, Preferential-Sampling
Conformal Intervals, Meyer & Pebesma AOA, Interventional XAI Drivers,
HiGHS MILP CPCB Station Placement, and NetworkX Pollution Corridors.

Reads from:
  - outputs/v2_pipeline/districts_repaired_forensics.gpkg
  - outputs/v2_pipeline/sar_matrices.npz

Writes exclusively to:
  - outputs/v2_pipeline/
  - audits/v2_phase2_audit.json
"""

from __future__ import annotations

import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
V2_DIR = PROJECT_ROOT / "outputs" / "v2_pipeline"
AUDITS_DIR = PROJECT_ROOT / "audits"

GPKG_IN = V2_DIR / "districts_repaired_forensics.gpkg"
NPZ_IN = V2_DIR / "sar_matrices.npz"
OUT_AUDIT = AUDITS_DIR / "v2_phase2_audit.json"

EXOG_COLS = [
    "log1p_pop_density",
    "census2011_urbanization_pct",
    "census2011_effective_literacy_pct",
    "log1p_total_pop",
    "log1p_area_sq_km",
    "proj_x_km",
    "proj_y_km",
]

FEATURE_LABELS = {
    "log1p_pop_density": "Population Density",
    "census2011_urbanization_pct": "Urbanization (%)",
    "census2011_effective_literacy_pct": "Effective Literacy (%)",
    "log1p_total_pop": "Total Population",
    "log1p_area_sq_km": "District Area",
    "proj_x_km": "East-West Geography",
    "proj_y_km": "North-South Geography",
}


def prepare_exogenous_features(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Attach leak-free exogenous covariates and lowercase identifier aliases."""
    g = gdf.copy()
    g["State_Code"] = g["State_Code"].astype(str).str.strip().str.zfill(2)
    g["District_Code"] = g["District_Code"].astype(str).str.strip().str.zfill(3)
    g["state_name"] = g["Census_State_Name"].astype(str)
    g["district_name"] = g["Census_District_Name"].astype(str)

    g_proj = g.to_crs(epsg=7755)
    cents = g_proj.geometry.centroid
    g["proj_x_km"] = cents.x.to_numpy(dtype=float) / 1000.0
    g["proj_y_km"] = cents.y.to_numpy(dtype=float) / 1000.0
    g["log1p_pop_density"] = np.log1p(np.maximum(g["pop_density_per_sqkm"].to_numpy(dtype=float), 0.0))
    g["log1p_total_pop"] = np.log1p(np.maximum(g["census2011_total_pop"].to_numpy(dtype=float), 0.0))
    g["log1p_area_sq_km"] = np.log1p(np.maximum(g["area_sq_km"].to_numpy(dtype=float), 0.0))

    forbidden_prefixes = ("wqi_", "do_", "bod_", "fc_", "ph_", "bathing_", "lisa_")
    for col in EXOG_COLS:
        assert not col.startswith(forbidden_prefixes), f"Target leakage detected in feature {col}"
        assert g[col].isna().sum() == 0, f"NaN detected in exogenous feature {col}"
    return g


def build_rfsi_features(
    coords_train: np.ndarray,
    y_train: np.ndarray,
    coords_query: np.ndarray,
    k: int = 5,
    is_train: bool = False,
) -> np.ndarray:
    """Compute k-NN training WQI values and distances strictly inside a CV fold."""
    dists = cdist(coords_query, coords_train, metric="euclidean")
    order = np.argsort(dists, axis=1)
    if is_train:
        # Drop self-match at column 0
        nn_idx = order[:, 1 : k + 1]
    else:
        nn_idx = order[:, :k]
    row_idx = np.arange(len(coords_query))[:, None]
    nn_dists = dists[row_idx, nn_idx]
    nn_wqis = y_train[nn_idx]
    return np.hstack([nn_wqis, nn_dists])


def run_cv_scheme(
    scheme_name: str,
    groups: np.ndarray,
    X_exog: np.ndarray,
    coords: np.ndarray,
    y: np.ndarray,
) -> tuple[list[dict], dict[str, np.ndarray]]:
    """Run 5-fold GroupKFold for all 5 methods and return metrics + OOF predictions."""
    gkf = GroupKFold(n_splits=5)
    n = len(y)
    methods = [
        "Baseline_Train_Mean",
        "Baseline_Nearest_Neighbor",
        "RF_Exogenous",
        "RFSI_5NN",
        "GPR_Matern",
    ]
    oof_preds = {m: np.zeros(n, dtype=float) for m in methods}

    for train_idx, test_idx in gkf.split(X_exog, y, groups=groups):
        X_tr, X_te = X_exog[train_idx], X_exog[test_idx]
        c_tr, c_te = coords[train_idx], coords[test_idx]
        y_tr = y[train_idx]

        # 1. Training-Fold Mean
        oof_preds["Baseline_Train_Mean"][test_idx] = float(np.mean(y_tr))

        # 2. Nearest-Monitored-District WQI
        knn1 = KNeighborsRegressor(n_neighbors=1)
        knn1.fit(c_tr, y_tr)
        oof_preds["Baseline_Nearest_Neighbor"][test_idx] = knn1.predict(c_te)

        # 3. Regularized Exogenous RandomForest
        rf = RandomForestRegressor(
            n_estimators=300, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1
        )
        rf.fit(X_tr, y_tr)
        oof_preds["RF_Exogenous"][test_idx] = rf.predict(X_te)

        # 4. RFSI (k=5 neighbor WQIs & distances strictly from train fold)
        rfsi_tr = np.hstack([X_tr, build_rfsi_features(c_tr, y_tr, c_tr, k=5, is_train=True)])
        rfsi_te = np.hstack([X_te, build_rfsi_features(c_tr, y_tr, c_te, k=5, is_train=False)])
        rfsi = RandomForestRegressor(
            n_estimators=300, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1
        )
        rfsi.fit(rfsi_tr, y_tr)
        oof_preds["RFSI_5NN"][test_idx] = rfsi.predict(rfsi_te)

        # 5. Matern GPR
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        kernel = 1.0 * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(noise_level=10.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gpr = GaussianProcessRegressor(kernel=kernel, random_state=42, normalize_y=True)
            gpr.fit(X_tr_s, y_tr)
        oof_preds["GPR_Matern"][test_idx] = gpr.predict(X_te_s)

    rows = []
    for m in methods:
        pred = oof_preds[m]
        rows.append({
            "cv_scheme": scheme_name,
            "model": m,
            "n_samples": int(n),
            "cv_r2": round(float(r2_score(y, pred)), 4),
            "cv_rmse": round(float(np.sqrt(mean_squared_error(y, pred))), 4),
            "cv_mae": round(float(mean_absolute_error(y, pred)), 4),
        })
    return rows, oof_preds


def weighted_conformal_quantile(residuals: np.ndarray, weights: np.ndarray, w_new: float, alpha: float = 0.10) -> float:
    """Exact Tibshirani et al. (2019) finite-sample weighted conformal quantile."""
    total_w = float(np.sum(weights)) + float(w_new)
    p = weights / total_w
    order = np.argsort(residuals)
    sorted_r = residuals[order]
    sorted_p = p[order]
    cum_p = np.cumsum(sorted_p)
    target = 1.0 - alpha
    idx = int(np.searchsorted(cum_p, target, side="left"))
    if idx >= len(sorted_r):
        return float(sorted_r[-1])
    return float(sorted_r[idx])


def haversine_matrix_km(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Pairwise haversine distance matrix in kilometers."""
    lat_r = np.radians(lats)[:, None]
    lon_r = np.radians(lons)[:, None]
    dlat = lat_r - lat_r.T
    dlon = lon_r - lon_r.T
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_r) * np.cos(lat_r.T) * np.sin(dlon / 2.0) ** 2
    return 6371.0088 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def solve_mclp_milp(A: np.ndarray, conflict_pairs: list[tuple[int, int]], w: np.ndarray, K: int) -> list[int]:
    """Solve Exact Maximal Covering Location Problem via scipy.optimize.milp (HiGHS)."""
    n = len(w)
    # Variables: [x_0..x_{n-1}, z_0..z_{n-1}] -> 2n binary variables
    c = np.concatenate([np.zeros(n, dtype=float), -w.astype(float)])
    integrality = np.ones(2 * n, dtype=int)
    bounds = Bounds(lb=0.0, ub=1.0)

    rows_A = []
    ub_list = []

    # 1. Budget constraint: sum(x) <= K
    budget_row = np.zeros(2 * n, dtype=float)
    budget_row[:n] = 1.0
    rows_A.append(budget_row)
    ub_list.append(float(K))

    # 2. Coverage constraints: z_i - sum_{j: A[i,j]=1} x_j <= 0
    for i in range(n):
        row = np.zeros(2 * n, dtype=float)
        row[:n] = -A[i, :]
        row[n + i] = 1.0
        rows_A.append(row)
        ub_list.append(0.0)

    # 3. Minimum separation constraints: x_j + x_k <= 1
    for j, k in conflict_pairs:
        row = np.zeros(2 * n, dtype=float)
        row[j] = 1.0
        row[k] = 1.0
        rows_A.append(row)
        ub_list.append(1.0)

    A_mat = np.vstack(rows_A)
    lb_arr = np.full(len(ub_list), -np.inf, dtype=float)
    ub_arr = np.array(ub_list, dtype=float)

    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=LinearConstraint(A_mat, lb_arr, ub_arr),
    )
    if not res.success:
        raise RuntimeError(f"HiGHS MILP failed for K={K}: {res.message}")
    x_sol = np.round(res.x[:n]).astype(int)
    return [int(i) for i in np.where(x_sol == 1)[0]]


def solve_mclp_greedy(A: np.ndarray, D_km: np.ndarray, w: np.ndarray, K: int, min_sep_km: float = 75.0) -> list[int]:
    """Submodular Greedy MCLP respecting minimum inter-station separation."""
    n = len(w)
    selected: list[int] = []
    covered = np.zeros(n, dtype=bool)
    for _ in range(K):
        best_j = -1
        best_gain = -1.0
        for j in range(n):
            if j in selected:
                continue
            if any(D_km[j, s] < min_sep_km for s in selected):
                continue
            newly_cov = (~covered) & (A[:, j] > 0.5)
            gain = float(np.sum(w[newly_cov]))
            if gain > best_gain:
                best_gain = gain
                best_j = j
        if best_j < 0:
            break
        selected.append(best_j)
        covered |= (A[:, best_j] > 0.5)
    return selected


def eval_coverage(A: np.ndarray, w: np.ndarray, selected: list[int]) -> tuple[float, int]:
    """Return (covered normalized weight %, number of districts covered)."""
    if not selected:
        return 0.0, 0
    cov_mask = np.any(A[:, selected] > 0.5, axis=1)
    pct = round(100.0 * float(np.sum(w[cov_mask])) / float(np.sum(w)), 2)
    return pct, int(np.sum(cov_mask))


def main() -> None:
    V2_DIR.mkdir(parents=True, exist_ok=True)
    print("=== V2 PIPELINE PHASE 2: SPATIAL AI, AOA, CONFORMAL, MILP & CORRIDORS ===")

    gdf = gpd.read_file(GPKG_IN)
    gdf = prepare_exogenous_features(gdf)
    _ = np.load(NPZ_IN, allow_pickle=False)

    mon_mask = gdf["wqi_2024"].notna().to_numpy()
    unmon_mask = ~mon_mask
    assert int(mon_mask.sum()) == 368 and int(unmon_mask.sum()) == 272

    X_all = gdf[EXOG_COLS].to_numpy(dtype=float)
    coords_all = gdf[["proj_x_km", "proj_y_km"]].to_numpy(dtype=float)

    X_mon = X_all[mon_mask]
    coords_mon = coords_all[mon_mask]
    y_mon = gdf.loc[mon_mask, "wqi_2024"].to_numpy(dtype=float)
    X_unmon = X_all[unmon_mask]
    coords_unmon = coords_all[unmon_mask]

    # --- 1. Leak-Free Spatial ML Benchmark ---
    state_groups = gdf.loc[mon_mask, "Census_State_Name"].to_numpy()
    km = KMeans(n_clusters=5, random_state=42, n_init=10)
    spatial_groups = km.fit_predict(coords_mon)

    rows_state, oof_state = run_cv_scheme("State_Grouped_5Fold", state_groups, X_mon, coords_mon, y_mon)
    rows_spat, oof_spat = run_cv_scheme("Spatial_KMeans_5Fold", spatial_groups, X_mon, coords_mon, y_mon)
    cv_df = pd.DataFrame(rows_state + rows_spat)
    cv_df.to_csv(V2_DIR / "ml_cv_benchmark.csv", index=False, encoding="utf-8")

    # Select top generalizing model(s) on Spatial K-Means CV beating Baseline_Train_Mean
    spat_df = cv_df[cv_df["cv_scheme"] == "Spatial_KMeans_5Fold"].set_index("model")
    base_rmse = float(spat_df.loc["Baseline_Train_Mean", "cv_rmse"])
    candidates = [m for m in ["RF_Exogenous", "RFSI_5NN", "GPR_Matern"] if float(spat_df.loc[m, "cv_rmse"]) < base_rmse]
    if not candidates:
        best_model_name = str(spat_df.drop(index=["Baseline_Train_Mean"]).sort_values("cv_rmse").index[0])
        candidates = [best_model_name]

    # Inverse-RMSE weights across beating models
    inv_rmse = {m: 1.0 / float(spat_df.loc[m, "cv_rmse"]) for m in candidates}
    w_sum = sum(inv_rmse.values())
    ens_weights = {m: inv_rmse[m] / w_sum for m in candidates}

    # Fit full models on all 368 monitored districts and predict 272 unmonitored districts
    rf_full = RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1)
    rf_full.fit(X_mon, y_mon)

    rfsi_tr_full = np.hstack([X_mon, build_rfsi_features(coords_mon, y_mon, coords_mon, k=5, is_train=True)])
    rfsi_te_full = np.hstack([X_unmon, build_rfsi_features(coords_mon, y_mon, coords_unmon, k=5, is_train=False)])
    rfsi_full = RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1)
    rfsi_full.fit(rfsi_tr_full, y_mon)

    gpr_scaler = StandardScaler()
    X_mon_s = gpr_scaler.fit_transform(X_mon)
    X_unmon_s = gpr_scaler.transform(X_unmon)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gpr_full = GaussianProcessRegressor(
            kernel=1.0 * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(noise_level=10.0),
            random_state=42,
            normalize_y=True,
        )
        gpr_full.fit(X_mon_s, y_mon)

    unmon_preds_by_model = {
        "RF_Exogenous": rf_full.predict(X_unmon),
        "RFSI_5NN": rfsi_full.predict(rfsi_te_full),
        "GPR_Matern": gpr_full.predict(X_unmon_s),
    }

    pred_unmon = np.zeros(len(X_unmon), dtype=float)
    oof_ens = np.zeros(len(X_mon), dtype=float)
    for m, w_m in ens_weights.items():
        pred_unmon += w_m * unmon_preds_by_model[m]
        oof_ens += w_m * oof_spat[m]
    pred_unmon = np.clip(pred_unmon, 0.0, None)

    # Class B non-compliance probability (WQI > 50)
    y_noncomp = (y_mon > 50.0).astype(int)
    clf = RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1)
    clf.fit(X_mon, y_noncomp)
    prob_noncomp_all = clf.predict_proba(X_all)[:, 1]

    # --- 2. Preferential-Sampling Conformal Intervals, AOA & XAI ---
    prop_scaler = StandardScaler()
    X_all_prop = prop_scaler.fit_transform(X_all)
    prop_lr = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    prop_lr.fit(X_all_prop, mon_mask.astype(int))
    p_mon = prop_lr.predict_proba(X_all_prop)[:, 1]
    density_w = np.clip((1.0 - p_mon) / np.maximum(p_mon, 1e-6), 0.1, 10.0)

    oof_resids = np.abs(y_mon - oof_ens)
    w_mon = density_w[mon_mask]
    w_unmon = density_w[unmon_mask]

    low_90_unmon = np.zeros(len(X_unmon), dtype=float)
    high_90_unmon = np.zeros(len(X_unmon), dtype=float)
    for j in range(len(X_unmon)):
        q90 = weighted_conformal_quantile(oof_resids, w_mon, float(w_unmon[j]), alpha=0.10)
        low_90_unmon[j] = max(0.0, pred_unmon[j] - q90)
        high_90_unmon[j] = pred_unmon[j] + q90

    # Meyer & Pebesma (2021) Area of Applicability (AOA)
    imp = rf_full.feature_importances_
    imp = imp / np.sum(imp)
    aoa_scaler = StandardScaler()
    X_mon_aoa = aoa_scaler.fit_transform(X_mon) * imp
    X_all_aoa = aoa_scaler.transform(X_all) * imp

    d_train_pair = cdist(X_mon_aoa, X_mon_aoa, metric="euclidean")
    d_bar = float(np.mean(d_train_pair[np.triu_indices(len(X_mon_aoa), k=1)]))
    np.fill_diagonal(d_train_pair, np.inf)
    di_train = np.min(d_train_pair, axis=1) / d_bar
    q1_di, q3_di = np.percentile(di_train, [25, 75])
    di_threshold = float(q3_di + 1.5 * (q3_di - q1_di))

    d_all_to_train = cdist(X_all_aoa, X_mon_aoa, metric="euclidean")
    di_all = np.min(d_all_to_train, axis=1) / d_bar

    aoa_tiers = []
    for i in range(len(gdf)):
        if mon_mask[i]:
            aoa_tiers.append("Observed (Monitored)")
        elif di_all[i] <= 0.75 * di_threshold:
            aoa_tiers.append("High Confidence (Inside AOA)")
        elif di_all[i] <= di_threshold:
            aoa_tiers.append("Moderate Confidence (Borderline AOA)")
        else:
            aoa_tiers.append("Caution (Extrapolated Outside AOA)")

    # Interventional local feature contributions (RF_Exogenous median-replacement)
    base_pred_all = rf_full.predict(X_all)
    medians = np.median(X_mon, axis=0)
    contribs = np.zeros_like(X_all)
    for f_idx in range(len(EXOG_COLS)):
        X_pert = X_all.copy()
        X_pert[:, f_idx] = medians[f_idx]
        contribs[:, f_idx] = base_pred_all - rf_full.predict(X_pert)

    top3_drivers = []
    for i in range(len(gdf)):
        order = np.argsort(-np.abs(contribs[i]))[:3]
        parts = []
        for idx in order:
            c_val = contribs[i, idx]
            sign = "+" if c_val >= 0 else ""
            parts.append(f"{FEATURE_LABELS[EXOG_COLS[idx]]} ({sign}{c_val:.1f} WQI)")
        top3_drivers.append("; ".join(parts))

    # Populate district AI columns
    gdf["pred_wqi_2024"] = np.nan
    gdf.loc[unmon_mask, "pred_wqi_2024"] = np.round(pred_unmon, 2)
    gdf["effective_wqi_2024"] = np.round(
        np.where(mon_mask, gdf["wqi_2024"].to_numpy(dtype=float), gdf["pred_wqi_2024"].to_numpy(dtype=float)), 2
    )
    gdf["pred_class_b_noncomp_prob"] = np.round(prob_noncomp_all, 4)
    gdf["propensity_monitored"] = np.round(p_mon, 4)
    gdf["conformal_weight"] = np.round(density_w, 4)
    gdf["pred_low_90"] = np.nan
    gdf["pred_high_90"] = np.nan
    gdf.loc[unmon_mask, "pred_low_90"] = np.round(low_90_unmon, 2)
    gdf.loc[unmon_mask, "pred_high_90"] = np.round(high_90_unmon, 2)
    gdf["aoa_di"] = np.round(di_all, 4)
    gdf["aoa_reliability_tier"] = aoa_tiers
    gdf["top3_risk_drivers"] = top3_drivers

    # --- 3. Multi-Objective CPCB Station Placement Engine (HiGHS MILP vs Greedy vs Naive) ---
    cand = gdf.loc[unmon_mask].reset_index(drop=True)
    D_km = haversine_matrix_km(
        cand["centroid_lat"].to_numpy(dtype=float),
        cand["centroid_lon"].to_numpy(dtype=float),
    )
    A_cov = (D_km <= 120.0).astype(float)
    n_cand = len(cand)
    conflict_pairs = [
        (j, k) for j in range(n_cand) for k in range(j + 1, n_cand) if D_km[j, k] < 75.0
    ]

    pop_cand = cand["census2011_total_pop"].to_numpy(dtype=float)
    w_eff = pop_cand * cand["pred_high_90"].to_numpy(dtype=float)
    mult_conf = np.where(cand["state_lower_confidence"].to_numpy(dtype=bool), 1.5, 1.0)
    mult_aoa = np.where(cand["aoa_reliability_tier"] == "Caution (Extrapolated Outside AOA)", 1.25, 1.0)
    w_eq = w_eff * mult_conf * mult_aoa

    w_eff_norm = w_eff / np.sum(w_eff)
    w_eq_norm = w_eq / np.sum(w_eq)

    pareto_rows = []
    schedules = {}
    budgets = [5, 10, 15, 25, 40, 50]
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]

    for alpha in alphas:
        w_blend = (1.0 - alpha) * w_eff_norm + alpha * w_eq_norm
        naive_order = list(np.argsort(-w_blend))
        for K in budgets:
            sel_milp = solve_mclp_milp(A_cov, conflict_pairs, w_blend, K)
            sel_greedy = solve_mclp_greedy(A_cov, D_km, w_blend, K, min_sep_km=75.0)
            sel_naive = naive_order[:K]

            cov_milp_pct, cnt_milp = eval_coverage(A_cov, w_blend, sel_milp)
            cov_greedy_pct, cnt_greedy = eval_coverage(A_cov, w_blend, sel_greedy)
            cov_naive_pct, cnt_naive = eval_coverage(A_cov, w_blend, sel_naive)

            pareto_rows.append({
                "alpha_equity": alpha,
                "budget_K": K,
                "milp_weighted_coverage_pct": cov_milp_pct,
                "milp_districts_covered": cnt_milp,
                "greedy_weighted_coverage_pct": cov_greedy_pct,
                "greedy_districts_covered": cnt_greedy,
                "naive_weighted_coverage_pct": cov_naive_pct,
                "naive_districts_covered": cnt_naive,
                "milp_gain_over_naive_pct": round(cov_milp_pct - cov_naive_pct, 2),
                "milp_gain_over_greedy_pct": round(cov_milp_pct - cov_greedy_pct, 2),
            })

            key = f"alpha_{alpha:.2f}_K_{K}"
            schedules[key] = {
                "alpha_equity": alpha,
                "budget_K": K,
                "milp_weighted_coverage_pct": cov_milp_pct,
                "selected_districts": [
                    {
                        "State_Code": str(cand.loc[idx, "State_Code"]),
                        "District_Code": str(cand.loc[idx, "District_Code"]),
                        "state_name": str(cand.loc[idx, "Census_State_Name"]),
                        "district_name": str(cand.loc[idx, "Census_District_Name"]),
                        "pred_wqi_2024": float(cand.loc[idx, "pred_wqi_2024"]),
                        "pred_high_90": float(cand.loc[idx, "pred_high_90"]),
                        "aoa_reliability_tier": str(cand.loc[idx, "aoa_reliability_tier"]),
                    }
                    for idx in sel_milp
                ],
            }

    pareto_df = pd.DataFrame(pareto_rows)
    pareto_df.to_csv(V2_DIR / "milp_siting_pareto.csv", index=False, encoding="utf-8")
    (V2_DIR / "milp_siting_schedules.json").write_text(json.dumps(schedules, indent=2), encoding="utf-8")

    # --- 4. NetworkX Spatial Graph Centrality & Pollution Corridors ---
    g_proj = gdf.to_crs(epsg=7755).copy().reset_index(drop=True)
    buf = g_proj[["geometry"]].copy()
    buf["geometry"] = buf.geometry.buffer(100.0)
    pairs = gpd.sjoin(buf, buf, how="inner", predicate="intersects")
    pairs = pairs[pairs.index < pairs["index_right"]]

    G = nx.Graph()
    eff_wqi = gdf["effective_wqi_2024"].to_numpy(dtype=float)
    for i in range(len(gdf)):
        G.add_node(i, wqi=float(eff_wqi[i]))
    for i, j in zip(pairs.index.to_numpy(), pairs["index_right"].to_numpy()):
        w_edge = 0.5 * (eff_wqi[int(i)] + eff_wqi[int(j)])
        G.add_edge(int(i), int(j), weight=float(w_edge), cost=float(1.0 / max(w_edge, 1.0)))

    betw = nx.betweenness_centrality(G, weight="cost", normalized=True)
    pr = nx.pagerank(G, weight="weight")
    gdf["corridor_betweenness"] = [round(float(betw[i]), 6) for i in range(len(gdf))]
    gdf["corridor_pagerank"] = [round(float(pr[i]), 6) for i in range(len(gdf))]
    p90_betw = float(np.percentile(gdf["corridor_betweenness"], 90))
    gdf["is_pollution_corridor_bottleneck"] = (
        (gdf["corridor_betweenness"] >= p90_betw) & (gdf["effective_wqi_2024"] > 75.0)
    )

    # --- 5. Save Final Outputs (CSV, GPKG, JSON only) ---
    gdf.drop(columns=["geometry"]).to_csv(V2_DIR / "districts_ai_scored.csv", index=False, encoding="utf-8")
    gdf.to_file(V2_DIR / "districts_ai_scored.gpkg", driver="GPKG")

    top_corridors = (
        gdf[gdf["is_pollution_corridor_bottleneck"]]
        .sort_values("corridor_betweenness", ascending=False)
        .head(10)[
            ["Census_State_Name", "Census_District_Name", "effective_wqi_2024", "corridor_betweenness", "corridor_pagerank"]
        ]
        .to_dict(orient="records")
    )

    aoa_counts = gdf.loc[unmon_mask, "aoa_reliability_tier"].value_counts().to_dict()
    audit_p2 = {
        "processing_phase": "V2 Pipeline Phase 2 - Spatial AI, Conformal, AOA, MILP & Corridors",
        "processing_date_utc": datetime.now(timezone.utc).isoformat(),
        "exogenous_features_used": EXOG_COLS,
        "cv_benchmark": rows_state + rows_spat,
        "ensemble_models_used": ens_weights,
        "aoa_di_threshold": round(di_threshold, 4),
        "unmonitored_aoa_counts": aoa_counts,
        "milp_pareto_alpha05_summary": pareto_df[pareto_df["alpha_equity"] == 0.5].to_dict(orient="records"),
        "pollution_corridor_bottlenecks_count": int(gdf["is_pollution_corridor_bottleneck"].sum()),
        "top_10_pollution_corridors": top_corridors,
    }
    OUT_AUDIT.write_text(json.dumps(audit_p2, indent=2), encoding="utf-8")

    print("\n--- [1] SPATIAL ML CROSS-VALIDATION BENCHMARK ---")
    print(cv_df.to_string(index=False))
    print("\n--- [2] UNMONITORED AOA RELIABILITY COUNTS (n = 272) ---")
    print(" ", aoa_counts, f"| DI threshold = {di_threshold:.4f}")
    print("\n--- [3] MILP vs GREEDY vs NAIVE COVERAGE (alpha = 0.50) ---")
    print(pareto_df[pareto_df["alpha_equity"] == 0.5].to_string(index=False))
    print(f"\n--- [4] POLLUTION CORRIDOR BOTTLENECKS: {int(gdf['is_pollution_corridor_bottleneck'].sum())} districts ---")
    print(pd.DataFrame(top_corridors).head(5).to_string(index=False))
    print(f"\nSaved all Phase 2 outputs and {OUT_AUDIT}")


if __name__ == "__main__":
    main()
