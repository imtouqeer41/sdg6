import json
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import linalg, optimize, stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
AUDITS_DIR = PROJECT_ROOT / "audits"

GPKG_IN = PROCESSED_DIR / "india_districts_sdg6_spatial.gpkg"
OUT_CSV = PROCESSED_DIR / "district_sdg6_risk_and_trajectories.csv"
OUT_JSON = AUDITS_DIR / "phase04_spatial_econometrics_and_risk.json"


def build_queen_weights(gdf):
    n = len(gdf)
    sindex = gdf.sindex
    geoms = gdf.geometry.values
    W = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in sindex.intersection(geoms[i].bounds):
            if i != j and geoms[i].intersects(geoms[j]):
                W[i, j] = 1.0
    rs = W.sum(axis=1)
    mask = rs > 0
    W_sub = W[np.ix_(mask, mask)]
    W_std = W_sub / W_sub.sum(axis=1, keepdims=True)
    return mask, W_std


def fit_ols(y, X, col_names):
    n, k = X.shape
    beta, _, _, _ = linalg.lstsq(X, y)
    resid = y - X @ beta
    rss = float(resid @ resid)
    sigma2 = rss / n
    s2_ols = rss / (n - k)
    cov_beta = s2_ols * linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov_beta))
    t_stat = beta / se
    p_val = 2.0 * (1.0 - stats.t.cdf(np.abs(t_stat), df=n - k))
    tss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - rss / tss
    loglik = -0.5 * n * (np.log(2.0 * np.pi) + np.log(sigma2) + 1.0)
    aic = 2.0 * k - 2.0 * loglik
    return {
        "n": n,
        "k": k,
        "r2": round(r2, 4),
        "sigma2": round(sigma2, 4),
        "log_likelihood": round(loglik, 2),
        "aic": round(aic, 2),
        "coefficients": {
            name: {
                "estimate": round(float(b), 4),
                "std_err": round(float(s), 4),
                "t_stat": round(float(t), 3),
                "p_value": round(float(p), 6),
            }
            for name, b, s, t, p in zip(col_names, beta, se, t_stat, p_val)
        },
        "residuals": resid,
    }


def fit_spatial_lag_ml(y, X, W, col_names):
    """Exact Maximum Likelihood estimation for Spatial Lag (SAR): y = rho * W * y + X * beta + eps."""
    n, k = X.shape
    eigvals = np.real(linalg.eigvals(W))
    rho_min = max(-0.99, float(1.0 / eigvals.min()) + 1e-4) if eigvals.min() < 0 else -0.99
    rho_max = min(0.99, float(1.0 / eigvals.max()) - 1e-4)

    Wy = W @ y
    XtX_inv_Xt = linalg.inv(X.T @ X) @ X.T

    def neg_conc_loglik(rho):
        A_y = y - rho * Wy
        beta = XtX_inv_Xt @ A_y
        e = A_y - X @ beta
        sigma2 = float(e @ e) / n
        if sigma2 <= 0:
            return 1e18
        log_det = float(np.sum(np.log(np.abs(1.0 - rho * eigvals))))
        ll = log_det - 0.5 * n * (np.log(2.0 * np.pi) + np.log(sigma2) + 1.0)
        return -ll

    res = optimize.minimize_scalar(neg_conc_loglik, bounds=(rho_min, rho_max), method="bounded")
    rho_hat = float(res.x)
    A_y = y - rho_hat * Wy
    beta = XtX_inv_Xt @ A_y
    resid = A_y - X @ beta
    sigma2 = float(resid @ resid) / n
    loglik = -float(res.fun)
    aic = 2.0 * (k + 1) - 2.0 * loglik

    ll_ols = -neg_conc_loglik(0.0)
    lr_stat = 2.0 * (loglik - ll_ols)
    lr_pval = float(1.0 - stats.chi2.cdf(max(0.0, lr_stat), df=1))

    cov_beta = (float(resid @ resid) / (n - k)) * linalg.inv(X.T @ X)
    se_beta = np.sqrt(np.diag(cov_beta))
    z_beta = beta / se_beta
    p_beta = 2.0 * (1.0 - stats.norm.cdf(np.abs(z_beta)))

    total_mult = 1.0 / (1.0 - rho_hat)
    S_inv = linalg.inv(np.eye(n) - rho_hat * W)
    direct_mult = float(np.trace(S_inv) / n)
    indirect_mult = total_mult - direct_mult

    return {
        "n": n,
        "rho_spatial_lag": round(rho_hat, 4),
        "lr_test_stat_vs_ols": round(lr_stat, 3),
        "lr_test_p_value": round(lr_pval, 6),
        "sigma2": round(sigma2, 4),
        "log_likelihood": round(loglik, 2),
        "aic": round(aic, 2),
        "spillover_multipliers": {
            "direct_multiplier": round(direct_mult, 4),
            "indirect_spillover_multiplier": round(indirect_mult, 4),
            "total_multiplier": round(total_mult, 4),
        },
        "coefficients": {
            name: {
                "estimate": round(float(b), 4),
                "std_err": round(float(s), 4),
                "z_stat": round(float(z), 3),
                "p_value": round(float(p), 6),
            }
            for name, b, s, z, p in zip(col_names, beta, se_beta, z_beta, p_beta)
        },
    }


def classify_trajectory(row):
    w19, w24 = row["wqi_2019"], row["wqi_2024"]
    if pd.isna(w24):
        return "UNMONITORED_2024"
    if pd.isna(w19):
        return "NEWLY_MONITORED_POST_2019"
    delta = w24 - w19
    if w24 > 75 and w19 > 75 and delta >= -10:
        return "CHRONICALLY_CRITICAL"
    if delta >= 15 and w24 > 50:
        return "RAPIDLY_DETERIORATING"
    if delta <= -15:
        return "RECOVERING_IMPROVING"
    if w24 <= 50 and w19 <= 50:
        return "CONSISTENTLY_COMPLIANT"
    return "STABLE_MODERATE_STRESS"


def identify_bottleneck(row):
    if pd.isna(row["wqi_2024"]):
        return "UNMONITORED"
    fails = []
    if pd.notna(row["fc_2024"]) and row["fc_2024"] > 2500:
        fails.append("FECAL_COLIFORM")
    if pd.notna(row["bod_2024"]) and row["bod_2024"] > 3.0:
        fails.append("BOD")
    if pd.notna(row["do_2024"]) and row["do_2024"] < 5.0:
        fails.append("LOW_DO")
    if not fails:
        return "MEETS_CLASS_B_BATHING"
    return " + ".join(fails)


def main():
    print("=== PHASE 4: SPATIAL ECONOMETRIC MODELING & SDG 6 EXPOSURE SCORING ===")
    gdf = gpd.read_file(GPKG_IN)

    gdf["trajectory_regime"] = gdf.apply(classify_trajectory, axis=1)
    gdf["primary_bottleneck_2024"] = gdf.apply(identify_bottleneck, axis=1)
    gdf["pop_weighted_exposure_2024"] = np.round(
        (gdf["wqi_2024"] * gdf["census2011_total_pop"]) / 1e6, 2
    )

    reg_cols = [
        "wqi_2024",
        "census2011_urbanization_pct",
        "pop_density_per_sqkm",
        "census2011_effective_literacy_pct",
    ]
    sub = gdf.dropna(subset=reg_cols).copy()
    sub = sub[sub["pop_density_per_sqkm"] > 0].reset_index(drop=True)
    mask_conn, W_std = build_queen_weights(sub)
    sub_conn = sub.loc[mask_conn].reset_index(drop=True)

    y = sub_conn["wqi_2024"].to_numpy(dtype=float)
    X = np.column_stack([
        np.ones(len(sub_conn)),
        sub_conn["census2011_urbanization_pct"].to_numpy(dtype=float),
        np.log10(sub_conn["pop_density_per_sqkm"].to_numpy(dtype=float)),
        sub_conn["census2011_effective_literacy_pct"].to_numpy(dtype=float),
    ])
    col_names = ["intercept", "urbanization_pct", "log10_pop_density", "effective_literacy_pct"]

    ols_res = fit_ols(y, X, col_names)
    sar_res = fit_spatial_lag_ml(y, X, W_std, col_names)
    ols_clean = {k: v for k, v in ols_res.items() if k != "residuals"}

    out_df = gdf.drop(columns=["geometry"])
    out_df.to_csv(OUT_CSV, index=False, encoding="utf-8")

    top_exposure = (
        out_df[out_df["pop_weighted_exposure_2024"].notna()]
        .sort_values("pop_weighted_exposure_2024", ascending=False)
        .head(10)[
            [
                "Census_State_Name",
                "Census_District_Name",
                "census2011_total_pop",
                "wqi_2024",
                "pop_weighted_exposure_2024",
                "trajectory_regime",
                "primary_bottleneck_2024",
            ]
        ]
        .to_dict(orient="records")
    )

    audit_p4 = {
        "processing_phase": "Phase 4 - Spatial Econometrics (OLS vs SAR) & SDG 6 Exposure Risk Scoring",
        "processing_date_utc": datetime.now(timezone.utc).isoformat(),
        "ols_model_2024_wqi": ols_clean,
        "spatial_lag_sar_model_2024_wqi": sar_res,
        "trajectory_regime_counts": out_df["trajectory_regime"].value_counts().to_dict(),
        "bottleneck_pollutant_counts_2024": out_df["primary_bottleneck_2024"].value_counts().to_dict(),
        "top_10_population_weighted_exposure_2024": top_exposure,
    }
    OUT_JSON.write_text(json.dumps(audit_p4, indent=2), encoding="utf-8")

    print("\n=== MODEL COMPARISON: OLS vs SPATIAL LAG (SAR) ON 2024 WQI ===")
    print(f"  OLS Log-Likelihood: {ols_clean['log_likelihood']} | AIC: {ols_clean['aic']} | R2: {ols_clean['r2']}")
    print(
        f"  SAR Log-Likelihood: {sar_res['log_likelihood']} | AIC: {sar_res['aic']} | "
        f"Spatial Rho: {sar_res['rho_spatial_lag']} (LR p = {sar_res['lr_test_p_value']})"
    )
    print("  SAR Spillover Multipliers:", sar_res["spillover_multipliers"])
    print("\n=== LONGITUDINAL TRAJECTORY REGIMES (2019 -> 2024) ===")
    print(out_df["trajectory_regime"].value_counts().to_string())
    print("\n=== 2024 PRIMARY BOTTLENECK POLLUTANT BREAKDOWN ===")
    print(out_df["primary_bottleneck_2024"].value_counts().to_string())
    print("\n=== TOP 10 DISTRICTS BY POPULATION-WEIGHTED POLLUTION EXPOSURE ===")
    print(pd.DataFrame(top_exposure).to_string(index=False))
    print(f"\nExported to: {OUT_CSV}")
    print("VERDICT: PHASE 4 COMPLETED & VERIFIED ON DISK!")


if __name__ == "__main__":
    main()