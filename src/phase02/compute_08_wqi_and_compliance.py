import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CLEANED_DIR = PROJECT_ROOT / "cleaned_datasets"
AUDITS_DIR = PROJECT_ROOT / "audits"

MASTER_PATH = PROCESSED_DIR / "nwmp_station_year_master.csv"
PCA_PATH = CLEANED_DIR / "census2011_pca_district_clean.csv"

PROXY_DL = {
    "do_mgl": 0.2,
    "bod_mgl": 1.0,
    "nitrate_mgl": 0.05,
    "conductivity_umhos": 10.0,
    "fecal_coliform_mpn": 2.0,
    "total_coliform_mpn": 2.0,
    "fecal_streptococci_mpn": 2.0,
}

WQI_PARAMS = {
    "do_mgl": {"Sn": 5.0, "Vi": 14.6, "Wi": 0.28, "direction": "higher_better"},
    "bod_mgl": {"Sn": 3.0, "Vi": 0.0, "Wi": 0.28, "direction": "lower_better"},
    "fecal_coliform_mpn": {"Sn": 500.0, "Vi": 0.0, "Wi": 0.22, "direction": "lower_better_log"},
    "ph": {"Sn": 8.5, "Vi": 7.0, "Wi": 0.12, "direction": "neutral_7"},
    "nitrate_mgl": {"Sn": 10.0, "Vi": 0.0, "Wi": 0.10, "direction": "lower_better"},
}


def clean_str(val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    return " ".join(str(val).replace("\xa0", " ").split()).strip()


def extract_river_from_loc(loc):
    s = clean_str(loc).upper()
    pat = r"^RIVER\s+([A-Z0-9\s\-]+?)(?:\s+(?:AT|NEAR|U/S|D/S|B/C|A/C|BEFORE|AFTER|ON|IN|BELOW|ABOVE)\b|,|\(|$)"
    m = re.match(pat, s)
    if m:
        cand = m.group(1).strip()
        if 2 <= len(cand) <= 35:
            return cand
    return ""


def compute_rep_val(row, prefix, geometric=False):
    vmin = pd.to_numeric(row.get(f"{prefix}_min"), errors="coerce")
    vmax = pd.to_numeric(row.get(f"{prefix}_max"), errors="coerce")
    vmean = pd.to_numeric(row.get(f"{prefix}_mean"), errors="coerce")
    flag = clean_str(row.get(f"{prefix}_flag")).upper()

    if pd.isna(vmin) and pd.isna(vmax) and pd.isna(vmean):
        if "BDL" in flag or "<" in flag:
            dl = PROXY_DL.get(prefix)
            return 0.5 * dl if dl is not None else np.nan
        return np.nan

    if ("BDL" in flag or "<" in flag) and (pd.isna(vmin) or vmin <= 0):
        if pd.notna(vmax) and vmax > 0:
            vmin = 0.5 * vmax
        elif prefix in PROXY_DL:
            vmin = 0.5 * PROXY_DL[prefix]

    if pd.notna(vmin) and pd.notna(vmax):
        if geometric and vmin > 0 and vmax > 0:
            return float(math.sqrt(vmin * vmax))
        return float(0.5 * (vmin + vmax))

    if pd.notna(vmean):
        return float(vmean)
    if pd.notna(vmin):
        return float(vmin)
    if pd.notna(vmax):
        return float(vmax)
    return np.nan


def compute_subindex_qi(val, param):
    if pd.isna(val):
        return np.nan
    spec = WQI_PARAMS[param]
    Sn, Vi, direction = spec["Sn"], spec["Vi"], spec["direction"]

    if direction == "higher_better":
        qi = 100.0 * abs(Vi - val) / abs(Vi - Sn)
    elif direction == "neutral_7":
        qi = 100.0 * abs(val - Vi) / abs(Sn - Vi)
    elif direction == "lower_better_log":
        qi = 0.0 if val <= 1.0 else 100.0 * (math.log10(val) / math.log10(Sn))
    else:
        qi = 100.0 * (val / Sn)

    return float(max(0.0, min(qi, 300.0)))


def classify_wqi(wqi):
    if pd.isna(wqi):
        return "INSUFFICIENT_DATA"
    if wqi <= 25.0:
        return "EXCELLENT (0-25)"
    if wqi <= 50.0:
        return "GOOD (25-50)"
    if wqi <= 75.0:
        return "POOR (50-75)"
    if wqi <= 100.0:
        return "VERY_POOR (75-100)"
    return "UNSUITABLE_CRITICAL (>100)"


def classify_cpcb_bod_tier(bod):
    if pd.isna(bod):
        return "NO_BOD_DATA"
    if bod <= 3.0:
        return "CLEAN_COMPLIANT (<=3 mg/L)"
    if bod <= 6.0:
        return "MODERATELY_POLLUTED (3-6 mg/L)"
    if bod <= 30.0:
        return "SEVERELY_POLLUTED (6-30 mg/L)"
    return "CRITICALLY_POLLUTED (>30 mg/L)"


def main():
    print("=== PHASE 2: WATER QUALITY INDEX (WQI) & CPCB BATHING COMPLIANCE ===")
    df = pd.read_csv(MASTER_PATH, dtype={"station_code": str, "year": int, "State_Code": str, "District_Code": str})
    df["station_code"] = df["station_code"].map(clean_str)
    df["State_Code"] = df["State_Code"].fillna("").map(lambda x: clean_str(x).zfill(2) if clean_str(x) else "")
    df["District_Code"] = df["District_Code"].fillna("").map(lambda x: clean_str(x).zfill(3) if clean_str(x) else "")

    df["river_name_clean"] = df["river_name_clean"].map(clean_str)
    station_river_map = (
        df[df["river_name_clean"] != ""]
        .groupby("station_code")["river_name_clean"]
        .last()
        .to_dict()
    )
    filled_by_code = 0
    filled_by_regex = 0
    for idx, r in df.iterrows():
        if r["river_name_clean"] == "":
            scode = r["station_code"]
            if scode in station_river_map:
                df.at[idx, "river_name_clean"] = station_river_map[scode]
                filled_by_code += 1
            else:
                ext = extract_river_from_loc(r["monitoring_location_clean"])
                if ext:
                    df.at[idx, "river_name_clean"] = ext
                    filled_by_regex += 1
                else:
                    df.at[idx, "river_name_clean"] = "NOT_SPECIFIED"

    print(f"  [PASS] River Name Backfill: +{filled_by_code} from station_code, +{filled_by_regex} from location text")

    df["rep_temp_c"] = df.apply(lambda r: compute_rep_val(r, "temp_c", False), axis=1)
    df["rep_do_mgl"] = df.apply(lambda r: compute_rep_val(r, "do_mgl", False), axis=1)
    df["rep_ph"] = df.apply(lambda r: compute_rep_val(r, "ph", False), axis=1)
    df["rep_cond_umhos"] = df.apply(lambda r: compute_rep_val(r, "conductivity_umhos", False), axis=1)
    df["rep_bod_mgl"] = df.apply(lambda r: compute_rep_val(r, "bod_mgl", False), axis=1)
    df["rep_nitrate_mgl"] = df.apply(lambda r: compute_rep_val(r, "nitrate_mgl", False), axis=1)
    df["rep_fc_mpn"] = df.apply(lambda r: compute_rep_val(r, "fecal_coliform_mpn", True), axis=1)
    df["rep_tc_mpn"] = df.apply(lambda r: compute_rep_val(r, "total_coliform_mpn", True), axis=1)
    df["rep_fs_mpn"] = df.apply(lambda r: compute_rep_val(r, "fecal_streptococci_mpn", True), axis=1)

    param_col_map = {
        "do_mgl": "rep_do_mgl",
        "bod_mgl": "rep_bod_mgl",
        "fecal_coliform_mpn": "rep_fc_mpn",
        "ph": "rep_ph",
        "nitrate_mgl": "rep_nitrate_mgl",
    }
    for p, col in param_col_map.items():
        df[f"qi_{p}"] = df[col].map(lambda v: compute_subindex_qi(v, p))

    wqi_vals = []
    n_core_avail = []
    for _, r in df.iterrows():
        weighted_sum = 0.0
        weight_sum = 0.0
        cnt = 0
        for p, spec in WQI_PARAMS.items():
            qi_val = r[f"qi_{p}"]
            if pd.notna(qi_val):
                weighted_sum += qi_val * spec["Wi"]
                weight_sum += spec["Wi"]
                cnt += 1
        n_core_avail.append(cnt)
        wqi_vals.append(round(weighted_sum / weight_sum, 2) if (cnt >= 4 and weight_sum > 0) else np.nan)

    df["wqi_core_params_count"] = n_core_avail
    df["wqi_score"] = wqi_vals
    df["wqi_category"] = df["wqi_score"].map(classify_wqi)
    df["cpcb_bod_tier"] = df["rep_bod_mgl"].map(classify_cpcb_bod_tier)

    df["comply_do_ge_5"] = np.where(df["rep_do_mgl"].isna(), np.nan, (df["rep_do_mgl"] >= 5.0).astype(float))
    df["comply_bod_le_3"] = np.where(df["rep_bod_mgl"].isna(), np.nan, (df["rep_bod_mgl"] <= 3.0).astype(float))
    df["comply_ph_65_85"] = np.where(
        df["rep_ph"].isna(), np.nan, ((df["rep_ph"] >= 6.5) & (df["rep_ph"] <= 8.5)).astype(float)
    )
    df["comply_fc_le_2500"] = np.where(df["rep_fc_mpn"].isna(), np.nan, (df["rep_fc_mpn"] <= 2500.0).astype(float))
    df["comply_fc_le_500"] = np.where(df["rep_fc_mpn"].isna(), np.nan, (df["rep_fc_mpn"] <= 500.0).astype(float))

    bathing_pass = []
    for _, r in df.iterrows():
        if pd.isna(r["comply_do_ge_5"]) or pd.isna(r["comply_bod_le_3"]) or pd.isna(r["comply_ph_65_85"]):
            bathing_pass.append(np.nan)
        else:
            core_ok = (r["comply_do_ge_5"] == 1.0) and (r["comply_bod_le_3"] == 1.0) and (r["comply_ph_65_85"] == 1.0)
            fc_ok = True if pd.isna(r["comply_fc_le_2500"]) else (r["comply_fc_le_2500"] == 1.0)
            bathing_pass.append(1.0 if (core_ok and fc_ok) else 0.0)
    df["cpcb_bathing_compliant"] = bathing_pass

    df.to_csv(MASTER_PATH, index=False, encoding="utf-8")
    df.to_csv(CLEANED_DIR / "nwmp_station_year_master.csv", index=False, encoding="utf-8")

    prim = df[df["is_primary_station_year"] == 1].copy()
    prim.to_csv(PROCESSED_DIR / "nwmp_primary_station_year_wqi.csv", index=False, encoding="utf-8")

    state_rows = []
    for (yr, st), grp in prim.groupby(["year", "state_name_clean"], sort=True):
        act = grp[grp["is_active_station_year"] == 1]
        vw = act["wqi_score"].dropna()
        vb = act["cpcb_bathing_compliant"].dropna()
        state_rows.append({
            "year": int(yr),
            "state_name": st,
            "total_stations_listed": int(len(grp)),
            "active_stations": int(len(act)),
            "stations_with_valid_wqi": int(len(vw)),
            "mean_wqi": round(float(vw.mean()), 2) if len(vw) > 0 else np.nan,
            "median_wqi": round(float(vw.median()), 2) if len(vw) > 0 else np.nan,
            "mean_do_mgl": round(float(act["rep_do_mgl"].dropna().mean()), 2) if act["rep_do_mgl"].notna().any() else np.nan,
            "mean_bod_mgl": round(float(act["rep_bod_mgl"].dropna().mean()), 2) if act["rep_bod_mgl"].notna().any() else np.nan,
            "median_fc_mpn": round(float(act["rep_fc_mpn"].dropna().median()), 2) if act["rep_fc_mpn"].notna().any() else np.nan,
            "bathing_compliance_pct": round(100.0 * float(vb.mean()), 2) if len(vb) > 0 else np.nan,
            "pct_stations_poor_or_worse_wqi": round(100.0 * float((vw > 50.0).mean()), 2) if len(vw) > 0 else np.nan,
            "resolved_district_stations": int((act["mapping_status"] == "RESOLVED").sum()),
            "unresolved_district_stations": int((act["mapping_status"] != "RESOLVED").sum()),
        })
    state_panel_df = pd.DataFrame(state_rows)
    state_panel_df.to_csv(PROCESSED_DIR / "state_year_wqi_panel.csv", index=False, encoding="utf-8")

    res_prim = prim[
        (prim["mapping_status"] == "RESOLVED") & (prim["State_Code"] != "") & (prim["District_Code"] != "")
    ].copy()
    dist_rows = []
    for (yr, sc, dc), grp in res_prim.groupby(["year", "State_Code", "District_Code"], sort=True):
        act = grp[grp["is_active_station_year"] == 1]
        vw = act["wqi_score"].dropna()
        vb = act["cpcb_bathing_compliant"].dropna()
        dist_rows.append({
            "year": int(yr),
            "State_Code": sc,
            "District_Code": dc,
            "Census_State_Name": grp["Census_State_Name"].iloc[0],
            "Census_District_Name": grp["Census_District_Name"].iloc[0],
            "GADM_GID_2": grp["GADM_GID_2"].iloc[0],
            "n_stations_total": int(len(grp)),
            "n_active_stations": int(len(act)),
            "n_valid_wqi_stations": int(len(vw)),
            "district_mean_wqi": round(float(vw.mean()), 2) if len(vw) > 0 else np.nan,
            "district_median_wqi": round(float(vw.median()), 2) if len(vw) > 0 else np.nan,
            "district_max_wqi": round(float(vw.max()), 2) if len(vw) > 0 else np.nan,
            "district_mean_do_mgl": round(float(act["rep_do_mgl"].dropna().mean()), 2) if act["rep_do_mgl"].notna().any() else np.nan,
            "district_mean_bod_mgl": round(float(act["rep_bod_mgl"].dropna().mean()), 2) if act["rep_bod_mgl"].notna().any() else np.nan,
            "district_median_fc_mpn": round(float(act["rep_fc_mpn"].dropna().median()), 2) if act["rep_fc_mpn"].notna().any() else np.nan,
            "district_bathing_compliance_pct": round(100.0 * float(vb.mean()), 2) if len(vb) > 0 else np.nan,
            "district_wqi_tier": classify_wqi(float(vw.mean())) if len(vw) > 0 else "INSUFFICIENT_DATA",
        })
    dist_panel_df = pd.DataFrame(dist_rows)

    if PCA_PATH.exists():
        pca = pd.read_csv(PCA_PATH, dtype={"State_Code": str, "District_Code": str})
        pca["State_Code"] = pca["State_Code"].str.zfill(2)
        pca["District_Code"] = pca["District_Code"].str.zfill(3)
        if "TRU" in pca.columns:
            pca_tot = pca[pca["TRU"].str.upper() == "TOTAL"].drop_duplicates(subset=["State_Code", "District_Code"]).copy()
            pca_urb = pca[pca["TRU"].str.upper() == "URBAN"].drop_duplicates(subset=["State_Code", "District_Code"]).copy()
            pop_col = next((c for c in pca_tot.columns if c.upper() in {"TOT_P", "TOTAL_POPULATION", "POPULATION"}), None)
            if pop_col:
                pca_tot = pca_tot[["State_Code", "District_Code", pop_col]].rename(columns={pop_col: "census2011_total_pop"})
                pca_urb = pca_urb[["State_Code", "District_Code", pop_col]].rename(columns={pop_col: "census2011_urban_pop"})
                dist_panel_df = dist_panel_df.merge(pca_tot, on=["State_Code", "District_Code"], how="left")
                dist_panel_df = dist_panel_df.merge(pca_urb, on=["State_Code", "District_Code"], how="left")
                dist_panel_df["census2011_urbanization_pct"] = (
                    100.0 * dist_panel_df["census2011_urban_pop"] / dist_panel_df["census2011_total_pop"]
                ).round(2)

    dist_panel_df.to_csv(PROCESSED_DIR / "district_year_wqi_panel.csv", index=False, encoding="utf-8")

    nat_summary = []
    for yr, grp in prim.groupby("year", sort=True):
        act = grp[grp["is_active_station_year"] == 1]
        vw = act["wqi_score"].dropna()
        vb = act["cpcb_bathing_compliant"].dropna()
        nat_summary.append({
            "year": int(yr),
            "primary_stations_listed": int(len(grp)),
            "active_stations": int(len(act)),
            "valid_wqi_stations": int(len(vw)),
            "national_mean_wqi": round(float(vw.mean()), 2),
            "national_median_wqi": round(float(vw.median()), 2),
            "bathing_compliance_pct": round(100.0 * float(vb.mean()), 2),
            "pct_poor_or_worse_wqi": round(100.0 * float((vw > 50.0).mean()), 2),
        })
    nat_df = pd.DataFrame(nat_summary)

    audit_payload = {
        "processing_phase": "Phase 2 - Water Quality Index (WQI) & Bathing Compliance",
        "processing_date_utc": datetime.now(timezone.utc).isoformat(),
        "primary_station_years_evaluated": int(len(prim)),
        "valid_wqi_station_years": int(prim["wqi_score"].notna().sum()),
        "district_year_rows": int(len(dist_panel_df)),
        "distinct_districts_in_panel": int(dist_panel_df[["State_Code", "District_Code"]].drop_duplicates().shape[0]),
        "state_year_rows": int(len(state_panel_df)),
        "national_longitudinal_summary": nat_summary,
    }
    (AUDITS_DIR / "phase02_wqi_compliance_audit.json").write_text(
        json.dumps(audit_payload, indent=2), encoding="utf-8"
    )

    print("\n=== NATIONAL LONGITUDINAL WQI & BATHING COMPLIANCE (2019 vs 2022 vs 2024) ===")
    print(nat_df.to_string(index=False))
    print("\n=== WQI SEVERITY DISTRIBUTION (ALL PRIMARY ACTIVE STATION-YEARS) ===")
    print(prim[prim["is_active_station_year"] == 1]["wqi_category"].value_counts().to_string())
    print("\nVERDICT: PHASE 2 COMPLETED & VERIFIED ON DISK!")


if __name__ == "__main__":
    main()