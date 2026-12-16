"""
V2 Pipeline Phase 3: Farmer Irrigation Suitability (FAO-29 / Class E),
Public Health & Bathing Safety (CPCB Class B), Multilingual Decision
Intelligence (English, Kannada, Hindi), and SPCB Authority Registry.

Reads from:
  - outputs/v2_pipeline/districts_ai_scored.gpkg
  - outputs/v2_pipeline/stations_archetyped_2024.csv

Writes exclusively to:
  - outputs/v2_pipeline/
  - audits/v2_phase3_audit.json
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
V2_DIR = PROJECT_ROOT / "outputs" / "v2_pipeline"
AUDITS_DIR = PROJECT_ROOT / "audits"

GPKG_IN = V2_DIR / "districts_ai_scored.gpkg"
STATIONS_IN = V2_DIR / "stations_archetyped_2024.csv"
OUT_AUDIT = AUDITS_DIR / "v2_phase3_audit.json"

# Official SPCB / PCC Registry covering all 36 Indian States & UTs
SPCB_REGISTRY: dict[str, tuple[str, str]] = {
    "ANDAMAN & NICOBAR ISLANDS": ("ANPCC", "Andaman & Nicobar Islands Pollution Control Committee"),
    "ANDHRA PRADESH": ("APPCB", "Andhra Pradesh Pollution Control Board"),
    "ARUNACHAL PRADESH": ("APSPCB", "Arunachal Pradesh State Pollution Control Board"),
    "ASSAM": ("PCBA", "Pollution Control Board, Assam"),
    "BIHAR": ("BSPCB", "Bihar State Pollution Control Board"),
    "CHANDIGARH": ("CPCC", "Chandigarh Pollution Control Committee"),
    "CHHATTISGARH": ("CECB", "Chhattisgarh Environment Conservation Board"),
    "DADRA & NAGAR HAVELI": ("PCC-DNHDD", "Pollution Control Committee, DNH & Daman & Diu"),
    "DAMAN & DIU": ("PCC-DNHDD", "Pollution Control Committee, DNH & Daman & Diu"),
    "GOA": ("GSPCB", "Goa State Pollution Control Board"),
    "GUJARAT": ("GPCB", "Gujarat Pollution Control Board"),
    "HARYANA": ("HSPCB", "Haryana State Pollution Control Board"),
    "HIMACHAL PRADESH": ("HPSPCB", "Himachal Pradesh State Pollution Control Board"),
    "JAMMU & KASHMIR": ("J&KPCC", "Jammu & Kashmir Pollution Control Committee"),
    "JHARKHAND": ("JSPCB", "Jharkhand State Pollution Control Board"),
    "KARNATAKA": ("KSPCB", "Karnataka State Pollution Control Board"),
    "KERALA": ("KSPCB-KL", "Kerala State Pollution Control Board"),
    "LADAKH": ("LPCC", "Ladakh Pollution Control Committee"),
    "LAKSHADWEEP": ("LPCC-UT", "Lakshadweep Pollution Control Committee"),
    "MADHYA PRADESH": ("MPPCB", "Madhya Pradesh Pollution Control Board"),
    "MAHARASHTRA": ("MPCB", "Maharashtra Pollution Control Board"),
    "MANIPUR": ("MPCB-MN", "Manipur Pollution Control Board"),
    "MEGHALAYA": ("MSPCB", "Meghalaya State Pollution Control Board"),
    "MIZORAM": ("MPCB-MZ", "Mizoram Pollution Control Board"),
    "NAGALAND": ("NPCB", "Nagaland Pollution Control Board"),
    "NCT OF DELHI": ("DPCC", "Delhi Pollution Control Committee"),
    "ODISHA": ("OSPCB", "State Pollution Control Board, Odisha"),
    "PUDUCHERRY": ("PPCC", "Puducherry Pollution Control Committee"),
    "PUNJAB": ("PPCB", "Punjab Pollution Control Board"),
    "RAJASTHAN": ("RSPCB", "Rajasthan State Pollution Control Board"),
    "SIKKIM": ("SPCB-SK", "Sikkim State Pollution Control Board"),
    "TAMIL NADU": ("TNPCB", "Tamil Nadu Pollution Control Board"),
    "TELANGANA": ("TSPCB", "Telangana State Pollution Control Board"),
    "TRIPURA": ("TSPCB-TR", "Tripura State Pollution Control Board"),
    "UTTAR PRADESH": ("UPPCB", "Uttar Pradesh Pollution Control Board"),
    "UTTARAKHAND": ("UKPCB", "Uttarakhand Pollution Control Board"),
    "WEST BENGAL": ("WBPCB", "West Bengal Pollution Control Board"),
}


def haversine_km(lat1: float, lon1: float, lats2: np.ndarray, lons2: np.ndarray) -> np.ndarray:
    """Compute Haversine distance (km) from one point to an array of points."""
    r1 = np.radians(lat1)
    l1 = np.radians(lon1)
    r2 = np.radians(lats2)
    l2 = np.radians(lons2)
    dlat = r2 - r1
    dlon = l2 - l1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(r1) * np.cos(r2) * np.sin(dlon / 2.0) ** 2
    return 6371.0088 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def attach_station_coordinates(st: pd.DataFrame, gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    """Assign district centroid + deterministic radial jitter to stations (matching Phase 5)."""
    st = st.copy()
    st["State_Code"] = st["State_Code"].astype(str).str.strip().str.zfill(2)
    st["District_Code"] = st["District_Code"].astype(str).str.strip().str.zfill(3)
    st["station_code"] = st["station_code"].astype(str).str.strip()

    cent_df = gdf[["State_Code", "District_Code", "centroid_lat", "centroid_lon"]].drop_duplicates(
        ["State_Code", "District_Code"]
    )
    st = st.merge(cent_df, on=["State_Code", "District_Code"], how="left")
    st = st.sort_values(["State_Code", "District_Code", "station_code"]).reset_index(drop=True)

    grp_idx = st.groupby(["State_Code", "District_Code"]).cumcount().to_numpy()
    grp_cnt = st.groupby(["State_Code", "District_Code"])["station_code"].transform("count").to_numpy()
    angles = 2.0 * np.pi * grp_idx / np.maximum(grp_cnt, 1)
    radii = np.where(grp_cnt > 1, 0.035 + 0.008 * (grp_idx // 8), 0.0)
    st["lat"] = np.round(st["centroid_lat"].astype(float) + radii * np.sin(angles), 4)
    st["lon"] = np.round(st["centroid_lon"].astype(float) + radii * np.cos(angles), 4)
    return st


def classify_irrigation(ec: float, ph: float) -> tuple[str, str]:
    """Classify district irrigation suitability using FAO-29 / CPCB Class E thresholds."""
    if ec > 2250.0 or ph < 6.0 or ph > 8.5:
        return (
            "High Salinity / Chemical Hazard - Unsuitable for Direct Irrigation",
            "Avoid direct surface irrigation; apply gypsum, organic manure, and pre-sowing soil leaching, or blend with canal/rainwater.",
        )
    if ec >= 750.0:
        return (
            "Moderate Salinity - Salt-Tolerant Crops Only",
            "Grow salt-tolerant crops such as Ragi, Cotton, Sorghum, or Barley; prefer drip or furrow irrigation to prevent salt buildup.",
        )
    return (
        "Suitable for All Crops",
        "Safe for Rice, Wheat, Sugarcane, Vegetables, Pulses, and Maize under standard irrigation practices.",
    )


def classify_health(row: pd.Series) -> tuple[str, str]:
    """Classify public health & bathing safety (CPCB Class B)."""
    is_mon = pd.notna(row["wqi_2024"])
    wqi = float(row["effective_wqi_2024"])
    breaches: list[str] = []

    if is_mon:
        if pd.notna(row["do_2024"]) and float(row["do_2024"]) < 5.0:
            breaches.append("Low DO (<5.0 mg/L)")
        if pd.notna(row["bod_2024"]) and float(row["bod_2024"]) > 3.0:
            breaches.append("High BOD (>3.0 mg/L)")
        if pd.notna(row["fc_2024"]) and float(row["fc_2024"]) > 2500.0:
            breaches.append("High Faecal Coliform (>2500 MPN)")
        if pd.notna(row["ph_2024"]) and (float(row["ph_2024"]) < 6.5 or float(row["ph_2024"]) > 8.5):
            breaches.append("pH Out of Range (6.5-8.5)")
    else:
        if wqi > 50.0 or float(row["pred_class_b_noncomp_prob"]) >= 0.5:
            breaches.append("Predicted Class B Non-Compliance (Unmonitored - Field Test Needed)")

    breach_str = ", ".join(breaches) if breaches else "None"

    if wqi > 120.0:
        return "Critical Pollution Hazard", breach_str
    if wqi > 80.0 or len(breaches) >= 2:
        return "High Health Risk - Avoid Direct Contact", breach_str
    if wqi > 50.0 or len(breaches) == 1:
        return "Moderate Caution", breach_str
    return "Low Risk (Bathing Compliant)", breach_str


def build_multilingual_texts(row: pd.Series) -> dict[str, str]:
    """Generate clean English, Kannada, and Hindi decision intelligence strings."""
    dist = str(row["Census_District_Name"])
    state = str(row["Census_State_Name"]).title()
    is_mon = pd.notna(row["wqi_2024"])
    wqi = float(row["effective_wqi_2024"])
    ec_val = float(row["irrigation_ec_ref"])
    ph_val = float(row["irrigation_ph_ref"])
    irr_tier = str(row["irrigation_suitability_tier"])
    health_tier = str(row["health_risk_tier"])
    breaches = str(row["breached_parameters"])
    aoa_tier = str(row["aoa_reliability_tier"])
    spcb_acr = str(row["spcb_acronym"])
    arch = str(row["dominant_pollution_archetype"])
    drivers = str(row["top3_risk_drivers"])
    near_name = str(row["nearest_station_name"])
    near_km = float(row["nearest_station_distance_km"])

    # 1. Water Summary
    if is_mon:
        n_st = int(row["active_stations_2024_v2"]) if pd.notna(row["active_stations_2024_v2"]) else 1
        ws_en = (
            f"In {dist} ({state}), measured 2024 CPCB laboratory data across {n_st} active station(s) "
            f"shows an average Water Quality Index (WQI) of {wqi:.1f}."
        )
        ws_kn = (
            f"{dist} ({state}) ಜಿಲ್ಲೆಯಲ್ಲಿ {n_st} ಸಕ್ರಿಯ CPCB ಪ್ರಯೋಗಾಲಯ ಕೇಂದ್ರಗಳ 2024ರ ಅಳತೆಯಂತೆ "
            f"ಸರಾಸರಿ ನೀರಿನ ಗುಣಮಟ್ಟ ಸೂಚ್ಯಂಕ (WQI) {wqi:.1f} ಆಗಿದೆ."
        )
        ws_hi = (
            f"{dist} ({state}) जिले में {n_st} सक्रिय CPCB प्रयोगशाला केंद्रों के 2024 के मापन के अनुसार "
            f"औसत जल गुणवत्ता सूचकांक (WQI) {wqi:.1f} है।"
        )
    else:
        low90 = float(row["pred_low_90"])
        high90 = float(row["pred_high_90"])
        ws_en = (
            f"{dist} ({state}) currently has no active CPCB station. Spatial AI estimates a 2024 WQI of "
            f"{wqi:.1f} (90% interval: {low90:.1f} to {high90:.1f}; reliability: {aoa_tier})."
        )
        ws_kn = (
            f"{dist} ({state}) ಜಿಲ್ಲೆಯಲ್ಲಿ ಪ್ರಸ್ತುತ ಸಕ್ರಿಯ CPCB ಕೇಂದ್ರವಿಲ್ಲ. ಸ್ಪೇಷಿಯಲ್ AI ಅಂದಾಜಿನಂತೆ 2024ರ WQI "
            f"{wqi:.1f} ಆಗಿದೆ (90% ವ್ಯಾಪ್ತಿ: {low90:.1f} ರಿಂದ {high90:.1f}; ವಿಶ್ವಾಸಾರ್ಹತೆ: {aoa_tier})."
        )
        ws_hi = (
            f"{dist} ({state}) जिले में वर्तमान में कोई सक्रिय CPCB केंद्र नहीं है। स्पेशल AI अनुमान के अनुसार 2024 का WQI "
            f"{wqi:.1f} है (90% सीमा: {low90:.1f} से {high90:.1f}; विश्वसनीयता: {aoa_tier})।"
        )

    # 2. Farmer Advice
    if irr_tier.startswith("Suitable"):
        fa_en = (
            f"Irrigation status: Suitable for all crops (EC {ec_val:.0f} umhos/cm, pH {ph_val:.2f}). "
            f"Safe for Rice, Wheat, Sugarcane, Vegetables, and Pulses."
        )
        fa_kn = (
            f"ಕೃಷಿ ನೀರಾವರಿ ಸ್ಥಿತಿ: ಎಲ್ಲಾ ಬೆಳೆಗಳಿಗೆ ಸೂಕ್ತವಾಗಿದೆ (EC {ec_val:.0f}, pH {ph_val:.2f}). "
            f"ಭತ್ತ, ಗೋಧಿ, ಕಬ್ಬು, ತರಕಾರಿ ಮತ್ತು ಬೇಳೆಕಾಳುಗಳಿಗೆ ಸುರಕ್ಷಿತವಾಗಿದೆ."
        )
        fa_hi = (
            f"सिंचाई स्थिति: सभी फसलों के लिए उपयुक्त (EC {ec_val:.0f}, pH {ph_val:.2f})। "
            f"धान, गेहूं, गन्ना, सब्जियों और दालों के लिए सुरक्षित है।"
        )
    elif irr_tier.startswith("Moderate"):
        fa_en = (
            f"Irrigation status: Moderate salinity (EC {ec_val:.0f} umhos/cm, pH {ph_val:.2f}). "
            f"Grow salt-tolerant crops like Ragi, Cotton, Sorghum, or Barley using drip or furrow irrigation."
        )
        fa_kn = (
            f"ಕೃಷಿ ನೀರಾವರಿ ಸ್ಥಿತಿ: ಮಧ್ಯಮ ಲವಣಾಂಶವಿದೆ (EC {ec_val:.0f}, pH {ph_val:.2f}). "
            f"ರಾಗಿ, ಹತ್ತಿ, ಜೋಳ ಅಥವಾ ಬಾರ್ಲಿಯಂತಹ ಉಪ್ಪು-ಸಹಿಷ್ಣು ಬೆಳೆಗಳನ್ನು ಹನಿ ನೀರಾವರಿ ಮೂಲಕ ಬೆಳೆಯಿರಿ."
        )
        fa_hi = (
            f"सिंचाई स्थिति: मध्यम लवणता है (EC {ec_val:.0f}, pH {ph_val:.2f})। "
            f"रागी, कपास, ज्वार या जौ जैसी नमक-सहिष्णु फसलें टपक सिंचाई से उगाएं।"
        )
    else:
        fa_en = (
            f"Irrigation status: High salinity or chemical hazard (EC {ec_val:.0f} umhos/cm, pH {ph_val:.2f}). "
            f"Avoid direct irrigation; apply gypsum, organic manure, and soil leaching before sowing."
        )
        fa_kn = (
            f"ಕೃಷಿ ನೀರಾವರಿ ಸ್ಥಿತಿ: ಅಧಿಕ ಲವಣಾಂಶ ಅಥವಾ ರಾಸಾಯನಿಕ ಅಪಾಯವಿದೆ (EC {ec_val:.0f}, pH {ph_val:.2f}). "
            f"ನೇರ ನೀರಾವರಿ ತಪ್ಪಿಸಿ; ಬಿತ್ತನೆಗೆ ಮುನ್ನ ಜಿಪ್ಸಂ, ಸಾವಯವ ಗೊಬ್ಬರ ಮತ್ತು ಮಣ್ಣು ತೊಳೆಯುವ ಕ್ರಮ ಕೈಗೊಳ್ಳಿ."
        )
        fa_hi = (
            f"सिंचाई स्थिति: उच्च लवणता या रासायनिक खतरा है (EC {ec_val:.0f}, pH {ph_val:.2f})। "
            f"सीधी सिंचाई से बचें; बुवाई से पहले जिप्सम, जैविक खाद और मिट्टी की लीचिंग करें।"
        )

    if not is_mon:
        fa_en += f" (Reference from nearest station {near_name} at {near_km:.1f} km; lab salinity test recommended.)"
        fa_kn += f" (ಹತ್ತಿರದ {near_name} ಕೇಂದ್ರದಿಂದ {near_km:.1f} ಕಿ.ಮೀ ದೂರದ ಮಾಹಿತಿ; ಮಣ್ಣು-ನೀರು ಪರೀಕ್ಷೆ ಮಾಡಿಸಿ.)"
        fa_hi += f" (निकटतम केंद्र {near_name}, {near_km:.1f} किमी से संदर्भित; प्रयोगशाला जांच कराएं।)"

    # 3. Health Advice
    if health_tier == "Low Risk (Bathing Compliant)":
        ha_en = "Public health status: Low Risk (CPCB Class B Bathing Compliant). Suitable for outdoor bathing and livestock watering; boil or filter before drinking."
        ha_kn = "ಆರೋಗ್ಯ ಸುರಕ್ಷತೆ: ಕಡಿಮೆ ಅಪಾಯ (CPCB ಕ್ಲಾಸ್-ಬಿ ಮಾನದಂಡಕ್ಕೆ ಅನುಗುಣವಾಗಿದೆ). ಸ್ನಾನ ಮತ್ತು ಜಾನುವಾರುಗಳಿಗೆ ಸುರಕ್ಷಿತ; ಕುಡಿಯುವ ಮುನ್ನ ಕುದಿಸಿ ಅಥವಾ ಶೋಧಿಸಿ."
        ha_hi = "स्वास्थ्य सुरक्षा: कम जोखिम (CPCB क्लास-बी मानकों के अनुरूप)। स्नान और पशुओं के लिए सुरक्षित; पीने से पहले पानी उबालें या छानें।"
    elif health_tier == "Moderate Caution":
        ha_en = f"Public health status: Moderate Caution (Breaches: {breaches}). Limit prolonged bathing contact; treat and boil water for domestic or livestock use."
        ha_kn = f"ಆರೋಗ್ಯ ಸುರಕ್ಷತೆ: ಮಧ್ಯಮ ಎಚ್ಚರಿಕೆ (ಉಲ್ಲಂಘನೆ: {breaches}). ದೀರ್ಘಕಾಲದ ಸ್ನಾನವನ್ನು ತಪ್ಪಿಸಿ; ಗೃಹ ಮತ್ತು ಜಾನುವಾರು ಬಳಕೆಗೆ ನೀರನ್ನು ಶುದ್ಧೀಕರಿಸಿ."
        ha_hi = f"स्वास्थ्य सुरक्षा: मध्यम सावधानी (उल्लंघन: {breaches})। लंबे समय तक स्नान से बचें; घरेलू और पशु उपयोग के लिए पानी शुद्ध करके उबालें।"
    else:
        ha_en = f"Public health status: {health_tier} (Breaches: {breaches}). Avoid direct bathing or domestic contact; use safe alternate water sources."
        ha_kn = f"ಆರೋಗ್ಯ ಸುರಕ್ಷತೆ: {health_tier} (ಉಲ್ಲಂಘನೆ: {breaches}). ನೇರ ಸ್ನಾನ ಮತ್ತು ಗೃಹ ಬಳಕೆಯನ್ನು ತಪ್ಪಿಸಿ; ಸುರಕ್ಷಿತ ಪರ್ಯಾಯ ನೀರನ್ನು ಬಳಸಿ."
        ha_hi = f"स्वास्थ्य सुरक्षा: {health_tier} (उल्लंघन: {breaches})। सीधे स्नान या घरेलू संपर्क से बचें; सुरक्षित वैकल्पिक जल स्रोत का उपयोग करें।"

    # 4. XAI Reason & Civic Action
    if is_mon:
        xr_en = (
            f"Dominant pollution profile: {arch}. Key structural drivers: {drivers}. "
            f"Recommended action: Report local sewage or effluent discharge to {spcb_acr} for targeted STP or ETP enforcement."
        )
        xr_kn = (
            f"ಪ್ರಮುಖ ಮಾಲಿನ್ಯ ಸ್ವರೂಪ: {arch}. ಮುಖ್ಯ ಕಾರಣಗಳು: {drivers}. "
            f"ಸಲಹೆ: ಸ್ಥಳೀಯ ಒಳಚರಂಡಿ ಅಥವಾ ಕೈಗಾರಿಕಾ ತ್ಯಾಜ್ಯ ಬಿಡುಗಡೆಯನ್ನು {spcb_acr} ಗೆ ದೂರು ನೀಡಿ."
        )
        xr_hi = (
            f"प्रमुख प्रदूषण श्रेणी: {arch}। मुख्य कारक: {drivers}। "
            f"सुझाव: स्थानीय सीवेज या औद्योगिक अपशिष्ट की शिकायत {spcb_acr} को दर्ज करें।"
        )
    else:
        xr_en = (
            f"Key AI risk drivers: {drivers}. Because this district is unmonitored, request {spcb_acr} "
            f"to prioritize new NWMP water-quality testing here."
        )
        xr_kn = (
            f"ಮುಖ್ಯ AI ಅಪಾಯದ ಅಂಶಗಳು: {drivers}. ಈ ಜಿಲ್ಲೆಯಲ್ಲಿ ಮೇಲ್ವಿಚಾರಣಾ ಕೇಂದ್ರವಿಲ್ಲದ ಕಾರಣ, "
            f"ಹೊಸ NWMP ನೀರಿನ ಪರೀಕ್ಷಾ ಕೇಂದ್ರ ಸ್ಥಾಪಿಸಲು {spcb_acr} ಗೆ ಮನವಿ ಮಾಡಿ."
        )
        xr_hi = (
            f"मुख्य AI जोखिम कारक: {drivers}। इस जिले में निगरानी केंद्र न होने के कारण, "
            f"{spcb_acr} से नया NWMP जल-परीक्षण केंद्र स्थापित करने का अनुरोध करें।"
        )

    return {
        "water_summary_en": ws_en,
        "water_summary_kn": ws_kn,
        "water_summary_hi": ws_hi,
        "farmer_advice_en": fa_en,
        "farmer_advice_kn": fa_kn,
        "farmer_advice_hi": fa_hi,
        "health_advice_en": ha_en,
        "health_advice_kn": ha_kn,
        "health_advice_hi": ha_hi,
        "xai_reason_en": xr_en,
        "xai_reason_kn": xr_kn,
        "xai_reason_hi": xr_hi,
    }


def main() -> None:
    V2_DIR.mkdir(parents=True, exist_ok=True)
    print("=== V2 PIPELINE PHASE 3: MULTILINGUAL & DECISION INTELLIGENCE ===")

    gdf = gpd.read_file(GPKG_IN)
    gdf["State_Code"] = gdf["State_Code"].astype(str).str.strip().str.zfill(2)
    gdf["District_Code"] = gdf["District_Code"].astype(str).str.strip().str.zfill(3)

    st_raw = pd.read_csv(STATIONS_IN, low_memory=False)
    st = attach_station_coordinates(st_raw, gdf)
    assert len(st) == 1402, f"Expected 1402 stations, got {len(st)}"

    # Aggregate station-level EC, Nitrate, and dominant archetype to monitored districts
    st["rep_cond_umhos"] = pd.to_numeric(st["rep_cond_umhos"], errors="coerce")
    st["rep_nitrate_mgl"] = pd.to_numeric(st["rep_nitrate_mgl"], errors="coerce")
    st["rep_ph"] = pd.to_numeric(st["rep_ph"], errors="coerce")

    def mode_str(s: pd.Series) -> str:
        vc = s.dropna().value_counts()
        return str(vc.index[0]) if len(vc) > 0 else "Unknown"

    dist_chem = (
        st.groupby(["State_Code", "District_Code"], as_index=False)
        .agg(
            ec_2024_mean=("rep_cond_umhos", "mean"),
            ec_2024_max=("rep_cond_umhos", "max"),
            nitrate_2024_mean=("rep_nitrate_mgl", "mean"),
            nitrate_2024_max=("rep_nitrate_mgl", "max"),
            dominant_pollution_archetype=("pollution_archetype", mode_str),
        )
    )
    gdf = gdf.merge(dist_chem, on=["State_Code", "District_Code"], how="left")
    gdf["dominant_pollution_archetype"] = gdf["dominant_pollution_archetype"].fillna("Predicted (Unmonitored)")

    # Nearest active 2024 CPCB station for every district (used directly for unmonitored)
    st_lats = st["lat"].to_numpy(dtype=float)
    st_lons = st["lon"].to_numpy(dtype=float)
    st_ec_med = float(st["rep_cond_umhos"].median())
    st_ph_med = float(st["rep_ph"].median())

    near_codes, near_names, near_rivers, near_dists = [], [], [], []
    near_ecs, near_phs = [], []

    for _, row in gdf.iterrows():
        d_km = haversine_km(float(row["centroid_lat"]), float(row["centroid_lon"]), st_lats, st_lons)
        idx = int(np.argmin(d_km))
        near_codes.append(str(st.loc[idx, "station_code"]))
        near_names.append(str(st.loc[idx, "canonical_location"]))
        near_rivers.append(str(st.loc[idx, "canonical_river_name"]))
        near_dists.append(round(float(d_km[idx]), 2))
        ec_v = st.loc[idx, "rep_cond_umhos"]
        ph_v = st.loc[idx, "rep_ph"]
        near_ecs.append(float(ec_v) if pd.notna(ec_v) else st_ec_med)
        near_phs.append(float(ph_v) if pd.notna(ph_v) else st_ph_med)

    gdf["nearest_station_code"] = near_codes
    gdf["nearest_station_name"] = near_names
    gdf["nearest_station_river"] = near_rivers
    gdf["nearest_station_distance_km"] = near_dists
    gdf["nearest_station_ec"] = np.round(near_ecs, 2)
    gdf["nearest_station_ph"] = np.round(near_phs, 2)

    is_mon = gdf["wqi_2024"].notna()
    gdf["irrigation_data_source"] = np.where(
        is_mon,
        "Measured District CPCB Stations",
        "Nearest Station Reference (Lab Salinity Test Recommended)",
    )
    gdf["irrigation_ec_ref"] = np.round(
        np.where(is_mon & gdf["ec_2024_mean"].notna(), gdf["ec_2024_mean"], gdf["nearest_station_ec"]),
        2,
    )
    gdf["irrigation_ph_ref"] = np.round(
        np.where(is_mon & gdf["ph_2024"].notna(), gdf["ph_2024"], gdf["nearest_station_ph"]),
        2,
    )

    irr_tiers, irr_guidance = [], []
    for _, row in gdf.iterrows():
        t, g_txt = classify_irrigation(float(row["irrigation_ec_ref"]), float(row["irrigation_ph_ref"]))
        irr_tiers.append(t)
        irr_guidance.append(g_txt)
    gdf["irrigation_suitability_tier"] = irr_tiers
    gdf["farmer_crop_guidance"] = irr_guidance

    # Health classification
    health_tiers, breached_list = [], []
    for _, row in gdf.iterrows():
        ht, br = classify_health(row)
        health_tiers.append(ht)
        breached_list.append(br)
    gdf["health_risk_tier"] = health_tiers
    gdf["breached_parameters"] = breached_list

    # SPCB Authority Registry mapping
    spcb_acrs, spcb_names = [], []
    for st_name in gdf["Census_State_Name"].astype(str).str.strip().str.upper():
        acr, full_name = SPCB_REGISTRY.get(st_name, ("CPCB", "Central Pollution Control Board"))
        spcb_acrs.append(acr)
        spcb_names.append(full_name)
    gdf["spcb_acronym"] = spcb_acrs
    gdf["spcb_name"] = spcb_names

    # Multilingual Decision Intelligence (EN, KN, HI)
    ml_records = [build_multilingual_texts(row) for _, row in gdf.iterrows()]
    ml_df = pd.DataFrame(ml_records)
    for col in ml_df.columns:
        assert ml_df[col].isna().sum() == 0, f"NaN in {col}"
        assert (ml_df[col].astype(str).str.len() == 0).sum() == 0, f"Empty string in {col}"
        gdf[col] = ml_df[col].values

    # Export District Multilingual Intelligence (CSV & JSON)
    out_df = gdf.drop(columns=["geometry"]).copy()
    dist_csv_path = V2_DIR / "districts_multilingual_intelligence.csv"
    dist_json_path = V2_DIR / "districts_multilingual_intelligence.json"
    out_df.to_csv(dist_csv_path, index=False, encoding="utf-8")

    # Compact JSON records (NaN -> None for strict JSON compliance)
    json_records = json.loads(out_df.to_json(orient="records"))
    dist_json_path.write_text(json.dumps(json_records, ensure_ascii=False, indent=2), encoding="utf-8")

    # Export compact browser-ready stations_lookup_2024.json (1,402 stations)
    station_lookup = []
    for _, r in st.iterrows():
        st_upper = str(r["Census_State_Name"]).strip().upper()
        acr, full_name = SPCB_REGISTRY.get(st_upper, ("CPCB", "Central Pollution Control Board"))
        station_lookup.append({
            "station_code": str(r["station_code"]),
            "station_name": str(r["canonical_location"]),
            "river_name": str(r["canonical_river_name"]),
            "state_name": str(r["Census_State_Name"]),
            "district_name": str(r["Census_District_Name"]),
            "State_Code": str(r["State_Code"]),
            "District_Code": str(r["District_Code"]),
            "lat": float(r["lat"]),
            "lon": float(r["lon"]),
            "wqi_score": round(float(r["wqi_score"]), 2),
            "do_mgl": round(float(r["rep_do_mgl"]), 2) if pd.notna(r["rep_do_mgl"]) else None,
            "bod_mgl": round(float(r["rep_bod_mgl"]), 2) if pd.notna(r["rep_bod_mgl"]) else None,
            "ph": round(float(r["rep_ph"]), 2) if pd.notna(r["rep_ph"]) else None,
            "fc_mpn": round(float(r["rep_fc_mpn"]), 1) if pd.notna(r["rep_fc_mpn"]) else None,
            "ec_umhos": round(float(r["rep_cond_umhos"]), 1) if pd.notna(r["rep_cond_umhos"]) else None,
            "nitrate_mgl": round(float(r["rep_nitrate_mgl"]), 2) if pd.notna(r["rep_nitrate_mgl"]) else None,
            "bathing_compliant": int(r["cpcb_bathing_compliant"]) if pd.notna(r["cpcb_bathing_compliant"]) else None,
            "pollution_archetype": str(r["pollution_archetype"]),
            "spcb_acronym": acr,
            "spcb_name": full_name,
        })

    st_json_path = V2_DIR / "stations_lookup_2024.json"
    st_json_path.write_text(json.dumps(station_lookup, ensure_ascii=False, indent=2), encoding="utf-8")

    irr_counts = out_df["irrigation_suitability_tier"].value_counts().to_dict()
    health_counts = out_df["health_risk_tier"].value_counts().to_dict()

    audit_p3 = {
        "processing_phase": "V2 Pipeline Phase 3 - Multilingual & Decision Intelligence",
        "processing_date_utc": datetime.now(timezone.utc).isoformat(),
        "total_districts": int(len(out_df)),
        "active_stations_exported": int(len(station_lookup)),
        "irrigation_tier_counts": irr_counts,
        "health_risk_tier_counts": health_counts,
        "spcb_states_mapped": int(len(SPCB_REGISTRY)),
        "multilingual_columns_verified_nonempty": list(ml_df.columns),
    }
    OUT_AUDIT.write_text(json.dumps(audit_p3, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n--- [1] IRRIGATION SUITABILITY TIER COUNTS (n = 640) ---")
    print(irr_counts)
    print("\n--- [2] PUBLIC HEALTH & BATHING RISK TIER COUNTS (n = 640) ---")
    print(health_counts)

    sample = out_df[out_df["Census_State_Name"] == "KARNATAKA"].iloc[0]
    print(f"\n--- [3] SAMPLE DISTRICT ({sample['Census_District_Name']}, {sample['Census_State_Name']}) ---")
    print("  [EN]", sample["water_summary_en"])
    print("  [EN Farmer]", sample["farmer_advice_en"])
    print("  [KN]", sample["water_summary_kn"])
    print("  [HI]", sample["water_summary_hi"])
    print(f"\nSaved Phase 3 outputs and {OUT_AUDIT}")


if __name__ == "__main__":
    main()
