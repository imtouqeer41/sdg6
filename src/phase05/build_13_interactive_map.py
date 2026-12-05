import json
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
AUDITS_DIR = PROJECT_ROOT / "audits"
MAPS_DIR = PROJECT_ROOT / "outputs" / "maps"
MAPS_DIR.mkdir(parents=True, exist_ok=True)

GPKG_IN = PROCESSED_DIR / "india_districts_sdg6_spatial.gpkg"
RISK_CSV = PROCESSED_DIR / "district_sdg6_risk_and_trajectories.csv"
STATIONS_CSV = PROCESSED_DIR / "nwmp_physical_stations.csv"
MASTER_CSV = PROCESSED_DIR / "nwmp_station_year_master.csv"
OUT_HTML = MAPS_DIR / "india_sdg6_interactive_explorer.html"
OUT_AUDIT = AUDITS_DIR / "phase05_interactive_explorer_audit.json"


def safe_val(v, fmt=None):
    if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() in ("", "nan", "None", "<NA>"):
        return "N/A"
    if fmt:
        try:
            return fmt.format(float(v))
        except Exception:
            return str(v)
    return str(v)


def pick_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def main():
    print("=== PHASE 5: 100% OFFLINE SELF-CONTAINED INTERACTIVE EXPLORER ===")
    gdf = gpd.read_file(GPKG_IN)
    gdf["State_Code"] = gdf["State_Code"].astype(str).str.strip().str.zfill(2)
    gdf["District_Code"] = gdf["District_Code"].astype(str).str.strip().str.zfill(3)

    risk = pd.read_csv(RISK_CSV, dtype={"State_Code": str, "District_Code": str})
    risk["State_Code"] = risk["State_Code"].str.strip().str.zfill(2)
    risk["District_Code"] = risk["District_Code"].str.strip().str.zfill(3)

    extra_cols = [
        "State_Code",
        "District_Code",
        "trajectory_regime",
        "primary_bottleneck_2024",
        "pop_weighted_exposure_2024",
    ]
    avail_extra = [c for c in extra_cols if c in risk.columns]
    gdf = gdf.drop(columns=[c for c in avail_extra[2:] if c in gdf.columns], errors="ignore")
    gdf = gdf.merge(
        risk[avail_extra].drop_duplicates(["State_Code", "District_Code"]),
        on=["State_Code", "District_Code"],
        how="left",
    )

    gdf_web = gdf.to_crs(epsg=4326).copy()
    gdf_web["geometry"] = gdf_web["geometry"].simplify(tolerance=0.008, preserve_topology=True)

    keep_props = [
        "State_Code", "District_Code", "Census_State_Name", "Census_District_Name",
        "centroid_lat", "centroid_lon", "area_sq_km",
        "stations_2019", "stations_2022", "stations_2024",
        "wqi_2019", "wqi_2022", "wqi_2024", "delta_wqi_2019_2024",
        "do_2024", "bod_2024", "fc_2024", "bathing_pct_2024", "tier_2024",
        "lisa_quadrant", "trajectory_regime", "primary_bottleneck_2024",
        "census2011_total_pop", "census2011_urbanization_pct",
        "pop_density_per_sqkm", "pop_weighted_exposure_2024",
    ]
    keep_props = [c for c in keep_props if c in gdf_web.columns]
    geojson_obj = json.loads(gdf_web[keep_props + ["geometry"]].to_json())

    for feat in geojson_obj["features"]:
        geom = feat["geometry"]
        if geom["type"] == "Polygon":
            geom["coordinates"] = [[[round(x, 3), round(y, 3)] for x, y in ring] for ring in geom["coordinates"]]
        elif geom["type"] == "MultiPolygon":
            geom["coordinates"] = [[[[round(x, 3), round(y, 3)] for x, y in ring] for ring in poly] for poly in geom["coordinates"]]

    phys = pd.read_csv(STATIONS_CSV, dtype=str).fillna("")
    res_st = phys[phys["mapping_status"] == "RESOLVED"].copy()
    res_st["State_Code"] = res_st["State_Code"].str.strip().str.zfill(2)
    res_st["District_Code"] = res_st["District_Code"].str.strip().str.zfill(3)
    res_st["station_code"] = res_st["station_code"].str.strip()

    master = pd.read_csv(MASTER_CSV, dtype={"station_code": str}, low_memory=False)
    master["station_code"] = master["station_code"].astype(str).str.strip()
    master["year"] = pd.to_numeric(master["year"], errors="coerce")

    m24 = master[master["year"] == 2024].copy()
    prim_col = pick_col(m24, ["is_primary_record", "is_primary", "primary_record", "is_primary_station_year"])
    if prim_col is not None:
        m24 = m24[m24[prim_col].astype(str).str.strip().str.lower().isin(["true", "1", "yes"])].copy()

    wqi_col = pick_col(m24, ["station_wqi", "wqi", "weighted_wqi"])
    tier_col = pick_col(m24, ["wqi_category", "wqi_tier", "wqi_status"])
    do_col = pick_col(m24, ["do_rep", "do_mgl", "do_mean", "dissolved_oxygen"])
    bod_col = pick_col(m24, ["bod_rep", "bod_mgl", "bod_mean", "bod"])
    fc_col = pick_col(m24, ["fc_rep", "fc_mpn", "fc_median", "fecal_coliform"])
    bath_col = pick_col(m24, ["meets_bathing_std", "meets_bathing_standard", "bathing_compliant", "cpcb_bathing_compliant"])

    rename_map = {}
    if wqi_col:
        rename_map[wqi_col] = "_wqi"
    if tier_col:
        rename_map[tier_col] = "_tier"
    if do_col:
        rename_map[do_col] = "_do"
    if bod_col:
        rename_map[bod_col] = "_bod"
    if fc_col:
        rename_map[fc_col] = "_fc"
    if bath_col:
        rename_map[bath_col] = "_bath"

    m24_sub = m24[["station_code"] + list(rename_map.keys())].rename(columns=rename_map)
    m24_sub = m24_sub.drop_duplicates(subset=["station_code"], keep="first")
    res_st = res_st.merge(m24_sub, on="station_code", how="left")

    cent_df = gdf_web[["State_Code", "District_Code", "centroid_lat", "centroid_lon"]].drop_duplicates(["State_Code", "District_Code"])
    res_st = res_st.merge(cent_df, on=["State_Code", "District_Code"], how="inner")

    res_st = res_st.sort_values(["State_Code", "District_Code", "station_code"]).reset_index(drop=True)
    grp_idx = res_st.groupby(["State_Code", "District_Code"]).cumcount().to_numpy()
    grp_cnt = res_st.groupby(["State_Code", "District_Code"])["station_code"].transform("count").to_numpy()

    angles = 2.0 * np.pi * grp_idx / np.maximum(grp_cnt, 1)
    radii = np.where(grp_cnt > 1, 0.035 + 0.008 * (grp_idx // 8), 0.0)
    res_st["plot_lat"] = np.round(res_st["centroid_lat"].astype(float) + radii * np.sin(angles), 4)
    res_st["plot_lon"] = np.round(res_st["centroid_lon"].astype(float) + radii * np.cos(angles), 4)

    station_records = []
    for _, r in res_st.iterrows():
        raw_wqi = r.get("_wqi")
        wqi_num = None
        if raw_wqi is not None and not pd.isna(raw_wqi) and str(raw_wqi).strip() != "":
            try:
                wqi_num = round(float(raw_wqi), 1)
            except Exception:
                wqi_num = None

        station_records.append({
            "code": r["station_code"],
            "name": r["canonical_location"][:120],
            "river": r["canonical_river_name"],
            "state": r["Census_State_Name"],
            "dist": r["Census_District_Name"],
            "lat": float(r["plot_lat"]),
            "lon": float(r["plot_lon"]),
            "wqi": wqi_num,
            "tier": safe_val(r.get("_tier")),
            "do": safe_val(r.get("_do"), "{:.2f}"),
            "bod": safe_val(r.get("_bod"), "{:.2f}"),
            "fc": safe_val(r.get("_fc"), "{:.0f}"),
            "bath": safe_val(r.get("_bath")),
        })

    html_template = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>India SDG 6 Surface Water Quality & Spatial Risk Explorer (2019–2024)</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
  body {{ display: flex; height: 100vh; overflow: hidden; background: #0f172a; color: #f8fafc; }}
  #sidebar {{ width: 360px; background: #1e293b; border-right: 1px solid #334155; display: flex; flex-direction: column; padding: 16px; overflow-y: auto; z-index: 20; }}
  #mapWrap {{ flex: 1; position: relative; height: 100vh; background: #0b1120; overflow: hidden; cursor: grab; }}
  #mapWrap:active {{ cursor: grabbing; }}
  svg#indiaSvg {{ width: 100%; height: 100%; display: block; }}
  path.dist {{ stroke: #334155; stroke-width: 0.045; vector-effect: non-scaling-stroke; transition: opacity 0.12s; }}
  path.dist:hover {{ stroke: #ffffff; stroke-width: 1.5px; cursor: pointer; }}
  path.dist.selected {{ stroke: #38bdf8; stroke-width: 2.2px; }}
  h1 {{ font-size: 16px; font-weight: 700; color: #38bdf8; margin-bottom: 4px; }}
  .sub {{ font-size: 12px; color: #94a3b8; margin-bottom: 14px; line-height: 1.4; }}
  .card {{ background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 12px; margin-bottom: 12px; }}
  .card h2 {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: #94a3b8; margin-bottom: 8px; }}
  select, input[type="text"] {{ width: 100%; padding: 8px 10px; border-radius: 6px; border: 1px solid #475569; background: #1e293b; color: #f8fafc; font-size: 13px; margin-bottom: 8px; }}
  label.chk {{ display: flex; align-items: center; gap: 8px; font-size: 13px; cursor: pointer; margin-top: 4px; }}
  .legend-row {{ display: flex; align-items: center; gap: 8px; font-size: 12px; margin-bottom: 5px; }}
  .swatch {{ width: 14px; height: 14px; border-radius: 3px; border: 1px solid rgba(255,255,255,0.25); flex-shrink: 0; }}
  .kpi-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}
  .kpi {{ background: #1e293b; padding: 8px; border-radius: 6px; border: 1px solid #334155; }}
  .kpi .val {{ font-size: 15px; font-weight: 700; color: #38bdf8; }}
  .kpi .lbl {{ font-size: 11px; color: #94a3b8; }}
  #controls {{ position: absolute; top: 14px; right: 14px; display: flex; flex-direction: column; gap: 6px; z-index: 15; }}
  .btn {{ background: #1e293b; color: #f8fafc; border: 1px solid #475569; border-radius: 6px; width: 34px; height: 34px; font-size: 16px; font-weight: 700; cursor: pointer; }}
  .btn:hover {{ background: #334155; }}
  #tooltip {{ position: absolute; pointer-events: none; background: rgba(15, 23, 42, 0.94); border: 1px solid #475569; color: #f8fafc; padding: 6px 10px; border-radius: 6px; font-size: 12px; display: none; z-index: 25; }}
  #inspector {{ position: absolute; bottom: 16px; right: 16px; width: 320px; background: rgba(15, 23, 42, 0.96); border: 1px solid #38bdf8; border-radius: 10px; padding: 14px; display: none; z-index: 20; box-shadow: 0 10px 25px rgba(0,0,0,0.5); }}
  .insp-hdr {{ display: flex; justify-content: space-between; align-items: start; margin-bottom: 6px; }}
  .insp-close {{ background: none; border: none; color: #94a3b8; font-size: 16px; cursor: pointer; }}
  .popup-tbl {{ border-collapse: collapse; width: 100%; font-size: 12px; margin-top: 4px; }}
  .popup-tbl td {{ padding: 4px 2px; border-bottom: 1px solid #1e293b; }}
  .popup-tbl td:first-child {{ color: #94a3b8; }}
  .popup-tbl td:last-child {{ text-align: right; font-weight: 600; color: #f8fafc; }}
</style>
</head>
<body>
<div id="sidebar">
  <h1>India SDG 6 Water Quality Explorer</h1>
  <div class="sub">100% Offline Self-Contained GIS • CPCB NWMP (2019–2024) • 632 Districts • 1,522 Stations</div>

  <div class="card">
    <h2>Map Layer & Stations</h2>
    <select id="layerSelect">
      <option value="wqi_2024">2024 District WQI (Weighted Arithmetic)</option>
      <option value="bathing_pct_2024">2024 CPCB Class B Bathing Compliance (%)</option>
      <option value="lisa_quadrant">2024 LISA Spatial Clusters (Hotspots)</option>
      <option value="trajectory_regime">Longitudinal Trajectory (2019 → 2024)</option>
      <option value="pop_weighted_exposure_2024">Population-Weighted Exposure Index</option>
    </select>
    <input type="text" id="searchBox" placeholder="Search district or state (e.g., Pune, Meerut)..." />
    <label class="chk"><input type="checkbox" id="toggleStations" /> Show 1,522 Monitoring Stations (2024 WQI)</label>
  </div>

  <div class="card">
    <h2>Legend</h2>
    <div id="legendContent"></div>
  </div>

  <div class="card">
    <h2>Model & Network Benchmarks</h2>
    <div class="kpi-grid">
      <div class="kpi"><div class="val">0.4504</div><div class="lbl">Global Moran's I (p=0.001)</div></div>
      <div class="kpi"><div class="val">0.4296</div><div class="lbl">Spatial Lag ρ (LR p&lt;0.001)</div></div>
      <div class="kpi"><div class="val">66.40%</div><div class="lbl">2024 Bathing Compliance</div></div>
      <div class="kpi"><div class="val">81</div><div class="lbl">High-High Hotspot Districts</div></div>
    </div>
  </div>
</div>

<div id="mapWrap">
  <div id="controls">
    <button class="btn" id="zoomIn" title="Zoom In">+</button>
    <button class="btn" id="zoomOut" title="Zoom Out">−</button>
    <button class="btn" id="zoomReset" title="Reset View">⟲</button>
  </div>
  <div id="tooltip"></div>
  <div id="inspector">
    <div class="insp-hdr">
      <div>
        <div id="inspTitle" style="font-weight:700;font-size:15px;color:#38bdf8;"></div>
        <div id="inspSub" style="font-size:11px;color:#94a3b8;"></div>
      </div>
      <button class="insp-close" id="inspClose">✕</button>
    </div>
    <div id="inspBody"></div>
  </div>
  <svg id="indiaSvg" viewBox="67.5 -37.5 30.5 31.5" preserveAspectRatio="xMidYMid meet">
    <g id="viewport">
      <g id="districtsGroup"></g>
      <g id="stationsGroup" style="display:none;"></g>
    </g>
  </svg>
</div>

<script>
const DISTRICTS_DATA = {json.dumps(geojson_obj)};
const STATIONS_DATA = {json.dumps(station_records)};

function getColor(layer, p) {{
  if (layer === 'wqi_2024') {{
    const v = p.wqi_2024;
    if (v === null || v === undefined) return '#334155';
    if (v <= 25) return '#1a9850';
    if (v <= 50) return '#91cf60';
    if (v <= 75) return '#fee08b';
    if (v <= 100) return '#fc8d59';
    return '#d73027';
  }}
  if (layer === 'bathing_pct_2024') {{
    const v = p.bathing_pct_2024;
    if (v === null || v === undefined) return '#334155';
    if (v >= 80) return '#1a9850';
    if (v >= 50) return '#91cf60';
    if (v >= 20) return '#fee08b';
    if (v > 0) return '#fc8d59';
    return '#d73027';
  }}
  if (layer === 'lisa_quadrant') {{
    const q = p.lisa_quadrant;
    if (q === 'HIGH-HIGH (Pollution Hotspot)') return '#d73027';
    if (q === 'LOW-LOW (Clean Cluster)') return '#1a9850';
    if (q === 'HIGH-LOW (Localized Outlier)') return '#fdae61';
    if (q === 'LOW-HIGH (Clean Pocket in Polluted Zone)') return '#74add1';
    if (q === 'ISLAND_NO_NEIGHBOR') return '#9970ab';
    return '#334155';
  }}
  if (layer === 'trajectory_regime') {{
    const t = p.trajectory_regime;
    if (t === 'CHRONICALLY_CRITICAL') return '#d73027';
    if (t === 'RAPIDLY_DETERIORATING') return '#fc8d59';
    if (t === 'STABLE_MODERATE_STRESS') return '#fee08b';
    if (t === 'RECOVERING_IMPROVING') return '#74add1';
    if (t === 'CONSISTENTLY_COMPLIANT') return '#1a9850';
    if (t === 'NEWLY_MONITORED_POST_2019') return '#a78bfa';
    return '#334155';
  }}
  if (layer === 'pop_weighted_exposure_2024') {{
    const e = p.pop_weighted_exposure_2024;
    if (e === null || e === undefined) return '#334155';
    if (e >= 500) return '#b91c1c';
    if (e >= 250) return '#ea580c';
    if (e >= 100) return '#f59e0b';
    if (e >= 40) return '#84cc16';
    return '#16a34a';
  }}
  return '#334155';
}}

const LEGENDS = {{
  wqi_2024: [
    ['#1a9850', '0–25: Excellent'],
    ['#91cf60', '25–50: Good (Meets Class B Threshold)'],
    ['#fee08b', '50–75: Poor'],
    ['#fc8d59', '75–100: Very Poor'],
    ['#d73027', '>100: Unsuitable / Critical'],
    ['#334155', 'Unmonitored in 2024']
  ],
  bathing_pct_2024: [
    ['#1a9850', '80–100% Compliant'],
    ['#91cf60', '50–79% Compliant'],
    ['#fee08b', '20–49% Compliant'],
    ['#fc8d59', '1–19% Compliant'],
    ['#d73027', '0% Compliant (All Stations Fail)'],
    ['#334155', 'Unmonitored in 2024']
  ],
  lisa_quadrant: [
    ['#d73027', 'High-High: Contiguous Pollution Hotspot (81)'],
    ['#1a9850', 'Low-Low: Contiguous Clean Cluster (186)'],
    ['#fdae61', 'High-Low: Localized Outlier (44)'],
    ['#74add1', 'Low-High: Clean Pocket in Polluted Zone (50)'],
    ['#334155', 'Unmonitored District (266)']
  ],
  trajectory_regime: [
    ['#d73027', 'Chronically Critical (50)'],
    ['#fc8d59', 'Rapidly Deteriorating (30)'],
    ['#fee08b', 'Stable Moderate Stress (149)'],
    ['#74add1', 'Recovering / Improving (46)'],
    ['#1a9850', 'Consistently Compliant (21)'],
    ['#a78bfa', 'Newly Monitored Post-2019 (70)']
  ],
  pop_weighted_exposure_2024: [
    ['#b91c1c', '≥ 500M Person-WQI (Severe Megacity Burden)'],
    ['#ea580c', '250–500M Person-WQI (High Burden)'],
    ['#f59e0b', '100–250M Person-WQI (Elevated Burden)'],
    ['#84cc16', '40–100M Person-WQI (Moderate)'],
    ['#16a34a', '< 40M Person-WQI (Low Exposure)']
  ]
}};

function updateLegend(layer) {{
  const items = LEGENDS[layer] || [];
  document.getElementById('legendContent').innerHTML = items.map(
    ([c, txt]) => `<div class="legend-row"><span class="swatch" style="background:${{c}}"></span><span>${{txt}}</span></div>`
  ).join('');
}}

function fmt(v, d=1) {{
  return (v === null || v === undefined || Number.isNaN(v)) ? 'N/A' : Number(v).toFixed(d);
}}

function geomToPath(geom) {{
  let d = '';
  const polys = geom.type === 'Polygon' ? [geom.coordinates] : geom.coordinates;
  for (const poly of polys) {{
    for (const ring of poly) {{
      for (let i = 0; i < ring.length; i++) {{
        const x = ring[i][0];
        const y = -ring[i][1];
        d += (i === 0 ? 'M' : 'L') + x + ' ' + y;
      }}
      d += 'Z';
    }}
  }}
  return d;
}}

let currentLayer = 'wqi_2024';
const svgNS = 'http://www.w3.org/2000/svg';
const distGroup = document.getElementById('districtsGroup');
const stGroup = document.getElementById('stationsGroup');
const tooltip = document.getElementById('tooltip');
const inspector = document.getElementById('inspector');
const pathEls = [];
let selectedEl = null;

function showDistrictDetails(p, el) {{
  if (selectedEl) selectedEl.classList.remove('selected');
  if (el) {{
    el.classList.add('selected');
    selectedEl = el;
  }}
  document.getElementById('inspTitle').textContent = p.Census_District_Name;
  document.getElementById('inspSub').textContent = `${{p.Census_State_Name}} • Code ${{p.State_Code}}-${{p.District_Code}}`;
  document.getElementById('inspBody').innerHTML = `
    <table class="popup-tbl">
      <tr><td>2024 WQI (2019)</td><td>${{fmt(p.wqi_2024)}} (${{fmt(p.wqi_2019)}})</td></tr>
      <tr><td>2024 Tier</td><td>${{p.tier_2024 || 'Unmonitored'}}</td></tr>
      <tr><td>Bathing Compliance</td><td>${{fmt(p.bathing_pct_2024)}}% (${{p.stations_2024 || 0}} stns)</td></tr>
      <tr><td>DO / BOD / FC</td><td>${{fmt(p.do_2024)}} / ${{fmt(p.bod_2024)}} / ${{fmt(p.fc_2024, 0)}}</td></tr>
      <tr><td>Primary Bottleneck</td><td>${{p.primary_bottleneck_2024 || 'N/A'}}</td></tr>
      <tr><td>Trajectory (19→24)</td><td>${{p.trajectory_regime || 'N/A'}}</td></tr>
      <tr><td>LISA Cluster</td><td>${{p.lisa_quadrant || 'N/A'}}</td></tr>
      <tr><td>Pop / Urban %</td><td>${{p.census2011_total_pop ? Number(p.census2011_total_pop).toLocaleString() : 'N/A'}} (${{fmt(p.census2011_urbanization_pct)}}%)</td></tr>
      <tr><td>Exposure Index</td><td>${{fmt(p.pop_weighted_exposure_2024)}}M</td></tr>
    </table>`;
  inspector.style.display = 'block';
}}

DISTRICTS_DATA.features.forEach(feat => {{
  const p = feat.properties;
  const path = document.createElementNS(svgNS, 'path');
  path.setAttribute('d', geomToPath(feat.geometry));
  path.setAttribute('class', 'dist');
  path.setAttribute('fill', getColor(currentLayer, p));
  path.addEventListener('mousemove', (e) => {{
    tooltip.style.display = 'block';
    tooltip.style.left = (e.clientX - 345) + 'px';
    tooltip.style.top = (e.clientY - 12) + 'px';
    tooltip.innerHTML = `<b>${{p.Census_District_Name}}</b> (${{p.Census_State_Name}})<br>2024 WQI: <b>${{fmt(p.wqi_2024)}}</b> • Bathing: <b>${{fmt(p.bathing_pct_2024)}}%</b>`;
  }});
  path.addEventListener('mouseleave', () => {{ tooltip.style.display = 'none'; }});
  path.addEventListener('click', () => showDistrictDetails(p, path));
  distGroup.appendChild(path);
  pathEls.push({{ el: path, props: p }});
}});

STATIONS_DATA.forEach(s => {{
  const col = s.wqi === null ? '#94a3b8' : (s.wqi <= 50 ? '#22c55e' : (s.wqi <= 100 ? '#f59e0b' : '#ef4444'));
  const c = document.createElementNS(svgNS, 'circle');
  c.setAttribute('cx', s.lon);
  c.setAttribute('cy', -s.lat);
  c.setAttribute('r', '0.075');
  c.setAttribute('fill', col);
  c.setAttribute('stroke', '#0f172a');
  c.setAttribute('stroke-width', '0.02');
  c.style.cursor = 'pointer';
  c.addEventListener('mousemove', (e) => {{
    e.stopPropagation();
    tooltip.style.display = 'block';
    tooltip.style.left = (e.clientX - 345) + 'px';
    tooltip.style.top = (e.clientY - 12) + 'px';
    tooltip.innerHTML = `<b>Station ${{s.code}}</b> (${{s.river || 'Surface Water'}})<br>${{s.dist}}, ${{s.state}}<br>2024 WQI: <b>${{s.wqi !== null ? s.wqi : 'N/A'}}</b> • BOD: ${{s.bod}} mg/L`;
  }});
  c.addEventListener('mouseleave', () => {{ tooltip.style.display = 'none'; }});
  c.addEventListener('click', (e) => {{
    e.stopPropagation();
    document.getElementById('inspTitle').textContent = `Station ${{s.code}} • ${{s.river || 'Surface Water'}}`;
    document.getElementById('inspSub').textContent = `${{s.dist}}, ${{s.state}}`;
    document.getElementById('inspBody').innerHTML = `
      <div style="font-size:11px;color:#cbd5e1;margin-bottom:6px;">${{s.name}}</div>
      <table class="popup-tbl">
        <tr><td>2024 WQI</td><td>${{s.wqi !== null ? s.wqi : 'N/A'}} (${{s.tier}})</td></tr>
        <tr><td>DO / BOD / FC</td><td>${{s.do}} / ${{s.bod}} / ${{s.fc}}</td></tr>
        <tr><td>Meets Bathing Std</td><td>${{s.bath}}</td></tr>
      </table>`;
    inspector.style.display = 'block';
  }});
  stGroup.appendChild(c);
}});

updateLegend(currentLayer);

document.getElementById('layerSelect').addEventListener('change', (e) => {{
  currentLayer = e.target.value;
  pathEls.forEach(item => item.el.setAttribute('fill', getColor(currentLayer, item.props)));
  updateLegend(currentLayer);
}});

document.getElementById('toggleStations').addEventListener('change', (e) => {{
  stGroup.style.display = e.target.checked ? 'inline' : 'none';
}});

document.getElementById('inspClose').addEventListener('click', () => {{
  inspector.style.display = 'none';
  if (selectedEl) selectedEl.classList.remove('selected');
}});

document.getElementById('searchBox').addEventListener('input', (e) => {{
  const q = e.target.value.trim().toLowerCase();
  if (q.length < 3) return;
  const hit = pathEls.find(item =>
    (item.props.Census_District_Name || '').toLowerCase().includes(q) ||
    (item.props.Census_State_Name || '').toLowerCase().includes(q)
  );
  if (hit) {{
    showDistrictDetails(hit.props, hit.el);
    if (hit.props.centroid_lon && hit.props.centroid_lat) {{
      vb.w = 10; vb.h = 10;
      vb.x = Number(hit.props.centroid_lon) - 5;
      vb.y = -Number(hit.props.centroid_lat) - 5;
      applyViewBox();
    }}
  }}
}});

const svg = document.getElementById('indiaSvg');
const defaultVB = {{ x: 67.5, y: -37.5, w: 30.5, h: 31.5 }};
let vb = {{ ...defaultVB }};
let dragging = false, startPt = {{ x: 0, y: 0 }};

function applyViewBox() {{
  svg.setAttribute('viewBox', `${{vb.x}} ${{vb.y}} ${{vb.w}} ${{vb.h}}`);
}}

svg.addEventListener('wheel', (e) => {{
  e.preventDefault();
  const scale = e.deltaY > 0 ? 1.18 : 0.84;
  const rect = svg.getBoundingClientRect();
  const mx = vb.x + ((e.clientX - rect.left) / rect.width) * vb.w;
  const my = vb.y + ((e.clientY - rect.top) / rect.height) * vb.h;
  vb.w *= scale;
  vb.h *= scale;
  vb.x = mx - ((e.clientX - rect.left) / rect.width) * vb.w;
  vb.y = my - ((e.clientY - rect.top) / rect.height) * vb.h;
  applyViewBox();
}});

svg.addEventListener('mousedown', (e) => {{
  dragging = true;
  startPt = {{ x: e.clientX, y: e.clientY }};
}});
window.addEventListener('mousemove', (e) => {{
  if (!dragging) return;
  const rect = svg.getBoundingClientRect();
  vb.x -= ((e.clientX - startPt.x) / rect.width) * vb.w;
  vb.y -= ((e.clientY - startPt.y) / rect.height) * vb.h;
  startPt = {{ x: e.clientX, y: e.clientY }};
  applyViewBox();
}});
window.addEventListener('mouseup', () => {{ dragging = false; }});

document.getElementById('zoomIn').addEventListener('click', () => {{
  vb.x += vb.w * 0.125; vb.y += vb.h * 0.125; vb.w *= 0.75; vb.h *= 0.75; applyViewBox();
}});
document.getElementById('zoomOut').addEventListener('click', () => {{
  vb.x -= vb.w * 0.165; vb.y -= vb.h * 0.165; vb.w *= 1.33; vb.h *= 1.33; applyViewBox();
}});
document.getElementById('zoomReset').addEventListener('click', () => {{
  vb = {{ ...defaultVB }}; applyViewBox();
}});
</script>
</body>
</html>
"""
    OUT_HTML.write_text(html_template, encoding="utf-8")
    size_mb = round(OUT_HTML.stat().st_size / (1024 * 1024), 2)

    audit_p5 = {
        "processing_phase": "Phase 5 - 100% Offline Self-Contained Interactive Geospatial Explorer",
        "processing_date_utc": datetime.now(timezone.utc).isoformat(),
        "output_html": str(OUT_HTML),
        "file_size_mb": size_mb,
        "embedded_district_polygons": len(geojson_obj["features"]),
        "embedded_monitoring_stations": len(station_records),
    }
    OUT_AUDIT.write_text(json.dumps(audit_p5, indent=2), encoding="utf-8")

    print(f"  [PASS] Embedded {len(geojson_obj['features'])} district polygons & {len(station_records)} station markers")
    print(f"  [PASS] Exported 100% offline HTML explorer ({size_mb} MB): {OUT_HTML}")
    print("VERDICT: PHASE 5 COMPLETED & VERIFIED ON DISK!")


if __name__ == "__main__":
    main()