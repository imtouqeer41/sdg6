"""
V2 Pipeline Phase 4: Build Standalone AquaGuard AI Web Application & Complete ZIP.

Reads from outputs/v2_pipeline/ and audits/v2_phase1..3_audit.json.
Writes exclusively to:
  - aquaguard_app/
  - outputs/AquaGuard_AI_Complete_Project.zip
  - audits/v2_phase4_audit.json
"""

from __future__ import annotations

import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
V2_DIR = PROJECT_ROOT / "outputs" / "v2_pipeline"
AUDITS_DIR = PROJECT_ROOT / "audits"
APP_DIR = PROJECT_ROOT / "aquaguard_app"
APP_DATA_DIR = APP_DIR / "data"
APP_STATIC_DIR = APP_DIR / "static"
ZIP_OUT = PROJECT_ROOT / "outputs" / "AquaGuard_AI_Complete_Project.zip"
OUT_AUDIT = AUDITS_DIR / "v2_phase4_audit.json"


def round_coords_4(geom_dict: dict) -> dict:
    """Recursively round GeoJSON coordinates to 4 decimal places."""
    def _r(coords):
        if isinstance(coords[0], (int, float)):
            return [round(coords[0], 4), round(coords[1], 4)]
        return [_r(c) for c in coords]

    if "coordinates" in geom_dict and geom_dict["coordinates"]:
        geom_dict["coordinates"] = _r(geom_dict["coordinates"])
    return geom_dict


def build_web_data() -> dict:
    """Precompute lightweight JSON & GeoJSON assets in aquaguard_app/data/."""
    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Simplified GeoJSON (< 1.5 MB)
    gdf = gpd.read_file(V2_DIR / "districts_repaired_forensics.gpkg")
    gdf["State_Code"] = gdf["State_Code"].astype(str).str.strip().str.zfill(2)
    gdf["District_Code"] = gdf["District_Code"].astype(str).str.strip().str.zfill(3)

    gdf_simp = gdf[["State_Code", "District_Code", "Census_State_Name", "Census_District_Name", "geometry"]].copy()
    gdf_simp["geometry"] = gdf_simp["geometry"].simplify(0.015, preserve_topology=True)
    gj = json.loads(gdf_simp.to_json())
    for feat in gj["features"]:
        feat["geometry"] = round_coords_4(feat["geometry"])

    geojson_path = APP_DATA_DIR / "india_districts.geojson"
    geojson_path.write_text(json.dumps(gj, separators=(",", ":")), encoding="utf-8")
    gj_size_mb = geojson_path.stat().st_size / (1024.0 * 1024.0)
    assert gj_size_mb < 1.5, f"GeoJSON too large: {gj_size_mb:.2f} MB"

    # 2. Merged districts_master.json (640 districts)
    ml_records = json.loads((V2_DIR / "districts_multilingual_intelligence.json").read_text(encoding="utf-8"))
    for r in ml_records:
        r["State_Code"] = str(r["State_Code"]).strip().zfill(2)
        r["District_Code"] = str(r["District_Code"]).strip().zfill(3)
    master_path = APP_DATA_DIR / "districts_master.json"
    master_path.write_text(json.dumps(ml_records, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    # 3. Copy stations_lookup_2024.json and milp_siting_schedules.json
    shutil.copy2(V2_DIR / "stations_lookup_2024.json", APP_DATA_DIR / "stations_lookup_2024.json")
    shutil.copy2(V2_DIR / "milp_siting_schedules.json", APP_DATA_DIR / "milp_siting_schedules.json")

    # 4. Compact 364x364 SAR Leontief matrix JSON
    npz = np.load(V2_DIR / "sar_matrices.npz", allow_pickle=False)
    sar_leontief = {
        "rho": round(float(npz["rho"][0]), 4),
        "state_codes": [str(x).zfill(2) for x in npz["state_codes"].tolist()],
        "district_codes": [str(x).zfill(3) for x in npz["district_codes"].tolist()],
        "S_inv": np.round(npz["S_inv"], 3).tolist(),
    }
    (APP_DATA_DIR / "sar_leontief.json").write_text(
        json.dumps(sar_leontief, separators=(",", ":")), encoding="utf-8"
    )

    # 5. Compact audit_summary.json for Methodology & Viva Modal
    a1 = json.loads((AUDITS_DIR / "v2_phase1_audit.json").read_text(encoding="utf-8"))
    a2 = json.loads((AUDITS_DIR / "v2_phase2_audit.json").read_text(encoding="utf-8"))
    a3 = json.loads((AUDITS_DIR / "v2_phase3_audit.json").read_text(encoding="utf-8"))
    pareto_df = pd.read_csv(V2_DIR / "milp_siting_pareto.csv")
    cv_df = pd.read_csv(V2_DIR / "ml_cv_benchmark.csv")
    spatial_df = pd.read_csv(V2_DIR / "spatial_model_comparison.csv")

    audit_summary = {
        "parameter_inventory": a1["task1_parameter_inventory"],
        "fdr_lisa": a1["task2_fdr_lisa"],
        "spatial_models": json.loads(spatial_df.to_json(orient="records")),
        "lesage_pace": {
            "rho": a1["task3_spatial_benchmark_and_lesage_pace"]["sar_rho_4dec"],
            "direct": a1["task3_spatial_benchmark_and_lesage_pace"]["lesage_pace_direct_impact"],
            "indirect": a1["task3_spatial_benchmark_and_lesage_pace"]["lesage_pace_indirect_impact"],
            "total": a1["task3_spatial_benchmark_and_lesage_pace"]["lesage_pace_total_impact"],
            "true_ratio": a1["task3_spatial_benchmark_and_lesage_pace"]["true_total_to_direct_ratio"],
        },
        "maup_masked_count": a1["task4_maup_confidence_and_archetyping"]["maup_masked_districts_count"],
        "lower_confidence_states": a1["task4_maup_confidence_and_archetyping"]["lower_confidence_states_count"],
        "station_archetypes": a1["task4_maup_confidence_and_archetyping"]["station_archetype_counts"],
        "cv_benchmark": json.loads(cv_df.to_json(orient="records")),
        "aoa_counts": a2["unmonitored_aoa_counts"],
        "aoa_di_threshold": a2["aoa_di_threshold"],
        "milp_pareto": json.loads(pareto_df.to_json(orient="records")),
        "irrigation_tiers": a3["irrigation_tier_counts"],
        "health_tiers": a3["health_risk_tier_counts"],
    }
    (APP_DATA_DIR / "audit_summary.json").write_text(
        json.dumps(audit_summary, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )

    return {
        "geojson_size_mb": round(gj_size_mb, 3),
        "districts_count": len(ml_records),
        "stations_count": len(json.loads((APP_DATA_DIR / "stations_lookup_2024.json").read_text(encoding="utf-8"))),
    }


APP_PY_SOURCE = '''"""
AquaGuard AI — Zero-Dependency Python Backend Server
Serves static frontend and REST API on http://127.0.0.1:8050 (or --port).
"""

from __future__ import annotations

import argparse
import json
import math
import mimetypes
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
STATIC_DIR = APP_DIR / "static"

DISTRICTS_LIST = json.loads((DATA_DIR / "districts_master.json").read_text(encoding="utf-8"))
DISTRICTS_MAP = {
    (str(d["State_Code"]).zfill(2), str(d["District_Code"]).zfill(3)): d
    for d in DISTRICTS_LIST
}
STATIONS_LIST = json.loads((DATA_DIR / "stations_lookup_2024.json").read_text(encoding="utf-8"))


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r1, l1, r2, l2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dlat = r2 - r1
    dlon = l2 - l1
    a = math.sin(dlat / 2.0) ** 2 + math.cos(r1) * math.cos(r2) * math.sin(dlon / 2.0) ** 2
    return 6371.0088 * 2.0 * math.asin(math.sqrt(min(1.0, max(0.0, a))))


def find_nearest_station(lat: float, lon: float) -> tuple[dict, float]:
    best_st = STATIONS_LIST[0]
    best_d = float("inf")
    for st in STATIONS_LIST:
        d = haversine_km(lat, lon, float(st["lat"]), float(st["lon"]))
        if d < best_d:
            best_d = d
            best_st = st
    return best_st, round(best_d, 2)


class AquaGuardHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return

    def _send_json(self, payload: dict | list, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(404, "File not found")
            return
        mime, _ = mimetypes.guess_type(str(path))
        if path.suffix == ".geojson":
            mime = "application/geo+json"
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/health":
            mon = sum(1 for d in DISTRICTS_LIST if d.get("wqi_2024") is not None)
            self._send_json({
                "status": "ok",
                "districts": len(DISTRICTS_LIST),
                "monitored_districts": mon,
                "unmonitored_districts": len(DISTRICTS_LIST) - mon,
                "active_stations_2024": len(STATIONS_LIST),
            })
            return

        if path.startswith("/api/district/"):
            parts = [p for p in path.split("/") if p]
            if len(parts) == 4:
                sc, dc = parts[2].zfill(2), parts[3].zfill(3)
                rec = DISTRICTS_MAP.get((sc, dc))
                if rec:
                    self._send_json(rec)
                    return
            self._send_json({"error": "District not found"}, status=404)
            return

        if path == "/api/nearest-station":
            qs = parse_qs(parsed.query)
            try:
                lat = float(qs.get("lat", ["20.5937"])[0])
                lon = float(qs.get("lon", ["78.9629"])[0])
            except ValueError:
                self._send_json({"error": "Invalid lat/lon"}, status=400)
                return
            st, dist_km = find_nearest_station(lat, lon)
            self._send_json({
                "query_lat": lat,
                "query_lon": lon,
                "distance_km": dist_km,
                "station": st,
            })
            return

        if path.startswith("/data/"):
            rel = path[len("/data/"):]
            target = (DATA_DIR / rel).resolve()
            if target.parent == DATA_DIR.resolve():
                self._send_file(target)
                return
            self.send_error(403, "Forbidden")
            return

        if path == "/" or path == "":
            self._send_file(STATIC_DIR / "index.html")
            return

        rel_static = path.lstrip("/")
        target = (STATIC_DIR / rel_static).resolve()
        if str(target).startswith(str(STATIC_DIR.resolve())):
            self._send_file(target)
            return
        self.send_error(404, "Not found")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/complaint-report":
            self._send_json({"error": "Endpoint not found"}, status=404)
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON"}, status=400)
            return

        lat = float(body.get("lat", 20.5937))
        lon = float(body.get("lon", 78.9629))
        concern = str(body.get("concern_type", "Sewage Discharge")).strip()
        notes = str(body.get("notes", "")).strip() or "No additional field notes provided."
        observer = str(body.get("observer_name", "Citizen Reporter")).strip() or "Citizen Reporter"

        st, dist_km = find_nearest_station(lat, lon)
        sc = str(body.get("state_code", st["State_Code"])).zfill(2)
        dc = str(body.get("district_code", st["District_Code"])).zfill(3)
        dist_rec = DISTRICTS_MAP.get((sc, dc), {})

        payload = {
            "report_id": f"AQG-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "spcb_authority": {
                "acronym": dist_rec.get("spcb_acronym", st.get("spcb_acronym", "CPCB")),
                "name": dist_rec.get("spcb_name", st.get("spcb_name", "Central Pollution Control Board")),
                "state": dist_rec.get("Census_State_Name", st.get("state_name", "")),
                "district": dist_rec.get("Census_District_Name", st.get("district_name", "")),
            },
            "citizen_field_observation": {
                "verification_status": "UNVERIFIED CITIZEN FIELD OBSERVATION",
                "observer_name": observer,
                "coordinates": {"lat": round(lat, 4), "lon": round(lon, 4)},
                "observed_concern": concern,
                "field_notes": notes,
            },
            "cpcb_laboratory_reference": {
                "verification_status": "OFFICIAL CPCB NWMP 2024 LABORATORY RECORD",
                "nearest_station_code": st["station_code"],
                "nearest_station_name": st["station_name"],
                "river_name": st["river_name"],
                "distance_km": dist_km,
                "wqi_score": st["wqi_score"],
                "do_mgl": st["do_mgl"],
                "bod_mgl": st["bod_mgl"],
                "ph": st["ph"],
                "fc_mpn": st["fc_mpn"],
                "ec_umhos": st["ec_umhos"],
                "bathing_compliant": st["bathing_compliant"],
                "pollution_archetype": st["pollution_archetype"],
            },
        }
        self._send_json(payload, status=200)


def main() -> None:
    parser = argparse.ArgumentParser(description="AquaGuard AI Backend Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), AquaGuardHandler)
    print(f"AquaGuard AI server running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Shutting down AquaGuard AI server.")
        server.server_close()


if __name__ == "__main__":
    main()
'''


INDEX_HTML = '''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>India SDG 6 Water Quality &amp; Monitoring Equity Gap Analyzer</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <link rel="stylesheet" href="styles.css" />
</head>
<body class="theme-dark">
  <header class="topbar">
    <div class="brand-group">
      <button id="drawerToggle" class="hamburger-btn" aria-label="Toggle Navigation" title="Navigation Menu">&#9776;</button>
      <div class="brand">
        <span class="brand-dot" aria-hidden="true"></span>
        <div>
          <h1>India SDG 6 Water Quality &amp; Monitoring Equity Gap Analyzer</h1>
          <p>National Surface Water Monitoring Disparity, Spatial Risk Forecasting &amp; Network Optimization</p>
        </div>
      </div>
    </div>
    <div class="topbar-actions">
      <button id="themeToggle" class="btn-outline" aria-label="Toggle Dark / Light Theme">Light</button>
    </div>
  </header>

  <div class="app-shell">
    <!-- LEFT COLLAPSIBLE NAVIGATION DRAWER -->
    <aside id="navDrawer" class="nav-drawer" aria-label="Primary Navigation">
      <div class="drawer-section-label">CORE EQUITY &amp; AI MODULES</div>
      <nav class="drawer-nav">
        <button class="drawer-item active" data-view="view-home">
          <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 10.5 12 3l9 7.5V21a1 1 0 0 1-1 1h-5v-6H9v6H4a1 1 0 0 1-1-1z"/></svg>
          <span>Home — National Gap Overview</span>
        </button>
        <button class="drawer-item" data-view="view-gap-map">
          <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2"><polygon points="1 6 8 3 16 6 23 3 23 18 16 21 8 18 1 21 1 6"/><line x1="8" y1="3" x2="8" y2="18"/><line x1="16" y1="6" x2="16" y2="21"/></svg>
          <span>Monitoring Equity Gap Map</span>
        </button>
        <button class="drawer-item" data-view="view-forecaster">
          <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2C8 7 6 10.5 6 14a6 6 0 0 0 12 0c0-3.5-2-7-6-12z"/></svg>
          <span>AI Unmonitored Risk Forecaster</span>
        </button>
        <button class="drawer-item" data-view="view-optimizer">
          <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="3"/><line x1="12" y1="2" x2="12" y2="5"/><line x1="12" y1="19" x2="12" y2="22"/></svg>
          <span>Gap-Closure Station Optimizer</span>
        </button>
      </nav>

      <div class="drawer-divider"></div>
      <div class="drawer-section-label">SUPPORTING FIELD MODULES</div>
      <div id="supportingModulesSlot" class="drawer-nav"></div>
    </aside>

    <main class="views-container">
      <!-- VIEW 1: HOME — NATIONAL GAP OVERVIEW (STRICTLY ZERO BUTTONS) -->
      <section id="view-home" class="view active">
        <div class="exec-header card">
          <div class="exec-title-row">
            <div>
              <span class="gov-kicker">CENTRAL POLLUTION CONTROL BOARD (CPCB) &bull; NWMP 2024 NATIONAL ASSESSMENT</span>
              <h2>National Surface Water Monitoring Coverage &amp; Equity Gap Summary</h2>
            </div>
            <span class="status-pill">Baseline Year: 2024 &bull; All-India District Coverage</span>
          </div>
        </div>

        <div class="kpi-row-5">
          <div class="kpi-card">
            <span class="kpi-val">640</span>
            <span class="kpi-lbl">640 Total Districts</span>
          </div>
          <div class="kpi-card kpi-monitored">
            <span class="kpi-val">368</span>
            <span class="kpi-lbl">368 Monitored Districts (57.5%)</span>
          </div>
          <div class="kpi-card kpi-gap">
            <span class="kpi-val">272</span>
            <span class="kpi-lbl">272 Unmonitored Gap Districts (42.5% Blind Spot)</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-val">1,402</span>
            <span class="kpi-lbl">1,402 Active CPCB Stations</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-val">37</span>
            <span class="kpi-lbl">37 State Pollution Control Boards</span>
          </div>
        </div>

        <div class="home-two-col">
          <div class="card home-panel">
            <div class="card-head">
              <h3>Top 10 States with Largest Unmonitored District Gap</h3>
              <span class="hint">Unmonitored vs. Monitored Districts</span>
            </div>
            <div class="chart-box">
              <canvas id="homeGapChart"></canvas>
            </div>
          </div>

          <div class="card home-panel">
            <div class="card-head">
              <h3>National Water Quality &amp; Gap Breakdown</h3>
              <span class="hint">2024 CPCB Measured &amp; AI-Estimated Coverage</span>
            </div>
            <div class="table-wrap">
              <table class="data-table summary-table">
                <thead>
                  <tr>
                    <th>Water Quality / Monitoring Tier</th>
                    <th>WQI Range</th>
                    <th class="num">Districts</th>
                    <th class="num">Share (of 640)</th>
                  </tr>
                </thead>
                <tbody id="homeBreakdownBody"></tbody>
              </table>
            </div>
          </div>
        </div>
      </section>

      <!-- VIEW 2: MONITORING EQUITY GAP & HOTSPOTS MAP -->
      <section id="view-gap-map" class="view">
        <div class="split-map-layout">
          <aside class="side-controls">
            <div class="card">
              <h3>Map Layers</h3>
              <div class="radio-group">
                <label><input type="radio" name="hotspotLayer" value="gap" checked /> Monitoring Equity Gap (368 Monitored vs. 272 Unmonitored Blind Spots)</label>
                <label><input type="radio" name="hotspotLayer" value="wqi" /> 2024 Water Quality Index (WQI)</label>
                <label><input type="radio" name="hotspotLayer" value="hotspots" /> Confirmed Pollution Hotspots</label>
                <label><input type="radio" name="hotspotLayer" value="localized" /> Localized River Hotspots (134 Districts)</label>
              </div>
              <div class="layer-divider"></div>
              <label class="checkbox-row"><input type="checkbox" id="toggleStations" /> 1,402 Station Pollution Source Types</label>
            </div>

            <div class="card">
              <h3>Timeline Snapshot</h3>
              <div class="timeline-btns">
                <button class="tl-btn" data-yr="2019">2019</button>
                <button class="tl-btn" data-yr="2022">2022</button>
                <button class="tl-btn active" data-yr="2024">2024</button>
                <button class="tl-btn" data-yr="ai">AI Forecast</button>
              </div>
            </div>

            <div class="card">
              <h3>Regional Cleanup Impact Simulator</h3>
              <label for="shockSlider">Local Pollution Reduction: <strong id="shockLabel">0%</strong></label>
              <input type="range" id="shockSlider" min="-30" max="0" step="10" value="0" />
              <p class="hint">Click any monitored district on the map, then adjust reduction (-10% to -30%) to estimate downstream &amp; neighboring WQI improvement.</p>
              <div id="hotspotSelectedInfo" class="sim-readout">Click a district on the map to simulate regional cleanup impact.</div>
            </div>
          </aside>

          <div class="full-map-wrap">
            <div id="hotspotsMap" class="full-map"></div>
            <div class="map-legend" id="hotspotsLegend"></div>
          </div>
        </div>
      </section>

      <!-- VIEW 3: AI UNMONITORED RISK FORECASTER -->
      <section id="view-forecaster" class="view">
        <div class="card forecaster-controls">
          <div class="control-row">
            <div class="field-grp">
              <label for="fcState">State / UT</label>
              <select id="fcState"></select>
            </div>
            <div class="field-grp">
              <label for="fcDistrict">District</label>
              <select id="fcDistrict"></select>
            </div>
            <div class="filter-toggle-grp" role="group" aria-label="District Coverage Filter">
              <button id="filterAllBtn" class="filter-btn active" data-filter="all">All 640 Districts</button>
              <button id="filterGapBtn" class="filter-btn" data-filter="unmonitored">272 Unmonitored Gap Districts Only</button>
            </div>
          </div>
        </div>

        <div class="card dist-banner-card">
          <div class="dist-header">
            <div>
              <h2 id="fcTitle">Select a District</h2>
              <p id="fcSubtitle" class="hint">—</p>
            </div>
            <div class="wqi-pill-wrap">
              <span id="fcModeBadge" class="mode-badge">—</span>
              <div class="wqi-badge" id="fcWqiBadge">—</div>
            </div>
          </div>
          <div class="badges-row" id="fcBadges"></div>
        </div>

        <!-- UNMONITORED GAP DISTRICT MODE -->
        <div id="unmonitoredPanel" class="forecaster-mode-panel hidden">
          <div class="kpi-row-3">
            <div class="card metric-card">
              <span class="metric-lbl">AI-Predicted 2024 WQI</span>
              <span class="metric-val" id="fcPredWqi">—</span>
              <span class="hint" id="fcPredTier">—</span>
            </div>
            <div class="card metric-card">
              <span class="metric-lbl">90% Prediction Interval</span>
              <span class="metric-val" id="fcPredInterval">—</span>
              <span class="hint">Estimated uncertainty range around forecast</span>
            </div>
            <div class="card metric-card">
              <span class="metric-lbl">Prediction Confidence Tier</span>
              <span class="metric-val" id="fcConfTier">—</span>
              <span class="hint">Based on similarity to monitored districts</span>
            </div>
          </div>

          <div class="forecaster-two-col">
            <div class="card">
              <h3>Top 3 Structural Risk Drivers</h3>
              <p class="hint">Primary demographic, geographic, and hydrological factors driving the AI risk forecast for this unmonitored district.</p>
              <ul id="fcDriversList" class="drivers-list"></ul>
            </div>

            <div class="card">
              <div class="card-head">
                <h3>Nearest Reference CPCB Station</h3>
                <span id="fcNearestDist" class="mini-badge">—</span>
              </div>
              <div id="fcNearestDetails" class="nearest-box"></div>
            </div>
          </div>
        </div>

        <!-- MONITORED DISTRICT MODE -->
        <div id="monitoredPanel" class="forecaster-mode-panel hidden">
          <div class="forecaster-two-col">
            <div class="card">
              <div class="card-head">
                <h3>Measured 2024 CPCB Water Quality Parameters</h3>
                <span id="fcMeasuredTag" class="hint">—</span>
              </div>
              <div id="fcParamGrid" class="param-grid"></div>
            </div>

            <div class="card">
              <h3>Dominant Pollution Source Profile</h3>
              <div id="fcSourceProfile" class="source-profile-box"></div>
            </div>
          </div>

          <div class="card">
            <h3 id="fcStationsTitle">Active CPCB Monitoring Stations</h3>
            <div class="table-scroll">
              <table class="data-table">
                <thead>
                  <tr>
                    <th>Code</th>
                    <th>Station &amp; River</th>
                    <th>WQI</th>
                    <th>DO (mg/L)</th>
                    <th>BOD (mg/L)</th>
                    <th>pH</th>
                    <th>EC (µmhos/cm)</th>
                    <th>Source Profile</th>
                  </tr>
                </thead>
                <tbody id="fcStationsBody"></tbody>
              </table>
            </div>
          </div>
        </div>
      </section>

      <!-- VIEW 4: GAP-CLOSURE STATION OPTIMIZER -->
      <section id="view-optimizer" class="view">
        <div class="planner-layout">
          <div class="planner-left">
            <div class="card">
              <h3>Expansion Parameters</h3>
              <label for="budgetSlider">New Station Budget: <strong id="budgetVal">15</strong> stations</label>
              <input type="range" id="budgetSlider" min="5" max="50" step="1" value="15" />
              <label for="alphaSlider">Efficiency vs. Equity Priority: <strong id="alphaVal">0.50</strong></label>
              <input type="range" id="alphaSlider" min="0" max="1" step="0.25" value="0.5" />
              <p class="hint">0.00 prioritizes population exposure; 1.00 prioritizes underserved equity gap districts.</p>
            </div>

            <div class="card">
              <h3>Coverage Gain (Optimized Network vs. Standard Ranking)</h3>
              <canvas id="paretoChart" height="175"></canvas>
            </div>

            <div class="card">
              <h3>Ranked Priority Unmonitored Districts</h3>
              <div class="table-scroll">
                <table class="data-table">
                  <thead>
                    <tr>
                      <th>#</th>
                      <th>District</th>
                      <th>State</th>
                      <th>Est. WQI</th>
                      <th>Confidence</th>
                    </tr>
                  </thead>
                  <tbody id="plannerTableBody"></tbody>
                </table>
              </div>
            </div>
          </div>

          <div class="full-map-wrap">
            <div id="plannerMap" class="full-map"></div>
            <div class="map-legend">
              <strong>Gap-Closure Network Map</strong><br/>
              <span class="leg-dot leg-new"></span> Optimal New Station &nbsp;|&nbsp;
              <span class="leg-dot leg-existing"></span> Existing CPCB Station (1,402)
            </div>
          </div>
        </div>
      </section>
    </main>
  </div>

  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
  <script src="app.js"></script>
</body>
</html>
'''


STYLES_CSS = '''* { box-sizing: border-box; margin: 0; padding: 0; }
:root {
  --bg: #0b1220;
  --panel: #111a2e;
  --card: #16223b;
  --border: #253659;
  --text: #e6eef8;
  --muted: #93a4c3;
  --accent: #38bdf8;
  --accent-ink: #06121e;
  --success: #22c55e;
  --warn: #eab308;
  --high: #f97316;
  --danger: #ef4444;
  --legend-bg: rgba(17, 26, 46, 0.92);
  --legend-text: #e6eef8;
}
body.theme-light {
  --bg: #f1f5f9;
  --panel: #ffffff;
  --card: #ffffff;
  --border: #cbd5e1;
  --text: #0f172a;
  --muted: #475569;
  --accent: #0284c7;
  --accent-ink: #ffffff;
  --legend-bg: rgba(255, 255, 255, 0.94);
  --legend-text: #0f172a;
}

body {
  font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  background: var(--bg);
  color: var(--text);
  min-height: 100vh;
  display: flex;
  flex-direction: column;
}

/* TOP HEADER */
.topbar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 10px 18px;
  background: var(--panel);
  border-bottom: 1px solid var(--border);
  gap: 12px;
  position: sticky;
  top: 0;
  z-index: 1200;
}
.brand-group { display: flex; align-items: center; gap: 12px; min-width: 0; }
.hamburger-btn {
  background: var(--card);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 6px;
  width: 38px;
  height: 38px;
  font-size: 1.2rem;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.hamburger-btn:hover { border-color: var(--accent); color: var(--accent); }
.brand { display: flex; align-items: center; gap: 10px; min-width: 0; }
.brand-dot {
  width: 11px;
  height: 11px;
  border-radius: 50%;
  background: var(--accent);
  box-shadow: 0 0 10px var(--accent);
  flex-shrink: 0;
}
.brand h1 { font-size: 1.02rem; font-weight: 700; line-height: 1.25; }
.brand p { font-size: 0.74rem; color: var(--muted); line-height: 1.3; }
.topbar-actions { display: flex; align-items: center; gap: 8px; flex-shrink: 0; }

.btn-outline {
  border-radius: 6px;
  padding: 7px 14px;
  cursor: pointer;
  font-size: 0.8rem;
  font-weight: 600;
  border: 1px solid var(--border);
  background: var(--card);
  color: var(--text);
}
.btn-outline:hover { border-color: var(--accent); color: var(--accent); }

/* APP SHELL & COLLAPSIBLE DRAWER */
.app-shell { flex: 1; display: flex; min-height: 0; }
.nav-drawer {
  width: 270px;
  background: var(--panel);
  border-right: 1px solid var(--border);
  padding: 14px 12px;
  display: flex;
  flex-direction: column;
  gap: 8px;
  transition: width 0.2s ease, padding 0.2s ease, opacity 0.2s ease;
  overflow: hidden;
  flex-shrink: 0;
}
.nav-drawer.collapsed { width: 0; padding: 14px 0; border-right: none; opacity: 0; }
.drawer-section-label {
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  color: var(--muted);
  padding: 4px 10px;
  text-transform: uppercase;
  white-space: nowrap;
}
.drawer-nav { display: flex; flex-direction: column; gap: 4px; }
.drawer-divider { height: 1px; background: var(--border); margin: 10px 6px; }
.drawer-item {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 10px 12px;
  border-radius: 8px;
  border: none;
  background: transparent;
  color: var(--muted);
  font-size: 0.82rem;
  font-weight: 600;
  cursor: pointer;
  text-align: left;
  white-space: nowrap;
}
.drawer-item svg { flex-shrink: 0; }
.drawer-item:hover { background: var(--card); color: var(--text); }
.drawer-item.active { background: var(--accent); color: var(--accent-ink); }

/* MAIN VIEWS */
.views-container { flex: 1; padding: 16px 20px; display: flex; flex-direction: column; min-width: 0; }
.view { display: none; flex-direction: column; gap: 14px; flex: 1; }
.view.active { display: flex; }
.card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 14px 16px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.card h2, .card h3 { font-size: 0.96rem; font-weight: 700; }
.card-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; }
.hint { font-size: 0.76rem; color: var(--muted); line-height: 1.4; }
.hidden { display: none !important; }
label { font-size: 0.76rem; color: var(--muted); }
select, input[type="text"], input[type="number"] {
  width: 100%;
  background: var(--bg);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 7px 9px;
  font-size: 0.82rem;
}

/* HOME EXECUTIVE OVERVIEW */
.exec-header { background: var(--panel); padding: 16px 18px; }
.exec-title-row { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }
.gov-kicker {
  display: block;
  font-size: 0.7rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  color: var(--accent);
  margin-bottom: 4px;
}
.exec-header h2 { font-size: 1.18rem; font-weight: 800; }
.status-pill {
  font-size: 0.75rem;
  font-weight: 600;
  color: var(--muted);
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 999px;
  padding: 5px 12px;
}

.kpi-row-5 { display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; }
.kpi-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 14px 16px;
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.kpi-val { font-size: 1.6rem; font-weight: 800; color: var(--accent); line-height: 1.1; }
.kpi-monitored .kpi-val { color: var(--success); }
.kpi-gap .kpi-val { color: var(--high); }
.kpi-lbl { font-size: 0.78rem; color: var(--muted); font-weight: 600; line-height: 1.35; }

.home-two-col { display: grid; grid-template-columns: 1.15fr 1fr; gap: 14px; flex: 1; }
.home-panel { min-height: 360px; }
.chart-box { position: relative; flex: 1; min-height: 300px; }
.table-wrap { overflow-x: auto; }
.summary-table th { font-size: 0.75rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.03em; padding: 8px 8px; }
.summary-table td { padding: 10px 8px; font-size: 0.82rem; }
.summary-table .num { text-align: right; font-variant-numeric: tabular-nums; }
.tier-dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 7px; vertical-align: middle; }
.row-highlight { background: rgba(249, 115, 22, 0.1); font-weight: 700; }

/* MAP VIEWS (GAP MAP & OPTIMIZER) */
.split-map-layout, .planner-layout {
  display: grid;
  grid-template-columns: 320px 1fr;
  gap: 14px;
  flex: 1;
  min-height: 580px;
}
.planner-layout { grid-template-columns: 420px 1fr; }
.side-controls, .planner-left { display: flex; flex-direction: column; gap: 12px; }
.radio-group { display: flex; flex-direction: column; gap: 7px; }
.radio-group label, .checkbox-row {
  display: flex;
  align-items: flex-start;
  gap: 8px;
  color: var(--text);
  font-size: 0.8rem;
  line-height: 1.35;
  cursor: pointer;
}
.radio-group input, .checkbox-row input { margin-top: 2px; flex-shrink: 0; }
.layer-divider { height: 1px; background: var(--border); margin: 4px 0; }
.timeline-btns { display: grid; grid-template-columns: repeat(4, 1fr); gap: 5px; }
.tl-btn {
  background: var(--bg);
  color: var(--muted);
  border: 1px solid var(--border);
  border-radius: 5px;
  padding: 6px 3px;
  font-size: 0.75rem;
  font-weight: 600;
  cursor: pointer;
}
.tl-btn.active { background: var(--accent); color: var(--accent-ink); border-color: var(--accent); }
.sim-readout {
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 8px 10px;
  font-size: 0.76rem;
  color: var(--text);
  line-height: 1.45;
}

.full-map-wrap {
  position: relative;
  min-height: 580px;
  border-radius: 10px;
  overflow: hidden;
  border: 1px solid var(--border);
}
.full-map { width: 100%; height: 100%; min-height: 580px; background: var(--bg); }
.map-legend {
  position: absolute;
  bottom: 14px;
  left: 14px;
  z-index: 900;
  background: var(--legend-bg);
  color: var(--legend-text);
  padding: 9px 12px;
  border-radius: 8px;
  font-size: 0.75rem;
  line-height: 1.5;
  border: 1px solid var(--border);
  max-width: 360px;
}
.leg-dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }
.leg-new { background: #0284c7; border: 1.5px solid #ffffff; }
.leg-existing { background: #94a3b8; }

/* AI UNMONITORED RISK FORECASTER */
.control-row { display: flex; gap: 12px; align-items: flex-end; flex-wrap: wrap; }
.field-grp { flex: 1; min-width: 200px; display: flex; flex-direction: column; gap: 4px; }
.filter-toggle-grp { display: flex; border: 1px solid var(--border); border-radius: 6px; overflow: hidden; }
.filter-btn {
  background: var(--bg);
  color: var(--muted);
  border: none;
  padding: 8px 12px;
  font-size: 0.78rem;
  font-weight: 600;
  cursor: pointer;
}
.filter-btn.active { background: var(--accent); color: var(--accent-ink); }

.dist-header { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }
.wqi-pill-wrap { display: flex; align-items: center; gap: 10px; }
.mode-badge {
  font-size: 0.74rem;
  font-weight: 700;
  padding: 5px 10px;
  border-radius: 999px;
  background: var(--bg);
  border: 1px solid var(--border);
  color: var(--accent);
}
.wqi-badge {
  min-width: 68px;
  text-align: center;
  padding: 7px 12px;
  border-radius: 8px;
  font-weight: 800;
  font-size: 1.15rem;
  background: var(--bg);
  border: 1px solid var(--border);
}
.badges-row { display: flex; flex-wrap: wrap; gap: 6px; }
.mini-badge {
  font-size: 0.72rem;
  padding: 3px 9px;
  border-radius: 999px;
  background: var(--bg);
  border: 1px solid var(--border);
  color: var(--accent);
  font-weight: 600;
}

.forecaster-mode-panel { display: flex; flex-direction: column; gap: 14px; }
.kpi-row-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
.metric-card { gap: 4px; }
.metric-lbl { font-size: 0.75rem; color: var(--muted); font-weight: 600; text-transform: uppercase; letter-spacing: 0.03em; }
.metric-val { font-size: 1.4rem; font-weight: 800; color: var(--text); }
.forecaster-two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }

.drivers-list { list-style: none; display: flex; flex-direction: column; gap: 8px; margin-top: 4px; }
.drivers-list li {
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 9px 12px;
  font-size: 0.82rem;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
}
.driver-rank { font-weight: 800; color: var(--accent); margin-right: 6px; }
.nearest-box {
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px;
  font-size: 0.82rem;
  line-height: 1.55;
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.param-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
.param-box {
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 9px 10px;
  display: flex;
  flex-direction: column;
  gap: 3px;
}
.param-lbl { font-size: 0.7rem; color: var(--muted); }
.param-val { font-size: 0.95rem; font-weight: 800; color: var(--text); }
.source-profile-box {
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px;
  font-size: 0.84rem;
  line-height: 1.55;
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.table-scroll { max-height: 240px; overflow-y: auto; }
.data-table { width: 100%; border-collapse: collapse; font-size: 0.78rem; }
.data-table th, .data-table td { border-bottom: 1px solid var(--border); padding: 6px 7px; text-align: left; }

@media (max-width: 1100px) {
  .kpi-row-5 { grid-template-columns: repeat(2, 1fr); }
  .home-two-col, .forecaster-two-col, .split-map-layout, .planner-layout, .kpi-row-3 { grid-template-columns: 1fr; }
}
'''


APP_JS = r'''let districtsData = [];
let districtsByKey = {};
let stationsData = [];
let milpSchedules = {};
let sarLeontief = {};
let auditSummary = {};

let isDark = true;
let currentLayer = "gap";
let currentTimeline = "2024";
let currentShock = 0;
let selectedKey = null;
let forecasterFilter = "all";

let indiaBounds = null;
let hotspotsMap = null;
let hotspotsTileLayer = null;
let hotspotsLayer = null;
let stationLayer = null;

let plannerMap = null;
let plannerTileLayer = null;
let plannerExistingLayer = null;
let plannerNewLayer = null;

let homeGapChart = null;
let paretoChart = null;

const ESRI_DARK = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}";
const ESRI_LIGHT = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}";

function keyOf(sc, dc) {
  return `${String(sc).padStart(2, "0")}_${String(dc).padStart(3, "0")}`;
}

function wqiColor(v) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "#334155";
  const n = Number(v);
  if (n <= 50) return "#22c55e";
  if (n <= 80) return "#eab308";
  if (n <= 120) return "#f97316";
  return "#ef4444";
}

function wqiTierLabel(v) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "No Data";
  const n = Number(v);
  if (n <= 50) return "Compliant (≤ 50)";
  if (n <= 80) return "Moderate Risk (51–80)";
  if (n <= 120) return "High Risk (81–120)";
  return "Critical Risk (> 120)";
}

function cleanConfidenceLabel(tier) {
  if (!tier) return "Moderate Confidence";
  if (tier.startsWith("High")) return "High Confidence";
  if (tier.startsWith("Moderate")) return "Moderate Confidence";
  return "Low Confidence";
}

function createBasemapLayer(dark) {
  return L.tileLayer(dark ? ESRI_DARK : ESRI_LIGHT, {
    attribution: "Tiles &copy; Esri",
    maxZoom: dark ? 9 : 12,
  });
}

function syncMapBasemaps() {
  if (hotspotsMap) {
    if (hotspotsTileLayer) hotspotsTileLayer.remove();
    hotspotsTileLayer = createBasemapLayer(isDark).addTo(hotspotsMap);
    hotspotsTileLayer.bringToBack();
    if (isDark && hotspotsMap.getZoom() > 9) hotspotsMap.setZoom(9);
  }
  if (plannerMap) {
    if (plannerTileLayer) plannerTileLayer.remove();
    plannerTileLayer = createBasemapLayer(isDark).addTo(plannerMap);
    plannerTileLayer.bringToBack();
    if (isDark && plannerMap.getZoom() > 9) plannerMap.setZoom(9);
  }
}

function chartColors() {
  return isDark
    ? { text: "#93a4c3", grid: "rgba(147, 164, 195, 0.14)" }
    : { text: "#475569", grid: "rgba(71, 85, 105, 0.14)" };
}

/* =========================================================================
   VIEW 1: HOME — NATIONAL GAP OVERVIEW
   ========================================================================= */
function renderHomeOverview() {
  const byState = {};
  districtsData.forEach(d => {
    const st = d.Census_State_Name;
    if (!byState[st]) byState[st] = { state: st, monitored: 0, unmonitored: 0 };
    if (d.wqi_2024 !== null && d.wqi_2024 !== undefined) byState[st].monitored += 1;
    else byState[st].unmonitored += 1;
  });

  const top10 = Object.values(byState)
    .sort((a, b) => b.unmonitored - a.unmonitored || b.monitored - a.monitored)
    .slice(0, 10);

  const cc = chartColors();
  const ctx = document.getElementById("homeGapChart").getContext("2d");
  if (homeGapChart) homeGapChart.destroy();
  homeGapChart = new Chart(ctx, {
    type: "bar",
    data: {
      labels: top10.map(r => r.state),
      datasets: [
        {
          label: "Unmonitored Gap Districts",
          data: top10.map(r => r.unmonitored),
          backgroundColor: "#f97316",
          borderRadius: 3,
        },
        {
          label: "Monitored Districts",
          data: top10.map(r => r.monitored),
          backgroundColor: "#22c55e",
          borderRadius: 3,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: cc.text, boxWidth: 12 } },
      },
      scales: {
        x: {
          stacked: true,
          ticks: { color: cc.text },
          grid: { color: cc.grid },
          title: { display: true, text: "Number of Districts", color: cc.text },
        },
        y: {
          stacked: true,
          ticks: { color: cc.text, font: { size: 11 } },
          grid: { display: false },
        },
      },
    },
  });

  const total = districtsData.length || 640;
  let compliant = 0;
  let moderate = 0;
  let high = 0;
  let critical = 0;
  let unmonHighRisk = 0;

  districtsData.forEach(d => {
    const w = d.effective_wqi_2024;
    if (w !== null && w !== undefined) {
      if (w <= 50) compliant += 1;
      else if (w <= 80) moderate += 1;
      else if (w <= 120) high += 1;
      else critical += 1;
    }
    if ((d.wqi_2024 === null || d.wqi_2024 === undefined) && d.pred_wqi_2024 !== null && d.pred_wqi_2024 > 80) {
      unmonHighRisk += 1;
    }
  });

  const pct = n => `${((n / total) * 100).toFixed(1)}%`;
  const rows = [
    { label: "Compliant", range: "≤ 50 WQI", count: compliant, color: "#22c55e", highlight: false },
    { label: "Moderate", range: "51 – 80 WQI", count: moderate, color: "#eab308", highlight: false },
    { label: "High", range: "81 – 120 WQI", count: high, color: "#f97316", highlight: false },
    { label: "Critical", range: "> 120 WQI", count: critical, color: "#ef4444", highlight: false },
    {
      label: "Unmonitored High-Risk Forecast",
      range: "> 80 AI WQI",
      count: unmonHighRisk,
      color: "#f97316",
      highlight: true,
    },
  ];

  document.getElementById("homeBreakdownBody").innerHTML = rows
    .map(
      r => `<tr class="${r.highlight ? "row-highlight" : ""}">
        <td><span class="tier-dot" style="background:${r.color}"></span>${r.label}</td>
        <td>${r.range}</td>
        <td class="num">${r.count}</td>
        <td class="num">${pct(r.count)}</td>
      </tr>`
    )
    .join("");
}

/* =========================================================================
   VIEW 2: MONITORING EQUITY GAP & HOTSPOTS MAP
   ========================================================================= */
function getDisplayWqi(d) {
  if (!d) return null;
  let base =
    currentTimeline === "2019"
      ? d.wqi_2019
      : currentTimeline === "2022"
      ? d.wqi_2022
      : currentTimeline === "ai"
      ? d.pred_wqi_2024 ?? d.wqi_2024
      : d.effective_wqi_2024;

  if (base !== null && base !== undefined && currentShock < 0 && selectedKey && sarLeontief.S_inv) {
    const idxMap = sarLeontief.indexMap;
    const srcIdx = idxMap[selectedKey];
    const tgtIdx = idxMap[keyOf(d.State_Code, d.District_Code)];
    if (srcIdx !== undefined && tgtIdx !== undefined) {
      const srcRec = districtsByKey[selectedKey];
      const deltaLocal = (srcRec.effective_wqi_2024 || 0) * (currentShock / 100.0);
      base = Math.max(0, base + sarLeontief.S_inv[tgtIdx][srcIdx] * deltaLocal);
    }
  }
  return base;
}

function styleHotspotDistrict(feature) {
  const k = keyOf(feature.properties.State_Code, feature.properties.District_Code);
  const d = districtsByKey[k];
  let fill = "#334155";
  if (d) {
    const isMon = d.wqi_2024 !== null && d.wqi_2024 !== undefined;
    if (currentLayer === "gap") {
      fill = isMon ? "#22c55e" : "#f97316";
    } else if (currentLayer === "wqi") {
      fill = wqiColor(getDisplayWqi(d));
    } else if (currentLayer === "hotspots") {
      const c = d.lisa_fdr_cluster;
      fill =
        c === "HH"
          ? "#ef4444"
          : c === "LL"
          ? "#22c55e"
          : c === "LH"
          ? "#38bdf8"
          : c === "HL"
          ? "#f59e0b"
          : c === "Island"
          ? "#a855f7"
          : c === "Not Significant"
          ? "#64748b"
          : "#1e293b";
    } else if (currentLayer === "localized") {
      fill = d.maup_masking_flag ? "#f97316" : isMon ? "#334155" : "#1e293b";
    }
  }
  return {
    fillColor: fill,
    weight: k === selectedKey ? 2.4 : 0.7,
    color: k === selectedKey ? "#ffffff" : "#475569",
    fillOpacity: 0.75,
  };
}

function updateHotspotsLegend() {
  const leg = document.getElementById("hotspotsLegend");
  if (currentLayer === "gap") {
    leg.innerHTML =
      "<strong>Monitoring Equity Gap (640 Districts)</strong><br/>🟢 368 Monitored Districts (57.5%)<br/>🟠 272 Unmonitored Blind-Spot Districts (42.5%)";
  } else if (currentLayer === "wqi") {
    leg.innerHTML =
      "<strong>Water Quality Index (WQI)</strong><br/>🟢 ≤50 Compliant | 🟡 51–80 Moderate | 🟠 81–120 High | 🔴 >120 Critical";
  } else if (currentLayer === "hotspots") {
    leg.innerHTML =
      "<strong>Confirmed Pollution Hotspots</strong><br/>🔴 High-Pollution Cluster (5) | 🟢 Clean Cluster (8) | 🔵 Transitional (2) | 🟣 Isolated (4)";
  } else {
    leg.innerHTML =
      "<strong>Localized River Hotspots</strong><br/>🟠 District average ≤100 but local station >120 or fails safety (134 districts)";
  }
}

function updateSimulatorReadout() {
  const box = document.getElementById("hotspotSelectedInfo");
  if (!selectedKey || !districtsByKey[selectedKey]) {
    box.textContent = "Click a district on the map to simulate regional cleanup impact.";
    return;
  }
  const d = districtsByKey[selectedKey];
  const isMon = d.wqi_2024 !== null && d.wqi_2024 !== undefined;
  const baseWqi = d.effective_wqi_2024;
  if (currentShock === 0) {
    box.innerHTML = `<strong>${d.Census_District_Name}</strong> (${d.Census_State_Name})<br/>Status: ${
      isMon ? "Monitored District" : "Unmonitored Blind-Spot District"
    } &bull; Baseline WQI: <strong>${baseWqi !== null ? Number(baseWqi).toFixed(1) : "N/A"}</strong>`;
    return;
  }
  const simWqi = getDisplayWqi(d);
  const delta = baseWqi !== null && simWqi !== null ? (simWqi - baseWqi).toFixed(1) : "0.0";
  box.innerHTML = `<strong>${d.Census_District_Name}</strong> (${d.Census_State_Name})<br/>Local Reduction: <strong>${currentShock}%</strong><br/>Simulated WQI: <strong>${
    simWqi !== null ? simWqi.toFixed(1) : "N/A"
  }</strong> (${delta} WQI change, including neighboring spillover)`;
}

/* =========================================================================
   VIEW 3: AI UNMONITORED RISK FORECASTER
   ========================================================================= */
function getFilteredDistricts() {
  if (forecasterFilter === "unmonitored") {
    return districtsData.filter(d => d.wqi_2024 === null || d.wqi_2024 === undefined);
  }
  return districtsData;
}

function populateForecasterStates(preferredState = null) {
  const pool = getFilteredDistricts();
  const states = [...new Set(pool.map(d => d.Census_State_Name))].sort();
  const stateSel = document.getElementById("fcState");
  stateSel.innerHTML = states.map(s => `<option value="${s}">${s}</option>`).join("");
  if (preferredState && states.includes(preferredState)) {
    stateSel.value = preferredState;
  }
  populateForecasterDistricts(stateSel.value, selectedKey);
}

function populateForecasterDistricts(stateName, preferredKey = null) {
  const pool = getFilteredDistricts()
    .filter(d => d.Census_State_Name === stateName)
    .sort((a, b) => a.Census_District_Name.localeCompare(b.Census_District_Name));
  const distSel = document.getElementById("fcDistrict");
  distSel.innerHTML = pool
    .map(d => {
      const k = keyOf(d.State_Code, d.District_Code);
      const tag = d.wqi_2024 === null || d.wqi_2024 === undefined ? " [Unmonitored Gap]" : "";
      return `<option value="${k}">${d.Census_District_Name}${tag}</option>`;
    })
    .join("");
  if (preferredKey && pool.some(d => keyOf(d.State_Code, d.District_Code) === preferredKey)) {
    distSel.value = preferredKey;
  }
  const active = distSel.value;
  if (active && districtsByKey[active]) {
    renderForecasterDistrict(districtsByKey[active]);
  }
}

function renderForecasterDistrict(d) {
  if (!d) return;
  const sc = String(d.State_Code).padStart(2, "0");
  const dc = String(d.District_Code).padStart(3, "0");
  const isMon = d.wqi_2024 !== null && d.wqi_2024 !== undefined;

  document.getElementById("fcTitle").textContent = d.Census_District_Name;
  document.getElementById("fcSubtitle").textContent = `${d.Census_State_Name} • ${d.spcb_acronym || "SPCB"}`;

  const wqiVal = isMon ? d.wqi_2024 : d.pred_wqi_2024;
  const wqiBadge = document.getElementById("fcWqiBadge");
  wqiBadge.textContent = wqiVal !== null && wqiVal !== undefined ? Number(wqiVal).toFixed(1) : "N/A";
  wqiBadge.style.color = wqiColor(wqiVal);

  const modeBadge = document.getElementById("fcModeBadge");
  modeBadge.textContent = isMon ? "Monitored District Mode" : "Unmonitored Gap District Mode";

  const badges = [
    isMon ? "Measured CPCB Station Data" : "AI Risk Forecast (No Local Station)",
    isMon ? wqiTierLabel(d.wqi_2024) : cleanConfidenceLabel(d.aoa_reliability_tier),
  ];
  if (d.maup_masking_flag) badges.push("Localized River Hotspot");
  if (d.is_pollution_corridor_bottleneck) badges.push("High-Risk River Corridor");
  document.getElementById("fcBadges").innerHTML = badges
    .map(b => `<span class="mini-badge">${b}</span>`)
    .join("");

  const unmonPanel = document.getElementById("unmonitoredPanel");
  const monPanel = document.getElementById("monitoredPanel");

  if (!isMon) {
    unmonPanel.classList.remove("hidden");
    monPanel.classList.add("hidden");

    const pred = d.pred_wqi_2024 !== null && d.pred_wqi_2024 !== undefined ? Number(d.pred_wqi_2024).toFixed(1) : "N/A";
    document.getElementById("fcPredWqi").textContent = pred;
    document.getElementById("fcPredWqi").style.color = wqiColor(d.pred_wqi_2024);
    document.getElementById("fcPredTier").textContent = wqiTierLabel(d.pred_wqi_2024);

    const low90 = d.pred_low_90 !== null && d.pred_low_90 !== undefined ? Number(d.pred_low_90).toFixed(1) : "—";
    const high90 = d.pred_high_90 !== null && d.pred_high_90 !== undefined ? Number(d.pred_high_90).toFixed(1) : "—";
    document.getElementById("fcPredInterval").textContent = `${low90} – ${high90}`;

    document.getElementById("fcConfTier").textContent = cleanConfidenceLabel(d.aoa_reliability_tier);

    const rawDrivers = (d.top3_risk_drivers || "").split(";").map(s => s.trim()).filter(Boolean);
    document.getElementById("fcDriversList").innerHTML = rawDrivers.length
      ? rawDrivers
          .slice(0, 3)
          .map((drv, idx) => `<li><span><span class="driver-rank">#${idx + 1}</span>${drv}</span></li>`)
          .join("")
      : `<li><span>Driver breakdown unavailable for this district.</span></li>`;

    const refSt = stationsData.find(s => s.station_code === d.nearest_station_code);
    document.getElementById("fcNearestDist").textContent =
      d.nearest_station_distance_km !== null && d.nearest_station_distance_km !== undefined
        ? `${d.nearest_station_distance_km} km away`
        : "Distance N/A";

    if (refSt) {
      document.getElementById("fcNearestDetails").innerHTML = `
        <div><strong>${refSt.station_name}</strong> (${refSt.station_code})</div>
        <div class="hint">River / Basin: ${refSt.river_name} &bull; ${refSt.state_name}</div>
        <div><strong>Measured WQI:</strong> ${refSt.wqi_score} &nbsp;|&nbsp; <strong>Source Profile:</strong> ${refSt.pollution_archetype}</div>
        <div><strong>Readings:</strong> DO ${refSt.do_mgl ?? "N/A"} mg/L &bull; BOD ${refSt.bod_mgl ?? "N/A"} mg/L &bull; pH ${refSt.ph ?? "N/A"} &bull; EC ${refSt.ec_umhos ?? "N/A"} µmhos/cm &bull; FC ${refSt.fc_mpn ?? "N/A"} MPN</div>
      `;
    } else {
      document.getElementById("fcNearestDetails").innerHTML = `
        <div><strong>${d.nearest_station_name || "Nearest CPCB Station"}</strong></div>
        <div class="hint">River: ${d.nearest_station_river || "N/A"}</div>
        <div>EC: ${d.nearest_station_ec ?? "N/A"} µmhos/cm &bull; pH: ${d.nearest_station_ph ?? "N/A"}</div>
      `;
    }
  } else {
    unmonPanel.classList.add("hidden");
    monPanel.classList.remove("hidden");

    const localSt = stationsData.filter(
      s => String(s.State_Code).padStart(2, "0") === sc && String(s.District_Code).padStart(3, "0") === dc
    );
    document.getElementById("fcMeasuredTag").textContent = `Measured across ${localSt.length || d.active_stations_2024_v2 || 1} CPCB station(s)`;

    const fmt = (v, u) =>
      v !== null && v !== undefined && !Number.isNaN(Number(v))
        ? `${Number(v).toFixed(2).replace(/\.00$/, "")} ${u}`.trim()
        : "N/A";

    const params = [
      ["Dissolved Oxygen (DO)", fmt(d.do_2024, "mg/L")],
      ["BOD", fmt(d.bod_2024, "mg/L")],
      ["pH", fmt(d.ph_2024, "")],
      ["Conductivity (EC)", fmt(d.ec_2024_mean ?? d.irrigation_ec_ref, "µmhos/cm")],
      ["Nitrate", fmt(d.nitrate_2024_mean, "mg/L")],
      ["Faecal Coliform", fmt(d.fc_2024, "MPN")],
    ];
    document.getElementById("fcParamGrid").innerHTML = params
      .map(([lbl, val]) => `<div class="param-box"><span class="param-lbl">${lbl}</span><span class="param-val">${val}</span></div>`)
      .join("");

    document.getElementById("fcSourceProfile").innerHTML = `
      <div><strong>Dominant Source Profile:</strong> ${d.dominant_pollution_archetype || "Mixed / Unclassified"}</div>
      <div><strong>Primary Limiting Parameter:</strong> ${d.primary_bottleneck_2024 || "None"}</div>
      <div><strong>Breached Parameters:</strong> ${d.breached_parameters || "Compliant with Class B"}</div>
      <div class="hint">${d.water_summary_en || ""}</div>
    `;

    document.getElementById("fcStationsTitle").textContent = `Active CPCB Monitoring Stations in ${d.Census_District_Name} (${localSt.length})`;
    document.getElementById("fcStationsBody").innerHTML = localSt.length
      ? localSt
          .map(
            s => `<tr>
              <td>${s.station_code}</td>
              <td><strong>${s.station_name}</strong><br/><span class="hint">${s.river_name}</span></td>
              <td>${s.wqi_score}</td>
              <td>${s.do_mgl ?? "—"}</td>
              <td>${s.bod_mgl ?? "—"}</td>
              <td>${s.ph ?? "—"}</td>
              <td>${s.ec_umhos ?? "—"}</td>
              <td>${s.pollution_archetype}</td>
            </tr>`
          )
          .join("")
      : `<tr><td colspan="8" class="hint">No station-level breakdown available.</td></tr>`;
  }
}

/* =========================================================================
   VIEW 4: GAP-CLOSURE STATION OPTIMIZER
   ========================================================================= */
function snapBudget(val) {
  const allowed = [5, 10, 15, 25, 40, 50];
  return allowed.reduce((a, b) => (Math.abs(b - val) < Math.abs(a - val) ? b : a));
}

function updatePlannerView() {
  const rawK = Number(document.getElementById("budgetSlider").value);
  const K = snapBudget(rawK);
  const alpha = Number(document.getElementById("alphaSlider").value).toFixed(2);
  document.getElementById("budgetVal").textContent = K;
  document.getElementById("alphaVal").textContent = alpha;

  const sched = milpSchedules[`alpha_${alpha}_K_${K}`];
  if (plannerNewLayer) plannerNewLayer.clearLayers();
  if (sched && plannerNewLayer) {
    sched.selected_districts.forEach(s => {
      const d = districtsByKey[keyOf(s.State_Code, s.District_Code)];
      if (d) {
        L.circleMarker([d.centroid_lat, d.centroid_lon], {
          radius: 7,
          color: "#ffffff",
          weight: 2,
          fillColor: "#0284c7",
          fillOpacity: 0.95,
        })
          .bindPopup(
            `<strong>Optimal New Station</strong><br/>${s.district_name}, ${s.state_name}<br/>AI-Predicted WQI: ${s.pred_wqi_2024}`
          )
          .addTo(plannerNewLayer);
      }
    });
    document.getElementById("plannerTableBody").innerHTML = sched.selected_districts
      .map(
        (s, i) => `<tr>
          <td>${i + 1}</td>
          <td>${s.district_name}</td>
          <td>${s.state_name}</td>
          <td>${s.pred_wqi_2024}</td>
          <td>${cleanConfidenceLabel(s.aoa_reliability_tier)}</td>
        </tr>`
      )
      .join("");
  }

  const rows = (auditSummary.milp_pareto || []).filter(r => Number(r.alpha_equity).toFixed(2) === alpha);
  const cc = chartColors();
  const ctx = document.getElementById("paretoChart").getContext("2d");
  if (paretoChart) paretoChart.destroy();
  paretoChart = new Chart(ctx, {
    type: "line",
    data: {
      labels: rows.map(r => `K=${r.budget_K}`),
      datasets: [
        {
          label: "Optimized Network (%)",
          data: rows.map(r => r.milp_weighted_coverage_pct),
          borderColor: "#38bdf8",
          backgroundColor: "rgba(56, 189, 248, 0.15)",
          tension: 0.25,
        },
        {
          label: "Standard Ranking (%)",
          data: rows.map(r => r.naive_weighted_coverage_pct),
          borderColor: "#ef4444",
          backgroundColor: "rgba(239, 68, 68, 0.12)",
          tension: 0.25,
        },
      ],
    },
    options: {
      plugins: { legend: { labels: { color: cc.text, boxWidth: 12 } } },
      scales: {
        x: { ticks: { color: cc.text }, grid: { color: cc.grid } },
        y: { ticks: { color: cc.text }, grid: { color: cc.grid }, min: 0, max: 100 },
      },
    },
  });
}

/* =========================================================================
   NAVIGATION & SELECTION
   ========================================================================= */
function switchView(viewId) {
  document.querySelectorAll(".view").forEach(v => v.classList.remove("active"));
  document.querySelectorAll(".drawer-item").forEach(b => b.classList.toggle("active", b.dataset.view === viewId));
  const target = document.getElementById(viewId);
  if (target) target.classList.add("active");

  setTimeout(() => {
    if (viewId === "view-gap-map" && hotspotsMap) {
      hotspotsMap.invalidateSize();
      if (indiaBounds) hotspotsMap.fitBounds(indiaBounds, { padding: [20, 20], maxZoom: 5 });
    } else if (viewId === "view-optimizer" && plannerMap) {
      plannerMap.invalidateSize();
      if (indiaBounds) plannerMap.fitBounds(indiaBounds, { padding: [20, 20], maxZoom: 5 });
    }
  }, 80);
}

function selectDistrictOnMap(sc, dc) {
  selectedKey = keyOf(sc, dc);
  if (hotspotsLayer) hotspotsLayer.setStyle(styleHotspotDistrict);
  updateSimulatorReadout();
}

async function init() {
  const [gj, dists, sts, scheds, sar, aud] = await Promise.all([
    fetch("/data/india_districts.geojson").then(r => r.json()),
    fetch("/data/districts_master.json").then(r => r.json()),
    fetch("/data/stations_lookup_2024.json").then(r => r.json()),
    fetch("/data/milp_siting_schedules.json").then(r => r.json()),
    fetch("/data/sar_leontief.json").then(r => r.json()),
    fetch("/data/audit_summary.json").then(r => r.json()),
  ]);

  districtsData = dists;
  dists.forEach(d => {
    districtsByKey[keyOf(d.State_Code, d.District_Code)] = d;
  });
  stationsData = sts;
  milpSchedules = scheds;
  sarLeontief = sar;
  sarLeontief.indexMap = {};
  sar.state_codes.forEach((sc, i) => {
    sarLeontief.indexMap[keyOf(sc, sar.district_codes[i])] = i;
  });
  auditSummary = aud;

  // Render Home Overview
  renderHomeOverview();

  // Initialize Gap & Hotspots Map (Dark Mode Default: Esri World_Dark_Gray_Base)
  hotspotsMap = L.map("hotspotsMap", { preferCanvas: true }).setView([22.5, 79.0], 5);
  hotspotsTileLayer = createBasemapLayer(isDark).addTo(hotspotsMap);
  stationLayer = L.layerGroup().addTo(hotspotsMap);
  hotspotsLayer = L.geoJSON(gj, {
    style: styleHotspotDistrict,
    onEachFeature: (f, l) => {
      const k = keyOf(f.properties.State_Code, f.properties.District_Code);
      const d = districtsByKey[k];
      if (d) {
        const isMon = d.wqi_2024 !== null && d.wqi_2024 !== undefined;
        const wqiTxt = isMon ? `Measured WQI: ${Number(d.wqi_2024).toFixed(1)}` : `AI Forecast WQI: ${Number(d.pred_wqi_2024).toFixed(1)}`;
        l.bindTooltip(`<strong>${d.Census_District_Name}</strong> (${d.Census_State_Name})<br/>${isMon ? "Monitored" : "Unmonitored Blind Spot"} &bull; ${wqiTxt}`);
      }
      l.on("click", () => selectDistrictOnMap(f.properties.State_Code, f.properties.District_Code));
    },
  }).addTo(hotspotsMap);
  indiaBounds = hotspotsLayer.getBounds();
  hotspotsMap.fitBounds(indiaBounds, { padding: [20, 20], maxZoom: 5 });

  // Initialize Gap-Closure Station Optimizer Map
  plannerMap = L.map("plannerMap", { preferCanvas: true }).setView([22.5, 79.0], 5);
  plannerTileLayer = createBasemapLayer(isDark).addTo(plannerMap);
  plannerExistingLayer = L.layerGroup().addTo(plannerMap);
  plannerNewLayer = L.layerGroup().addTo(plannerMap);
  L.geoJSON(gj, { style: { fillColor: "#475569", weight: 0.6, color: "#64748b", fillOpacity: 0.18 } }).addTo(plannerMap);
  sts.forEach(s =>
    L.circleMarker([s.lat, s.lon], { radius: 2.5, color: "#94a3b8", fillOpacity: 0.65, weight: 0 }).addTo(plannerExistingLayer)
  );
  plannerMap.fitBounds(indiaBounds, { padding: [20, 20], maxZoom: 5 });

  // Default selections
  const def = districtsByKey["29_555"] || dists[0];
  selectedKey = keyOf(def.State_Code, def.District_Code);
  populateForecasterStates(def.Census_State_Name);
  updateHotspotsLegend();
  updateSimulatorReadout();
  updatePlannerView();

  // Drawer & Navigation
  document.getElementById("drawerToggle").addEventListener("click", () => {
    document.getElementById("navDrawer").classList.toggle("collapsed");
    setTimeout(() => {
      if (hotspotsMap) hotspotsMap.invalidateSize();
      if (plannerMap) plannerMap.invalidateSize();
    }, 220);
  });
  document.querySelectorAll(".drawer-item").forEach(b => {
    b.addEventListener("click", () => switchView(b.dataset.view));
  });

  // Theme Toggle (Synced CSS + Leaflet Basemaps + Charts)
  document.getElementById("themeToggle").addEventListener("click", () => {
    isDark = !isDark;
    document.body.classList.toggle("theme-light", !isDark);
    document.getElementById("themeToggle").textContent = isDark ? "Light" : "Dark";
    syncMapBasemaps();
    renderHomeOverview();
    updatePlannerView();
  });

  // View 2: Gap Map & Simulator Listeners
  document.querySelectorAll("input[name='hotspotLayer']").forEach(r =>
    r.addEventListener("change", e => {
      currentLayer = e.target.value;
      hotspotsLayer.setStyle(styleHotspotDistrict);
      updateHotspotsLegend();
    })
  );

  document.querySelectorAll(".tl-btn").forEach(b =>
    b.addEventListener("click", () => {
      document.querySelectorAll(".tl-btn").forEach(x => x.classList.remove("active"));
      b.classList.add("active");
      currentTimeline = b.dataset.yr;
      if (currentLayer === "gap") {
        currentLayer = "wqi";
        const wqiRadio = document.querySelector("input[name='hotspotLayer'][value='wqi']");
        if (wqiRadio) wqiRadio.checked = true;
        updateHotspotsLegend();
      }
      hotspotsLayer.setStyle(styleHotspotDistrict);
      updateSimulatorReadout();
    })
  );

  document.getElementById("shockSlider").addEventListener("input", e => {
    currentShock = Number(e.target.value);
    document.getElementById("shockLabel").textContent = `${currentShock}%`;
    hotspotsLayer.setStyle(styleHotspotDistrict);
    updateSimulatorReadout();
  });

  document.getElementById("toggleStations").addEventListener("change", e => {
    stationLayer.clearLayers();
    if (e.target.checked) {
      stationsData.forEach(s => {
        const col =
          s.pollution_archetype === "Clean/Background"
            ? "#22c55e"
            : s.pollution_archetype === "Sewage-Dominated"
            ? "#f97316"
            : s.pollution_archetype === "Industrial/Saline-Dominated"
            ? "#a855f7"
            : "#ef4444";
        L.circleMarker([s.lat, s.lon], {
          radius: 3.5,
          color: col,
          fillColor: col,
          fillOpacity: 0.85,
          weight: 1,
        })
          .bindPopup(
            `<strong>${s.station_name}</strong> (${s.station_code})<br/>River: ${s.river_name}<br/>WQI: ${s.wqi_score} | ${s.pollution_archetype}`
          )
          .addTo(stationLayer);
      });
    }
  });

  // View 3: AI Unmonitored Risk Forecaster Listeners
  document.getElementById("fcState").addEventListener("change", e => {
    populateForecasterDistricts(e.target.value);
  });
  document.getElementById("fcDistrict").addEventListener("change", e => {
    const d = districtsByKey[e.target.value];
    if (d) renderForecasterDistrict(d);
  });
  document.querySelectorAll(".filter-btn").forEach(btn =>
    btn.addEventListener("click", () => {
      document.querySelectorAll(".filter-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      forecasterFilter = btn.dataset.filter;
      const curState = document.getElementById("fcState").value;
      populateForecasterStates(curState);
    })
  );

  // View 4: Gap-Closure Station Optimizer Listeners
  ["budgetSlider", "alphaSlider"].forEach(id =>
    document.getElementById(id).addEventListener("input", updatePlannerView)
  );
}

window.addEventListener("DOMContentLoaded", init);
'''


README_VSCODE = '''# AquaGuard AI — VS Code Quick Start Guide

## Prerequisites
- Python 3.10+ (zero external pip dependencies required for `app.py`, or use `D:\\6sdg6\\venv\\Scripts\\python.exe`).
- A modern browser (Chrome, Edge, or Firefox).

## Running in VS Code
1. Open the `aquaguard_app` folder (or `D:\\6sdg6`) in VS Code.
2. Open the integrated terminal (`Ctrl + ~`).
3. Run:
   ```powershell
   D:\\6sdg6\\venv\\Scripts\\python.exe aquaguard_app\\app.py
   ```
   *(Or `python app.py` from inside `aquaguard_app/`.)*
4. Open `http://127.0.0.1:8050` in your browser.

## API Endpoints
- `GET /api/health` — Server status & dataset counts
- `GET /api/district/<state_code>/<district_code>` — Full district intelligence & EN/KN/HI summaries
- `GET /api/nearest-station?lat=12.97&lon=77.59` — Nearest active 2024 CPCB station + SPCB board
- `POST /api/complaint-report` — Compares citizen observation against CPCB lab record
'''


def build_zip_archive() -> float:
    """Package aquaguard_app/ (excluding __pycache__) into outputs/AquaGuard_AI_Complete_Project.zip."""
    ZIP_OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_OUT, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(APP_DIR.rglob("*")):
            if "__pycache__" in file_path.parts or file_path.is_dir():
                continue
            arcname = Path("aquaguard_app") / file_path.relative_to(APP_DIR)
            zf.write(file_path, arcname.as_posix())
    return round(ZIP_OUT.stat().st_size / (1024.0 * 1024.0), 3)


def main() -> None:
    print("=== V2 PIPELINE PHASE 4: BUILD AQUAGUARD AI APP & ZIP ===")
    APP_STATIC_DIR.mkdir(parents=True, exist_ok=True)

    data_stats = build_web_data()
    (APP_DIR / "app.py").write_text(APP_PY_SOURCE, encoding="utf-8")
    (APP_STATIC_DIR / "index.html").write_text(INDEX_HTML, encoding="utf-8")
    (APP_STATIC_DIR / "styles.css").write_text(STYLES_CSS, encoding="utf-8")
    (APP_STATIC_DIR / "app.js").write_text(APP_JS, encoding="utf-8")
    (APP_DIR / "README_VSCODE.md").write_text(README_VSCODE, encoding="utf-8")

    zip_mb = build_zip_archive()

    audit_p4 = {
        "processing_phase": "V2 Pipeline Phase 4 - AquaGuard AI App & Deliverable ZIP",
        "processing_date_utc": datetime.now(timezone.utc).isoformat(),
        "data_stats": data_stats,
        "zip_path": str(ZIP_OUT.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "zip_size_mb": zip_mb,
    }
    OUT_AUDIT.write_text(json.dumps(audit_p4, indent=2), encoding="utf-8")

    print(f"  GeoJSON size: {data_stats['geojson_size_mb']} MB (< 1.5 MB)")
    print(f"  Districts: {data_stats['districts_count']} | Stations: {data_stats['stations_count']}")
    print(f"  ZIP archive: {ZIP_OUT} ({zip_mb} MB)")
    print(f"  Audit saved: {OUT_AUDIT}")


if __name__ == "__main__":
    main()
