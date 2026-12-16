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
  <title>AquaGuard AI — India Surface Water Decision Intelligence</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <link rel="stylesheet" href="styles.css" />
</head>
<body class="theme-dark">
  <header class="topbar">
    <div class="brand">
      <span class="brand-dot"></span>
      <div>
        <h1>AquaGuard AI</h1>
        <p>India Surface Water Quality Intelligence &amp; Decision Platform &bull; 640 Districts | 1,402 Monitoring Stations</p>
      </div>
    </div>
    <div class="topbar-actions">
      <div class="lang-switch" role="group" aria-label="Language">
        <button class="lang-btn active" data-lang="en">English</button>
        <button class="lang-btn" data-lang="kn">ಕನ್ನಡ</button>
        <button class="lang-btn" data-lang="hi">हिन्दी</button>
      </div>
      <button id="basemapToggle" class="btn-outline">Light Map</button>
    </div>
  </header>

  <main class="layout-3col">
    <!-- LEFT SIDEBAR -->
    <aside class="sidebar-left">
      <section class="card">
        <h2>1. Location Selector</h2>
        <label for="stateSelect">State / UT</label>
        <select id="stateSelect"></select>
        <label for="districtSelect">District</label>
        <select id="districtSelect"></select>
        <p class="hint">Or click any district / coordinate directly on the map.</p>
      </section>

      <section class="card">
        <h2>2. Map Layer &amp; Forensics</h2>
        <div class="radio-group">
          <label><input type="radio" name="mapLayer" value="wqi" checked /> 2024 Water Quality (WQI)</label>
          <label><input type="radio" name="mapLayer" value="lisa" /> Confirmed Pollution Hotspots</label>
          <label><input type="radio" name="mapLayer" value="maup" /> Localized River Hotspots (134 Districts)</label>
          <label><input type="radio" name="mapLayer" value="corridors" /> High-Risk River Corridors</label>
        </div>
        <label class="checkbox-row"><input type="checkbox" id="toggleStations" /> Show 1,402 Monitoring Stations</label>

        <div class="timeline-box">
          <span>Timeline Snapshot:</span>
          <div class="timeline-btns">
            <button class="tl-btn" data-yr="2019">2019</button>
            <button class="tl-btn" data-yr="2022">2022</button>
            <button class="tl-btn active" data-yr="2024">2024</button>
            <button class="tl-btn" data-yr="ai">AI Forecast</button>
          </div>
        </div>

        <div class="ripple-box">
          <label for="shockSlider">Regional Cleanup Impact Simulator: <strong id="shockLabel">0%</strong></label>
          <input type="range" id="shockSlider" min="-30" max="0" step="10" value="0" />
          <p class="hint" id="rippleInfo">Estimates downstream &amp; neighboring water quality gains from local pollution reduction.</p>
        </div>
      </section>

      <section class="card">
        <h2>3. Smart Station Planner</h2>
        <label class="checkbox-row"><input type="checkbox" id="toggleMilp" /> Plot Recommended New Stations on Map</label>
        <label for="budgetSelect">New Station Budget (K): <strong id="budgetVal">15</strong></label>
        <select id="budgetSelect">
          <option value="5">5 Stations</option>
          <option value="10">10 Stations</option>
          <option value="15" selected>15 Stations</option>
          <option value="25">25 Stations</option>
          <option value="40">40 Stations</option>
          <option value="50">50 Stations</option>
        </select>
        <label for="alphaSelect">Equity Weight (α): <strong id="alphaVal">0.50</strong></label>
        <select id="alphaSelect">
          <option value="0.00">0.00 (Pure Population Exposure)</option>
          <option value="0.25">0.25</option>
          <option value="0.50" selected>0.50 (Balanced Equity)</option>
          <option value="0.75">0.75</option>
          <option value="1.00">1.00 (Max Equity Priority)</option>
        </select>
      </section>
    </aside>

    <!-- CENTER MAP -->
    <section class="map-pane">
      <div id="map"></div>
      <div class="map-legend" id="mapLegend"></div>
    </section>

    <!-- RIGHT INTELLIGENCE PANEL -->
    <aside class="sidebar-right">
      <div class="tabs">
        <button class="tab-btn active" data-tab="tab-intel">District AI</button>
        <button class="tab-btn" data-tab="tab-planner">Station Planner</button>
        <button class="tab-btn" data-tab="tab-report">SPCB Reporter</button>
      </div>

      <!-- TAB 1: DISTRICT INTELLIGENCE + VOICE COMPANION -->
      <div id="tab-intel" class="tab-content active">
        <div class="card">
          <div class="dist-header">
            <div>
              <h2 id="distTitle">Select a District</h2>
              <p id="distSubtitle" class="hint">—</p>
            </div>
            <div class="wqi-badge" id="wqiBadge">—</div>
          </div>
          <div class="badges-row" id="statusBadges"></div>
        </div>

        <div class="card voice-card">
          <div class="voice-header">
            <h3>AI Water Voice Companion</h3>
            <div class="voice-btns">
              <button id="speakBtn" class="btn-small">🔊 Speak</button>
              <button id="micBtn" class="btn-small">🎤 Ask</button>
            </div>
          </div>
          <div class="quick-chips">
            <button class="chip" data-q="crops">Safe for crops?</button>
            <button class="chip" data-q="bathing">Safe for bathing?</button>
            <button class="chip" data-q="why">Why polluted?</button>
          </div>
          <div class="ask-row">
            <input type="text" id="voiceInput" placeholder="Ask about WQI, crops, health, or nearest station..." />
            <button id="askBtn" class="btn-small">Ask</button>
          </div>
          <p id="voiceAnswer" class="voice-answer">Select a district or click a quick question above.</p>
        </div>

        <div class="card">
          <h3>Water Quality Status</h3>
          <p id="txtWaterSummary">—</p>
        </div>
        <div class="card">
          <h3>Farmer Irrigation Suitability (FAO-29)</h3>
          <p class="tier-pill" id="irrTier">—</p>
          <p id="txtFarmerAdvice">—</p>
        </div>
        <div class="card">
          <h3>Public Health &amp; Bathing Safety</h3>
          <p class="tier-pill" id="healthTier">—</p>
          <p id="txtHealthAdvice">—</p>
        </div>
        <div class="card">
          <h3>Pollution Drivers &amp; Civic Action</h3>
          <p id="txtXaiReason">—</p>
        </div>
      </div>

      <!-- TAB 2: STATION PLANNER -->
      <div id="tab-planner" class="tab-content">
        <div class="card">
          <h3>Population &amp; Risk Coverage Gain</h3>
          <canvas id="paretoChart" height="200"></canvas>
        </div>
        <div class="card">
          <h3>Recommended New Station Districts</h3>
          <div id="milpList" class="milp-list"></div>
        </div>
      </div>

      <!-- TAB 3: CITIZEN SPCB REPORTER -->
      <div id="tab-report" class="tab-content">
        <div class="card">
          <h3>Citizen Water Concern Reporter</h3>
          <p class="hint">Click the map to set coordinates. Citizen observations are compared against official CPCB laboratory records.</p>
          <label>Latitude / Longitude</label>
          <div class="coord-row">
            <input type="number" step="0.0001" id="repLat" value="20.5937" />
            <input type="number" step="0.0001" id="repLon" value="78.9629" />
          </div>
          <label for="repConcern">Observed Concern</label>
          <select id="repConcern">
            <option>Sewage Discharge</option>
            <option>Chemical Foam/Odor</option>
            <option>Fish Mortality</option>
            <option>Discolored/Turbid Water</option>
          </select>
          <label for="repObserver">Reporter Name</label>
          <input type="text" id="repObserver" placeholder="Optional name" />
          <label for="repNotes">Field Observation Notes</label>
          <textarea id="repNotes" rows="3" placeholder="Describe discharge, odor, or location landmark..."></textarea>
          <button id="submitReportBtn" class="btn-primary full-width">Compare with CPCB Lab &amp; Generate SPCB Complaint</button>
        </div>
        <div id="reportPreviewCard" class="card hidden">
          <h3>Official SPCB Complaint Comparison</h3>
          <div id="reportPreviewBody"></div>
          <button id="downloadComplaintBtn" class="btn-primary full-width">Download Official SPCB Complaint (.html)</button>
        </div>
      </div>
    </aside>
  </main>

  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
  <script src="app.js"></script>
</body>
</html>
'''


STYLES_CSS = '''* { box-sizing: border-box; margin: 0; padding: 0; }
:root {
  --bg: #0b1220; --panel: #111a2e; --card: #16223b; --border: #253659;
  --text: #e6eef8; --muted: #93a4c3; --accent: #38bdf8; --good: #22c55e;
  --warn: #f59e0b; --bad: #ef4444;
}
body.theme-light {
  --bg: #f1f5f9; --panel: #ffffff; --card: #f8fafc; --border: #cbd5e1;
  --text: #0f172a; --muted: #475569; --accent: #0284c7;
}
body { font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column; overflow: hidden; }
.topbar { display: flex; justify-content: space-between; align-items: center; padding: 10px 18px; background: var(--panel); border-bottom: 1px solid var(--border); gap: 12px; }
.brand { display: flex; align-items: center; gap: 12px; }
.brand-dot { width: 12px; height: 12px; border-radius: 50%; background: var(--accent); box-shadow: 0 0 10px var(--accent); }
.brand h1 { font-size: 1.05rem; font-weight: 700; }
.brand p { font-size: 0.75rem; color: var(--muted); }
.topbar-actions { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.lang-switch { display: flex; border: 1px solid var(--border); border-radius: 6px; overflow: hidden; }
.lang-btn { background: transparent; color: var(--muted); border: none; padding: 6px 10px; cursor: pointer; font-size: 0.8rem; }
.lang-btn.active { background: var(--accent); color: #06121e; font-weight: 600; }
.btn-primary, .btn-outline, .btn-small { border-radius: 6px; padding: 6px 12px; cursor: pointer; font-size: 0.8rem; font-weight: 600; border: 1px solid var(--border); }
.btn-primary { background: var(--accent); color: #06121e; border-color: var(--accent); }
.btn-outline, .btn-small { background: var(--card); color: var(--text); }
.full-width { width: 100%; margin-top: 8px; }
.layout-3col { flex: 1; display: grid; grid-template-columns: 290px 1fr 390px; min-height: 0; }
.sidebar-left, .sidebar-right { background: var(--panel); border-right: 1px solid var(--border); padding: 12px; overflow-y: auto; display: flex; flex-direction: column; gap: 10px; }
.sidebar-right { border-right: none; border-left: 1px solid var(--border); }
.card { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 11px; display: flex; flex-direction: column; gap: 6px; }
.card h2, .card h3 { font-size: 0.9rem; font-weight: 700; }
label { font-size: 0.76rem; color: var(--muted); margin-top: 4px; }
select, input[type="text"], input[type="number"], textarea { width: 100%; background: var(--bg); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px; font-size: 0.8rem; }
.hint { font-size: 0.73rem; color: var(--muted); line-height: 1.35; }
.radio-group { display: flex; flex-direction: column; gap: 4px; }
.radio-group label, .checkbox-row { display: flex; align-items: center; gap: 6px; color: var(--text); font-size: 0.8rem; cursor: pointer; }
.timeline-btns { display: grid; grid-template-columns: repeat(4, 1fr); gap: 4px; margin-top: 4px; }
.tl-btn { background: var(--bg); color: var(--muted); border: 1px solid var(--border); border-radius: 5px; padding: 5px 2px; font-size: 0.73rem; cursor: pointer; }
.tl-btn.active { background: var(--accent); color: #06121e; font-weight: 700; }
.map-pane { position: relative; min-height: 0; }
#map { width: 100%; height: 100%; }
.map-legend { position: absolute; bottom: 16px; left: 16px; z-index: 999; background: rgba(17, 26, 46, 0.9); color: #e6eef8; padding: 8px 10px; border-radius: 6px; font-size: 0.74rem; border: 1px solid var(--border); }
.tabs { display: grid; grid-template-columns: repeat(3, 1fr); gap: 4px; }
.tab-btn { background: var(--card); color: var(--muted); border: 1px solid var(--border); border-radius: 6px; padding: 7px 4px; font-size: 0.78rem; font-weight: 600; cursor: pointer; }
.tab-btn.active { background: var(--accent); color: #06121e; }
.tab-content { display: none; flex-direction: column; gap: 10px; }
.tab-content.active { display: flex; }
.dist-header { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.wqi-badge { min-width: 56px; text-align: center; padding: 6px 8px; border-radius: 6px; font-weight: 800; font-size: 1rem; background: var(--bg); border: 1px solid var(--border); }
.badges-row { display: flex; flex-wrap: wrap; gap: 5px; }
.mini-badge { font-size: 0.7rem; padding: 2px 7px; border-radius: 999px; background: var(--bg); border: 1px solid var(--border); color: var(--accent); }
.voice-header { display: flex; justify-content: space-between; align-items: center; }
.voice-btns, .quick-chips, .ask-row, .coord-row { display: flex; gap: 6px; }
.chip { background: var(--bg); color: var(--accent); border: 1px solid var(--border); border-radius: 999px; padding: 3px 9px; font-size: 0.72rem; cursor: pointer; }
.voice-answer { font-size: 0.8rem; line-height: 1.4; color: var(--text); background: var(--bg); padding: 8px; border-radius: 6px; border: 1px solid var(--border); }
.tier-pill { font-size: 0.76rem; font-weight: 700; color: var(--accent); }
.milp-list { max-height: 260px; overflow-y: auto; display: flex; flex-direction: column; gap: 5px; font-size: 0.76rem; }
.milp-item { background: var(--bg); padding: 6px 8px; border-radius: 5px; border: 1px solid var(--border); }
.hidden { display: none !important; }
@media (max-width: 1024px) {
  body { height: auto; overflow: auto; }
  .layout-3col { grid-template-columns: 1fr; }
  .map-pane { height: 420px; }
}
'''


APP_JS = '''let map, tileLayer, districtLayer, stationLayer, milpLayer;
let districtsData = [], districtsByKey = {}, stationsData = [], milpSchedules = {}, sarLeontief = {}, auditSummary = {};
let currentLang = "en", currentLayer = "wqi", currentTimeline = "2024", currentShock = 0;
let selectedKey = null, isDark = true, paretoChart = null, lastComplaintPayload = null;

function keyOf(sc, dc) { return `${String(sc).padStart(2, "0")}_${String(dc).padStart(3, "0")}`; }

function wqiColor(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return "#334155";
  if (v <= 50) return "#22c55e";
  if (v <= 80) return "#eab308";
  if (v <= 120) return "#f97316";
  return "#ef4444";
}

function getDisplayWqi(d) {
  if (!d) return null;
  let base = null;
  if (currentTimeline === "2019") base = d.wqi_2019;
  else if (currentTimeline === "2022") base = d.wqi_2022;
  else if (currentTimeline === "ai") base = d.pred_wqi_2024 ?? d.wqi_2024;
  else base = d.effective_wqi_2024;

  if (base !== null && base !== undefined && currentShock < 0 && selectedKey && sarLeontief.S_inv) {
    const idxMap = sarLeontief.indexMap;
    const srcIdx = idxMap[selectedKey];
    const tgtIdx = idxMap[keyOf(d.State_Code, d.District_Code)];
    if (srcIdx !== undefined && tgtIdx !== undefined) {
      const srcRec = districtsByKey[selectedKey];
      const deltaLocal = (srcRec.effective_wqi_2024 || 0) * (currentShock / 100.0);
      const impact = sarLeontief.S_inv[tgtIdx][srcIdx] * deltaLocal;
      base = Math.max(0, base + impact);
    }
  }
  return base;
}

function styleDistrict(feature) {
  const k = keyOf(feature.properties.State_Code, feature.properties.District_Code);
  const d = districtsByKey[k];
  let fill = "#334155";
  if (d) {
    if (currentLayer === "wqi") fill = wqiColor(getDisplayWqi(d));
    else if (currentLayer === "lisa") {
      const c = d.lisa_fdr_cluster;
      fill = c === "HH" ? "#ef4444" : c === "LL" ? "#22c55e" : c === "LH" ? "#38bdf8" : c === "HL" ? "#f59e0b" : c === "Island" ? "#a855f7" : c === "Not Significant" ? "#64748b" : "#1e293b";
    } else if (currentLayer === "maup") {
      fill = d.maup_masking_flag ? "#f97316" : (d.wqi_2024 !== null ? "#334155" : "#1e293b");
    } else if (currentLayer === "corridors") {
      fill = d.is_pollution_corridor_bottleneck ? "#ec4899" : wqiColor(d.effective_wqi_2024);
    }
  }
  const isSel = k === selectedKey;
  return { fillColor: fill, weight: isSel ? 2.5 : 0.7, color: isSel ? "#ffffff" : "#475569", fillOpacity: 0.78 };
}

function cleanConfidenceLabel(tier) {
  if (!tier) return "Moderate Confidence";
  if (tier.startsWith("High")) return "High Confidence";
  if (tier.startsWith("Moderate")) return "Moderate Confidence";
  return "Low Data Confidence";
}

function updateLegend() {
  const leg = document.getElementById("mapLegend");
  if (currentLayer === "wqi" || currentLayer === "corridors") {
    leg.innerHTML = `<strong>${currentLayer === "corridors" ? "River Corridors + WQI" : "WQI Scale"}</strong><br/>🟢 ≤50 Compliant | 🟡 51–80 Moderate | 🟠 81–120 High | 🔴 >120 Critical`;
  } else if (currentLayer === "lisa") {
    leg.innerHTML = `<strong>Confirmed Pollution Clusters</strong><br/>🔴 Hotspot (5) | 🟢 Clean Cluster (8) | 🔵 Transitional (2) | 🟣 Isolated (4)`;
  } else {
    leg.innerHTML = `<strong>Localized River Hotspots</strong><br/>🟠 District mean ≤100 but local station >120 or fails safety (134 districts)`;
  }
}

function renderDistrictPanel(d) {
  if (!d) return;
  document.getElementById("distTitle").textContent = d.Census_District_Name;
  document.getElementById("distSubtitle").textContent = `${d.Census_State_Name} • ${d.spcb_acronym}`;

  const wqiVal = getDisplayWqi(d);
  const badge = document.getElementById("wqiBadge");
  badge.textContent = wqiVal !== null && wqiVal !== undefined ? wqiVal.toFixed(1) : "N/A";
  badge.style.color = wqiColor(wqiVal);

  const isMon = d.wqi_2024 !== null && d.wqi_2024 !== undefined;
  const badges = [];
  badges.push(isMon ? "Measured CPCB" : `AI Estimate (${d.pred_low_90?.toFixed(0)}–${d.pred_high_90?.toFixed(0)})`);
  if (!isMon) badges.push(cleanConfidenceLabel(d.aoa_reliability_tier));
  if (d.maup_masking_flag) badges.push("Local Station Alert");
  if (d.state_lower_confidence) badges.push("Sparse State Data");
  if (d.is_pollution_corridor_bottleneck) badges.push("High-Risk River Corridor");
  document.getElementById("statusBadges").innerHTML = badges.map(b => `<span class="mini-badge">${b}</span>`).join("");

  document.getElementById("txtWaterSummary").textContent = d[`water_summary_${currentLang}`] || d.water_summary_en;
  document.getElementById("irrTier").textContent = d.irrigation_suitability_tier;
  document.getElementById("txtFarmerAdvice").textContent = d[`farmer_advice_${currentLang}`] || d.farmer_advice_en;
  document.getElementById("healthTier").textContent = d.health_risk_tier;
  document.getElementById("txtHealthAdvice").textContent = d[`health_advice_${currentLang}`] || d.health_advice_en;
  document.getElementById("txtXaiReason").textContent = d[`xai_reason_${currentLang}`] || d.xai_reason_en;
}

function selectDistrict(sc, dc, panTo = false) {
  selectedKey = keyOf(sc, dc);
  const d = districtsByKey[selectedKey];
  if (!d) return;
  document.getElementById("stateSelect").value = d.Census_State_Name;
  populateDistrictDropdown(d.Census_State_Name, selectedKey);
  document.getElementById("repLat").value = Number(d.centroid_lat).toFixed(4);
  document.getElementById("repLon").value = Number(d.centroid_lon).toFixed(4);
  renderDistrictPanel(d);
  if (districtLayer) districtLayer.setStyle(styleDistrict);
  if (panTo && d.centroid_lat && d.centroid_lon) map.setView([d.centroid_lat, d.centroid_lon], 7);
}

function populateDistrictDropdown(stateName, activeKey = null) {
  const ds = districtsData.filter(d => d.Census_State_Name === stateName).sort((a, b) => a.Census_District_Name.localeCompare(b.Census_District_Name));
  const sel = document.getElementById("districtSelect");
  sel.innerHTML = ds.map(d => `<option value="${keyOf(d.State_Code, d.District_Code)}">${d.Census_District_Name}</option>`).join("");
  if (activeKey) sel.value = activeKey;
}

function answerVoiceQuery(qText) {
  const d = districtsByKey[selectedKey];
  if (!d) return;
  const q = qText.toLowerCase();
  let ans = d[`water_summary_${currentLang}`];
  if (q.includes("crop") || q.includes("irrig") || q.includes("farm") || q.includes("crops")) {
    ans = d[`farmer_advice_${currentLang}`];
  } else if (q.includes("bath") || q.includes("health") || q.includes("drink") || q.includes("safe")) {
    ans = d[`health_advice_${currentLang}`];
  } else if (q.includes("why") || q.includes("driver") || q.includes("source") || q.includes("pollut")) {
    ans = d[`xai_reason_${currentLang}`];
  } else if (q.includes("station") || q.includes("near")) {
    ans = `Nearest active CPCB station: ${d.nearest_station_name} (${d.nearest_station_distance_km} km away on ${d.nearest_station_river}).`;
  }
  document.getElementById("voiceAnswer").textContent = ans;
  return ans;
}

function speakText(text) {
  if (!("speechSynthesis" in window)) return;
  window.speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = currentLang === "kn" ? "kn-IN" : currentLang === "hi" ? "hi-IN" : "en-IN";
  window.speechSynthesis.speak(u);
}

function updateMilpView() {
  const K = document.getElementById("budgetSelect").value;
  const alpha = document.getElementById("alphaSelect").value;
  document.getElementById("budgetVal").textContent = K;
  document.getElementById("alphaVal").textContent = alpha;
  const schedKey = `alpha_${alpha}_K_${K}`;
  const sched = milpSchedules[schedKey];

  milpLayer.clearLayers();
  const listEl = document.getElementById("milpList");
  if (sched && document.getElementById("toggleMilp").checked) {
    sched.selected_districts.forEach(s => {
      const d = districtsByKey[keyOf(s.State_Code, s.District_Code)];
      if (d) {
        L.circleMarker([d.centroid_lat, d.centroid_lon], {
          radius: 7, color: "#ffffff", weight: 2, fillColor: "#38bdf8", fillOpacity: 0.95
        }).bindPopup(`<strong>Recommended New Station</strong><br/>${s.district_name}, ${s.state_name}<br/>Estimated WQI: ${s.pred_wqi_2024} (Upper Range: ${s.pred_high_90})`).addTo(milpLayer);
      }
    });
  }
  if (sched) {
    listEl.innerHTML = sched.selected_districts.map((s, i) =>
      `<div class="milp-item"><strong>#${i + 1} ${s.district_name}</strong> (${s.state_name}) — Est. WQI: ${s.pred_wqi_2024} | ${cleanConfidenceLabel(s.aoa_reliability_tier)}</div>`
    ).join("");
  }

  const rows = (auditSummary.milp_pareto || []).filter(r => Number(r.alpha_equity).toFixed(2) === alpha);
  const ctx = document.getElementById("paretoChart").getContext("2d");
  if (paretoChart) paretoChart.destroy();
  paretoChart = new Chart(ctx, {
    type: "line",
    data: {
      labels: rows.map(r => `K=${r.budget_K}`),
      datasets: [
        { label: "Optimal Network (%)", data: rows.map(r => r.milp_weighted_coverage_pct), borderColor: "#38bdf8", tension: 0.2 },
        { label: "Standard Greedy (%)", data: rows.map(r => r.greedy_weighted_coverage_pct), borderColor: "#22c55e", tension: 0.2 },
        { label: "Unoptimized Top-K (%)", data: rows.map(r => r.naive_weighted_coverage_pct), borderColor: "#ef4444", tension: 0.2 },
      ],
    },
    options: { plugins: { legend: { labels: { color: "#93a4c3", boxWidth: 12 } } }, scales: { x: { ticks: { color: "#93a4c3" } }, y: { ticks: { color: "#93a4c3" }, min: 0, max: 100 } } }
  });
}

async function init() {
  map = L.map("map", { preferCanvas: true }).setView([22.5, 79.0], 5);
  tileLayer = L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}", { attribution: "Tiles &copy; Esri" }).addTo(map);
  stationLayer = L.layerGroup().addTo(map);
  milpLayer = L.layerGroup().addTo(map);

  const [gj, dists, sts, scheds, sar, aud] = await Promise.all([
    fetch("/data/india_districts.geojson").then(r => r.json()),
    fetch("/data/districts_master.json").then(r => r.json()),
    fetch("/data/stations_lookup_2024.json").then(r => r.json()),
    fetch("/data/milp_siting_schedules.json").then(r => r.json()),
    fetch("/data/sar_leontief.json").then(r => r.json()),
    fetch("/data/audit_summary.json").then(r => r.json()),
  ]);

  districtsData = dists;
  dists.forEach(d => { districtsByKey[keyOf(d.State_Code, d.District_Code)] = d; });
  stationsData = sts;
  milpSchedules = scheds;
  sarLeontief = sar;
  sarLeontief.indexMap = {};
  sar.state_codes.forEach((sc, i) => { sarLeontief.indexMap[keyOf(sc, sar.district_codes[i])] = i; });
  auditSummary = aud;

  const states = [...new Set(dists.map(d => d.Census_State_Name))].sort();
  document.getElementById("stateSelect").innerHTML = states.map(s => `<option value="${s}">${s}</option>`).join("");

  districtLayer = L.geoJSON(gj, {
    style: styleDistrict,
    onEachFeature: (feat, layer) => {
      layer.on("click", (e) => {
        selectDistrict(feat.properties.State_Code, feat.properties.District_Code, false);
        document.getElementById("repLat").value = e.latlng.lat.toFixed(4);
        document.getElementById("repLon").value = e.latlng.lng.toFixed(4);
      });
    },
  }).addTo(map);
  map.fitBounds(districtLayer.getBounds(), { padding: [18, 18] });

  selectDistrict("29", "555", false); // Default: Belgaum or first Karnataka district
  if (!districtsByKey["29_555"]) selectDistrict(dists[0].State_Code, dists[0].District_Code, false);
  updateLegend();
  updateMilpView();

  // Event Listeners
  document.getElementById("stateSelect").addEventListener("change", e => {
    populateDistrictDropdown(e.target.value);
    const firstKey = document.getElementById("districtSelect").value;
    const [sc, dc] = firstKey.split("_");
    selectDistrict(sc, dc, true);
  });
  document.getElementById("districtSelect").addEventListener("change", e => {
    const [sc, dc] = e.target.value.split("_");
    selectDistrict(sc, dc, true);
  });
  document.querySelectorAll(".lang-btn").forEach(btn => btn.addEventListener("click", () => {
    document.querySelectorAll(".lang-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    currentLang = btn.dataset.lang;
    renderDistrictPanel(districtsByKey[selectedKey]);
  }));
  document.querySelectorAll("input[name='mapLayer']").forEach(r => r.addEventListener("change", e => {
    currentLayer = e.target.value;
    districtLayer.setStyle(styleDistrict);
    updateLegend();
  }));
  document.querySelectorAll(".tl-btn").forEach(btn => btn.addEventListener("click", () => {
    document.querySelectorAll(".tl-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    currentTimeline = btn.dataset.yr;
    districtLayer.setStyle(styleDistrict);
    renderDistrictPanel(districtsByKey[selectedKey]);
  }));
  document.getElementById("shockSlider").addEventListener("input", e => {
    currentShock = Number(e.target.value);
    document.getElementById("shockLabel").textContent = `${currentShock}%`;
    districtLayer.setStyle(styleDistrict);
    renderDistrictPanel(districtsByKey[selectedKey]);
  });
  document.getElementById("toggleStations").addEventListener("change", e => {
    stationLayer.clearLayers();
    if (e.target.checked) {
      stationsData.forEach(s => {
        const col = s.pollution_archetype === "Clean/Background" ? "#22c55e" : s.pollution_archetype === "Sewage-Dominated" ? "#f97316" : s.pollution_archetype === "Industrial/Saline-Dominated" ? "#a855f7" : "#ef4444";
        L.circleMarker([s.lat, s.lon], { radius: 3.5, color: col, fillColor: col, fillOpacity: 0.85, weight: 1 })
          .bindPopup(`<strong>${s.station_name}</strong> (${s.station_code})<br/>River: ${s.river_name}<br/>WQI: ${s.wqi_score} | ${s.pollution_archetype}`).addTo(stationLayer);
      });
    }
  });
  ["budgetSelect", "alphaSelect", "toggleMilp"].forEach(id => document.getElementById(id).addEventListener("change", updateMilpView));
  document.querySelectorAll(".tab-btn").forEach(btn => btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab-content").forEach(t => t.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
  }));
  document.getElementById("basemapToggle").addEventListener("click", () => {
    isDark = !isDark;
    document.body.classList.toggle("theme-light", !isDark);
    document.getElementById("basemapToggle").textContent = isDark ? "Light Map" : "Dark Map";
    tileLayer.setUrl(
      isDark
        ? "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}"
        : "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}"
    );
  });
  document.querySelectorAll(".chip").forEach(c => c.addEventListener("click", () => answerVoiceQuery(c.dataset.q)));
  document.getElementById("askBtn").addEventListener("click", () => answerVoiceQuery(document.getElementById("voiceInput").value));
  document.getElementById("speakBtn").addEventListener("click", () => speakText(document.getElementById("voiceAnswer").textContent));
  document.getElementById("micBtn").addEventListener("click", () => {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) { alert("SpeechRecognition not supported in this browser; type your question instead."); return; }
    const rec = new SR();
    rec.lang = currentLang === "kn" ? "kn-IN" : currentLang === "hi" ? "hi-IN" : "en-IN";
    rec.onresult = ev => { const t = ev.results[0][0].transcript; document.getElementById("voiceInput").value = t; speakText(answerVoiceQuery(t)); };
    rec.start();
  });

  document.getElementById("submitReportBtn").addEventListener("click", async () => {
    const [sc, dc] = (selectedKey || "00_000").split("_");
    const res = await fetch("/api/complaint-report", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        lat: Number(document.getElementById("repLat").value),
        lon: Number(document.getElementById("repLon").value),
        state_code: sc,
        district_code: dc,
        concern_type: document.getElementById("repConcern").value,
        observer_name: document.getElementById("repObserver").value,
        notes: document.getElementById("repNotes").value,
      }),
    });
    lastComplaintPayload = await res.json();
    const p = lastComplaintPayload;
    document.getElementById("reportPreviewBody").innerHTML = `
      <p><strong>To:</strong> ${p.spcb_authority.name} (${p.spcb_authority.acronym})</p>
      <p><strong>Citizen Observation (UNVERIFIED):</strong> ${p.citizen_field_observation.observed_concern} at (${p.citizen_field_observation.coordinates.lat}, ${p.citizen_field_observation.coordinates.lon}) — ${p.citizen_field_observation.field_notes}</p>
      <p><strong>Nearest CPCB Lab Record (${p.cpcb_laboratory_reference.distance_km} km):</strong> ${p.cpcb_laboratory_reference.nearest_station_name} | WQI: ${p.cpcb_laboratory_reference.wqi_score} | BOD: ${p.cpcb_laboratory_reference.bod_mgl} mg/L | FC: ${p.cpcb_laboratory_reference.fc_mpn} MPN</p>`;
    document.getElementById("reportPreviewCard").classList.remove("hidden");
  });

  document.getElementById("downloadComplaintBtn").addEventListener("click", () => {
    if (!lastComplaintPayload) return;
    const p = lastComplaintPayload;
    const html = `<!DOCTYPE html><html><head><meta charset="utf-8"><title>${p.report_id}</title></head><body style="font-family:sans-serif;max-width:760px;margin:32px auto;line-height:1.5">
      <h2>Official Citizen Water Quality Complaint (${p.report_id})</h2>
      <p><strong>Submitted To:</strong> ${p.spcb_authority.name} (${p.spcb_authority.acronym}), ${p.spcb_authority.district}, ${p.spcb_authority.state}</p>
      <p><strong>Generated (UTC):</strong> ${p.generated_utc}</p><hr/>
      <h3>1. Citizen Field Observation (UNVERIFIED)</h3>
      <p><strong>Reporter:</strong> ${p.citizen_field_observation.observer_name}<br/><strong>Coordinates:</strong> ${p.citizen_field_observation.coordinates.lat}, ${p.citizen_field_observation.coordinates.lon}<br/><strong>Concern:</strong> ${p.citizen_field_observation.observed_concern}<br/><strong>Notes:</strong> ${p.citizen_field_observation.field_notes}</p>
      <h3>2. Official CPCB NWMP 2024 Laboratory Reference</h3>
      <p><strong>Nearest Station:</strong> ${p.cpcb_laboratory_reference.nearest_station_name} (${p.cpcb_laboratory_reference.nearest_station_code}) — ${p.cpcb_laboratory_reference.distance_km} km away on ${p.cpcb_laboratory_reference.river_name}<br/>
      <strong>2024 Lab Values:</strong> WQI=${p.cpcb_laboratory_reference.wqi_score}, DO=${p.cpcb_laboratory_reference.do_mgl} mg/L, BOD=${p.cpcb_laboratory_reference.bod_mgl} mg/L, pH=${p.cpcb_laboratory_reference.ph}, FC=${p.cpcb_laboratory_reference.fc_mpn} MPN/100mL, Archetype=${p.cpcb_laboratory_reference.pollution_archetype}</p>
      </body></html>`;
    const blob = new Blob([html], { type: "text/html" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${p.report_id}_SPCB_Complaint.html`;
    a.click();
  });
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
