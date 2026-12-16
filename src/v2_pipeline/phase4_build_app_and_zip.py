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
  <title>AquaGuard AI — National Surface Water Intelligence</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <link rel="stylesheet" href="styles.css" />
</head>
<body class="theme-dark">
  <header class="topbar">
    <div class="brand">
      <span class="brand-dot"></span>
      <div>
        <h1>AquaGuard AI</h1>
        <p>National Surface Water Intelligence &amp; Citizen Decision Platform</p>
      </div>
    </div>
    <nav class="topnav" aria-label="Primary Navigation">
      <button class="nav-btn active" data-view="view-home">Home</button>
      <button class="nav-btn" data-view="view-advisor">District &amp; Farmer Advisor</button>
      <button class="nav-btn" data-view="view-hotspots">Hotspots &amp; Cleanup Map</button>
      <button class="nav-btn" data-view="view-planner">Station Planner</button>
      <button class="nav-btn" data-view="view-reporter">Citizen Reporter</button>
    </nav>
    <div class="topbar-actions">
      <div class="lang-switch" role="group" aria-label="Language">
        <button class="lang-btn active" data-lang="en">English</button>
        <button class="lang-btn" data-lang="kn">ಕನ್ನಡ</button>
        <button class="lang-btn" data-lang="hi">हिन्दी</button>
      </div>
      <button id="themeToggle" class="btn-outline">Light</button>
    </div>
  </header>

  <main class="views-container">
    <!-- VIEW 1: HOME -->
    <section id="view-home" class="view active">
      <div class="hero-card">
        <div class="hero-text">
          <h2>Actionable River &amp; Surface Water Intelligence for Every Indian District</h2>
          <p>Instant water quality status, crop irrigation safety, household treatment guidance, and official State Pollution Control Board reporting across all 640 districts.</p>
          <div class="hero-ctas">
            <button id="ctaCheckDistrict" class="btn-primary">Check Your District</button>
            <button id="ctaReportIssue" class="btn-outline">Report Water Issue</button>
          </div>
          <div class="watchlist-bar">
            <span class="wl-label">My Watched Districts:</span>
            <div id="watchlistChips" class="watchlist-chips"></div>
          </div>
        </div>
        <div class="kpi-grid">
          <div class="kpi-card"><span class="kpi-val">640</span><span class="kpi-lbl">Districts Covered</span></div>
          <div class="kpi-card"><span class="kpi-val">1,402</span><span class="kpi-lbl">Active CPCB Stations</span></div>
          <div class="kpi-card"><span class="kpi-val">272</span><span class="kpi-lbl">Unmonitored Districts Forecasted</span></div>
          <div class="kpi-card"><span class="kpi-val">37</span><span class="kpi-lbl">State Pollution Boards Linked</span></div>
        </div>
      </div>

      <div class="home-grid">
        <div class="card map-card-home">
          <div class="card-head">
            <h3>National Water Quality Overview (2024)</h3>
            <span class="hint">Click any district to inspect</span>
          </div>
          <div id="homeMap" class="map-box-home"></div>
        </div>
        <div class="launch-grid">
          <div class="launch-card" data-goto="view-advisor">
            <h3>District &amp; Farmer Advisor</h3>
            <p>Location-only lookup with crop salinity grades, household safety, and voice companion in English, Kannada, and Hindi.</p>
            <span class="launch-link">Open Advisor &rarr;</span>
          </div>
          <div class="launch-card" data-goto="view-hotspots">
            <h3>Hotspots &amp; Cleanup Map</h3>
            <p>Explore confirmed pollution clusters, localized river hotspots, 1,402 station source types, and regional cleanup simulations.</p>
            <span class="launch-link">Explore Map &rarr;</span>
          </div>
          <div class="launch-card" data-goto="view-planner">
            <h3>Smart Station Planner</h3>
            <p>Optimize where to deploy 5 to 50 new monitoring stations balancing population exposure and underserved districts.</p>
            <span class="launch-link">Plan Expansion &rarr;</span>
          </div>
          <div class="launch-card" data-goto="view-reporter">
            <h3>Citizen Concern Reporter</h3>
            <p>Log field pollution observations, compare against nearest CPCB lab records, and print an official SPCB complaint letter.</p>
            <span class="launch-link">Report Issue &rarr;</span>
          </div>
        </div>
      </div>
    </section>

    <!-- VIEW 2: DISTRICT & FARMER ADVISOR -->
    <section id="view-advisor" class="view">
      <div class="advisor-controls card">
        <div class="control-row">
          <div class="field-grp">
            <label for="advState">State / UT</label>
            <select id="advState"></select>
          </div>
          <div class="field-grp">
            <label for="advDistrict">District</label>
            <select id="advDistrict"></select>
          </div>
          <div class="advisor-btns">
            <button id="saveWatchlistBtn" class="btn-outline">+ Save to Watchlist</button>
            <button id="toggleCompareBtn" class="btn-outline">Compare With Another District</button>
          </div>
        </div>
        <div id="compareControls" class="control-row hidden">
          <div class="field-grp">
            <label for="cmpState">Compare State / UT</label>
            <select id="cmpState"></select>
          </div>
          <div class="field-grp">
            <label for="cmpDistrict">Compare District</label>
            <select id="cmpDistrict"></select>
          </div>
        </div>
      </div>

      <div id="advisorColumns" class="advisor-grid">
        <div class="advisor-col" id="primaryCol">
          <div class="card">
            <div class="dist-header">
              <div>
                <h2 id="advTitle">Select a District</h2>
                <p id="advSubtitle" class="hint">—</p>
              </div>
              <div class="wqi-badge" id="advWqiBadge">—</div>
            </div>
            <div class="badges-row" id="advBadges"></div>
          </div>

          <div class="card voice-card">
            <div class="voice-header">
              <h3>AI Voice &amp; Alert Companion</h3>
              <div class="voice-btns">
                <button id="speakBtn" class="btn-small">🔊 Speak</button>
                <button id="micBtn" class="btn-small">🎤 Ask</button>
                <button id="copyAlertBtn" class="btn-small">📋 Copy Citizen/Farmer Alert</button>
              </div>
            </div>
            <p id="voiceNotice" class="hint hidden"></p>
            <div class="quick-chips">
              <button class="chip" data-q="crops">Safe for crops?</button>
              <button class="chip" data-q="bathing">Safe for bathing?</button>
              <button class="chip" data-q="treatment">What treatment is needed?</button>
              <button class="chip" data-q="station">Nearest station?</button>
            </div>
            <div class="ask-row">
              <input type="text" id="voiceInput" placeholder="Ask about crops, bathing, treatment, or nearest station..." />
              <button id="askBtn" class="btn-small">Ask</button>
            </div>
            <p id="voiceAnswer" class="voice-answer">Select a district or click a quick question above.</p>
          </div>

          <div class="advisor-cards-2col">
            <div class="card">
              <h3>Water Quality Status</h3>
              <p id="txtWaterSummary">—</p>
            </div>
            <div class="card">
              <h3>Farmer Irrigation &amp; Crop Prescription</h3>
              <p class="tier-pill" id="irrTier">—</p>
              <p id="txtFarmerAdvice">—</p>
            </div>
            <div class="card">
              <h3>Public Health &amp; Household Treatment</h3>
              <p class="tier-pill" id="healthTier">—</p>
              <p id="txtHealthAdvice">—</p>
            </div>
            <div class="card">
              <h3>Top Risk Drivers &amp; Civic Action</h3>
              <p id="txtXaiReason">—</p>
            </div>
          </div>
        </div>

        <div class="advisor-col hidden" id="compareCol">
          <div class="card">
            <div class="dist-header">
              <div>
                <h2 id="cmpTitle">Comparison District</h2>
                <p id="cmpSubtitle" class="hint">—</p>
              </div>
              <div class="wqi-badge" id="cmpWqiBadge">—</div>
            </div>
            <div class="badges-row" id="cmpBadges"></div>
          </div>
          <div class="card">
            <h3>Water Quality Status</h3>
            <p id="cmpWaterSummary">—</p>
          </div>
          <div class="card">
            <h3>Farmer Irrigation &amp; Crop Prescription</h3>
            <p class="tier-pill" id="cmpIrrTier">—</p>
            <p id="cmpFarmerAdvice">—</p>
          </div>
          <div class="card">
            <h3>Public Health &amp; Household Treatment</h3>
            <p class="tier-pill" id="cmpHealthTier">—</p>
            <p id="cmpHealthAdvice">—</p>
          </div>
        </div>
      </div>
    </section>

    <!-- VIEW 3: HOTSPOTS & CLEANUP MAP -->
    <section id="view-hotspots" class="view">
      <div class="split-map-layout">
        <aside class="side-controls">
          <div class="card">
            <h3>Map Layers</h3>
            <div class="radio-group">
              <label><input type="radio" name="hotspotLayer" value="wqi" checked /> 2024 Water Quality</label>
              <label><input type="radio" name="hotspotLayer" value="lisa" /> Confirmed Pollution Hotspots</label>
              <label><input type="radio" name="hotspotLayer" value="maup" /> Localized River Hotspots</label>
              <label><input type="radio" name="hotspotLayer" value="corridors" /> High-Risk River Corridors</label>
            </div>
            <label class="checkbox-row"><input type="checkbox" id="toggleStations" /> 1,402 Station Source Types</label>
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
            <h3>Regional Cleanup Simulator</h3>
            <label for="shockSlider">Local Pollution Reduction: <strong id="shockLabel">0%</strong></label>
            <input type="range" id="shockSlider" min="-30" max="0" step="10" value="0" />
            <p class="hint">Estimates downstream &amp; neighboring water quality gains from local pollution reduction in the selected district.</p>
            <p id="hotspotSelectedInfo" class="hint"></p>
          </div>
        </aside>
        <div class="full-map-wrap">
          <div id="hotspotsMap" class="full-map"></div>
          <div class="map-legend" id="hotspotsLegend"></div>
        </div>
      </div>
    </section>

    <!-- VIEW 4: SMART STATION PLANNER -->
    <section id="view-planner" class="view">
      <div class="planner-layout">
        <div class="planner-left">
          <div class="card">
            <h3>Expansion Parameters</h3>
            <label for="budgetSlider">New Station Budget: <strong id="budgetVal">15</strong> stations</label>
            <input type="range" id="budgetSlider" min="5" max="50" step="1" value="15" />
            <label for="alphaSlider">Efficiency vs. Equity Priority: <strong id="alphaVal">0.50</strong></label>
            <input type="range" id="alphaSlider" min="0" max="1" step="0.25" value="0.5" />
            <p class="hint">0.00 prioritizes population exposure; 1.00 prioritizes underserved states &amp; low-data districts.</p>
          </div>
          <div class="card">
            <h3>Coverage Gain (Optimized vs. Standard Ranking)</h3>
            <canvas id="paretoChart" height="170"></canvas>
          </div>
          <div class="card">
            <h3>Recommended Priority Districts</h3>
            <div class="table-scroll">
              <table class="data-table">
                <thead><tr><th>#</th><th>District</th><th>State</th><th>Est. WQI</th><th>Confidence</th></tr></thead>
                <tbody id="plannerTableBody"></tbody>
              </table>
            </div>
          </div>
        </div>
        <div class="full-map-wrap">
          <div id="plannerMap" class="full-map"></div>
          <div class="map-legend">
            <strong>Monitoring Expansion Map</strong><br/>
            🔵 Recommended New Station &nbsp;|&nbsp; ⚪ Existing CPCB Station
          </div>
        </div>
      </div>
    </section>

    <!-- VIEW 5: CITIZEN CONCERN REPORTER -->
    <section id="view-reporter" class="view">
      <div class="reporter-layout">
        <div class="card reporter-form">
          <h3>Citizen Water Concern Reporter</h3>
          <p class="hint">Click anywhere on the map or choose a district below to log an observation.</p>
          <div class="control-row">
            <div class="field-grp">
              <label for="repState">State / UT</label>
              <select id="repState"></select>
            </div>
            <div class="field-grp">
              <label for="repDistrict">District</label>
              <select id="repDistrict"></select>
            </div>
          </div>
          <div class="coord-row">
            <div class="field-grp"><label>Latitude</label><input type="number" step="0.0001" id="repLat" value="20.5937" /></div>
            <div class="field-grp"><label>Longitude</label><input type="number" step="0.0001" id="repLon" value="78.9629" /></div>
          </div>
          <label for="repConcern">Observed Issue</label>
          <select id="repConcern">
            <option>Sewage Discharge</option>
            <option>Chemical Foam/Odor</option>
            <option>Fish Mortality</option>
            <option>Discolored Water</option>
          </select>
          <label for="repObserver">Citizen Name</label>
          <input type="text" id="repObserver" placeholder="Optional name" />
          <label for="repNotes">Field Observation Notes</label>
          <textarea id="repNotes" rows="3" placeholder="Describe discharge, odor, or landmark..."></textarea>
          <button id="submitReportBtn" class="btn-primary full-width">Generate Case &amp; Compare with CPCB Lab</button>
        </div>

        <div class="reporter-right">
          <div class="card">
            <h3>Click Map to Pin Location</h3>
            <div id="reporterMap" class="reporter-map"></div>
          </div>
          <div id="reportPreviewCard" class="card hidden">
            <h3>Official SPCB Case Comparison (<span id="repCaseId"></span>)</h3>
            <div id="reportPreviewBody" class="compare-boxes"></div>
            <div class="hero-ctas">
              <button id="printComplaintBtn" class="btn-primary">Print / Save as PDF Official SPCB Complaint Letter</button>
              <button id="downloadComplaintBtn" class="btn-outline">Download (.html)</button>
            </div>
          </div>
          <div class="card">
            <h3>Recent Citizen Reports (Saved Locally)</h3>
            <div id="reportHistory" class="history-list"></div>
          </div>
        </div>
      </div>
    </section>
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
  --text: #e6eef8; --muted: #93a4c3; --accent: #38bdf8;
}
body.theme-light {
  --bg: #f1f5f9; --panel: #ffffff; --card: #f8fafc; --border: #cbd5e1;
  --text: #0f172a; --muted: #475569; --accent: #0284c7;
}
body { font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); min-height: 100vh; display: flex; flex-direction: column; }
.topbar { display: flex; justify-content: space-between; align-items: center; padding: 10px 18px; background: var(--panel); border-bottom: 1px solid var(--border); gap: 12px; flex-wrap: wrap; position: sticky; top: 0; z-index: 1100; }
.brand { display: flex; align-items: center; gap: 10px; }
.brand-dot { width: 11px; height: 11px; border-radius: 50%; background: var(--accent); box-shadow: 0 0 10px var(--accent); }
.brand h1 { font-size: 1.05rem; font-weight: 700; }
.brand p { font-size: 0.74rem; color: var(--muted); }
.topnav { display: flex; gap: 6px; flex-wrap: wrap; }
.nav-btn { background: transparent; color: var(--muted); border: 1px solid transparent; border-radius: 6px; padding: 6px 11px; font-size: 0.8rem; font-weight: 600; cursor: pointer; }
.nav-btn:hover { color: var(--text); background: var(--card); }
.nav-btn.active { background: var(--accent); color: #06121e; }
.topbar-actions { display: flex; align-items: center; gap: 8px; }
.lang-switch { display: flex; border: 1px solid var(--border); border-radius: 6px; overflow: hidden; }
.lang-btn { background: transparent; color: var(--muted); border: none; padding: 6px 9px; cursor: pointer; font-size: 0.78rem; }
.lang-btn.active { background: var(--accent); color: #06121e; font-weight: 700; }
.btn-primary, .btn-outline, .btn-small { border-radius: 6px; padding: 7px 12px; cursor: pointer; font-size: 0.8rem; font-weight: 600; border: 1px solid var(--border); }
.btn-primary { background: var(--accent); color: #06121e; border-color: var(--accent); }
.btn-outline, .btn-small { background: var(--card); color: var(--text); }
.btn-small { padding: 4px 9px; font-size: 0.75rem; }
.full-width { width: 100%; margin-top: 8px; }
.views-container { flex: 1; padding: 14px 18px; display: flex; flex-direction: column; }
.view { display: none; flex-direction: column; gap: 14px; flex: 1; }
.view.active { display: flex; }
.card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px; display: flex; flex-direction: column; gap: 8px; }
.card h2, .card h3 { font-size: 0.95rem; font-weight: 700; }
.hint { font-size: 0.76rem; color: var(--muted); line-height: 1.4; }
.hidden { display: none !important; }
label { font-size: 0.76rem; color: var(--muted); }
select, input[type="text"], input[type="number"], textarea { width: 100%; background: var(--bg); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 7px 9px; font-size: 0.82rem; }
.hero-card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 18px; display: grid; grid-template-columns: 1.4fr 1fr; gap: 18px; align-items: center; }
.hero-text h2 { font-size: 1.25rem; margin-bottom: 6px; }
.hero-text p { font-size: 0.86rem; color: var(--muted); line-height: 1.45; margin-bottom: 12px; }
.hero-ctas { display: flex; gap: 8px; flex-wrap: wrap; }
.watchlist-bar { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-top: 12px; }
.wl-label { font-size: 0.76rem; color: var(--muted); font-weight: 600; }
.watchlist-chips { display: flex; gap: 6px; flex-wrap: wrap; }
.kpi-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; }
.kpi-card { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 12px; display: flex; flex-direction: column; }
.kpi-val { font-size: 1.35rem; font-weight: 800; color: var(--accent); }
.kpi-lbl { font-size: 0.75rem; color: var(--muted); }
.home-grid { display: grid; grid-template-columns: 1.2fr 1fr; gap: 14px; }
.card-head { display: flex; justify-content: space-between; align-items: center; }
.map-box-home { height: 360px; border-radius: 8px; overflow: hidden; }
.launch-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; }
.launch-card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px; cursor: pointer; display: flex; flex-direction: column; justify-content: space-between; gap: 8px; }
.launch-card:hover { border-color: var(--accent); }
.launch-card p { font-size: 0.8rem; color: var(--muted); line-height: 1.4; }
.launch-link { font-size: 0.8rem; font-weight: 700; color: var(--accent); }
.control-row { display: flex; gap: 12px; align-items: flex-end; flex-wrap: wrap; }
.field-grp { flex: 1; min-width: 180px; display: flex; flex-direction: column; gap: 4px; }
.advisor-btns { display: flex; gap: 8px; flex-wrap: wrap; }
.advisor-grid { display: grid; grid-template-columns: 1fr; gap: 14px; }
.advisor-grid.comparing { grid-template-columns: 1fr 1fr; }
.advisor-col { display: flex; flex-direction: column; gap: 12px; }
.advisor-cards-2col { display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; }
.dist-header { display: flex; justify-content: space-between; align-items: center; gap: 10px; }
.wqi-badge { min-width: 62px; text-align: center; padding: 7px 10px; border-radius: 8px; font-weight: 800; font-size: 1.1rem; background: var(--bg); border: 1px solid var(--border); }
.badges-row { display: flex; flex-wrap: wrap; gap: 6px; }
.mini-badge { font-size: 0.72rem; padding: 3px 8px; border-radius: 999px; background: var(--bg); border: 1px solid var(--border); color: var(--accent); }
.voice-header { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
.voice-btns, .quick-chips, .ask-row, .coord-row { display: flex; gap: 6px; flex-wrap: wrap; }
.chip { background: var(--bg); color: var(--accent); border: 1px solid var(--border); border-radius: 999px; padding: 4px 10px; font-size: 0.74rem; cursor: pointer; }
.voice-answer { font-size: 0.82rem; line-height: 1.45; background: var(--bg); padding: 9px; border-radius: 6px; border: 1px solid var(--border); }
.tier-pill { font-size: 0.78rem; font-weight: 700; color: var(--accent); }
.split-map-layout, .planner-layout { display: grid; grid-template-columns: 310px 1fr; gap: 14px; flex: 1; min-height: 540px; }
.planner-layout { grid-template-columns: 420px 1fr; }
.side-controls, .planner-left { display: flex; flex-direction: column; gap: 12px; }
.radio-group { display: flex; flex-direction: column; gap: 5px; }
.radio-group label, .checkbox-row { display: flex; align-items: center; gap: 6px; color: var(--text); font-size: 0.82rem; cursor: pointer; }
.timeline-btns { display: grid; grid-template-columns: repeat(4, 1fr); gap: 5px; }
.tl-btn { background: var(--bg); color: var(--muted); border: 1px solid var(--border); border-radius: 5px; padding: 6px 3px; font-size: 0.75rem; cursor: pointer; }
.tl-btn.active { background: var(--accent); color: #06121e; font-weight: 700; }
.full-map-wrap { position: relative; min-height: 520px; border-radius: 10px; overflow: hidden; border: 1px solid var(--border); }
.full-map { width: 100%; height: 100%; min-height: 520px; }
.map-legend { position: absolute; bottom: 14px; left: 14px; z-index: 900; background: rgba(17, 26, 46, 0.92); color: #e6eef8; padding: 8px 11px; border-radius: 6px; font-size: 0.74rem; border: 1px solid var(--border); }
.table-scroll { max-height: 220px; overflow-y: auto; }
.data-table { width: 100%; border-collapse: collapse; font-size: 0.76rem; }
.data-table th, .data-table td { border-bottom: 1px solid var(--border); padding: 5px 6px; text-align: left; }
.reporter-layout { display: grid; grid-template-columns: 400px 1fr; gap: 14px; }
.reporter-right { display: flex; flex-direction: column; gap: 12px; }
.reporter-map { height: 240px; border-radius: 8px; overflow: hidden; }
.compare-boxes { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; font-size: 0.8rem; }
.cmp-box { background: var(--bg); border: 1px solid var(--border); border-radius: 6px; padding: 9px; }
.history-list { display: flex; flex-direction: column; gap: 6px; max-height: 160px; overflow-y: auto; font-size: 0.78rem; }
@media (max-width: 1024px) {
  .hero-card, .home-grid, .advisor-grid.comparing, .advisor-cards-2col, .split-map-layout, .planner-layout, .reporter-layout, .compare-boxes { grid-template-columns: 1fr; }
}
'''


APP_JS = '''let districtsData = [], districtsByKey = {}, stationsData = [], milpSchedules = {}, sarLeontief = {}, auditSummary = {};
let currentLang = "en", currentLayer = "wqi", currentTimeline = "2024", currentShock = 0;
let selectedKey = null, compareKey = null, isDark = true, paretoChart = null, lastComplaintPayload = null;
let homeMap, homeLayer, homeTile;
let hotspotsMap, hotspotsLayer, hotspotsTile, stationLayer;
let plannerMap, plannerTile, plannerExistingLayer, plannerNewLayer;
let reporterMap, reporterTile, reporterPin;

const ESRI_DARK = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}";
const ESRI_LIGHT = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}";
const OSM_FALLBACK = "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png";

function keyOf(sc, dc) { return `${String(sc).padStart(2, "0")}_${String(dc).padStart(3, "0")}`; }

function wqiColor(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return "#334155";
  if (v <= 50) return "#22c55e";
  if (v <= 80) return "#eab308";
  if (v <= 120) return "#f97316";
  return "#ef4444";
}

function cleanConfidenceLabel(tier) {
  if (!tier) return "Moderate Confidence";
  if (tier.startsWith("High")) return "High Confidence";
  if (tier.startsWith("Moderate")) return "Moderate Confidence";
  return "Low Confidence";
}

function makeTileLayer(mapObj) {
  const tl = L.tileLayer(isDark ? ESRI_DARK : ESRI_LIGHT, { attribution: "Tiles &copy; Esri" }).addTo(mapObj);
  tl.on("tileerror", () => { if (tl._url !== OSM_FALLBACK) tl.setUrl(OSM_FALLBACK); });
  return tl;
}

function getDisplayWqi(d) {
  if (!d) return null;
  let base = currentTimeline === "2019" ? d.wqi_2019 : currentTimeline === "2022" ? d.wqi_2022 : currentTimeline === "ai" ? (d.pred_wqi_2024 ?? d.wqi_2024) : d.effective_wqi_2024;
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
  return { fillColor: fill, weight: k === selectedKey ? 2.5 : 0.7, color: k === selectedKey ? "#ffffff" : "#475569", fillOpacity: 0.78 };
}

function switchView(viewId) {
  document.querySelectorAll(".view").forEach(v => v.classList.remove("active"));
  document.querySelectorAll(".nav-btn").forEach(b => b.classList.toggle("active", b.dataset.view === viewId));
  document.getElementById(viewId).classList.add("active");
  setTimeout(() => {
    [homeMap, hotspotsMap, plannerMap, reporterMap].forEach(m => { if (m) m.invalidateSize(); });
  }, 60);
}

function renderWatchlist() {
  const list = JSON.parse(localStorage.getItem("aquaguard_watchlist") || "[]");
  const el = document.getElementById("watchlistChips");
  if (!list.length) { el.innerHTML = `<span class="hint">None saved yet — save any district in the Advisor.</span>`; return; }
  el.innerHTML = list.map(k => {
    const d = districtsByKey[k];
    return d ? `<button class="chip" data-wl="${k}">${d.Census_District_Name}</button>` : "";
  }).join("");
  el.querySelectorAll("[data-wl]").forEach(btn => btn.addEventListener("click", () => {
    const [sc, dc] = btn.dataset.wl.split("_");
    selectDistrict(sc, dc);
    switchView("view-advisor");
  }));
}

function populateDistrictSelect(stateSelId, distSelId, stateName, activeKey = null) {
  const ds = districtsData.filter(d => d.Census_State_Name === stateName).sort((a, b) => a.Census_District_Name.localeCompare(b.Census_District_Name));
  const sel = document.getElementById(distSelId);
  sel.innerHTML = ds.map(d => `<option value="${keyOf(d.State_Code, d.District_Code)}">${d.Census_District_Name}</option>`).join("");
  if (activeKey && ds.some(d => keyOf(d.State_Code, d.District_Code) === activeKey)) sel.value = activeKey;
}

function fillAdvisorCard(d, prefix) {
  if (!d) return;
  document.getElementById(`${prefix}Title`).textContent = d.Census_District_Name;
  document.getElementById(`${prefix}Subtitle`).textContent = `${d.Census_State_Name} • ${d.spcb_acronym}`;
  const wqiVal = d.effective_wqi_2024;
  const badge = document.getElementById(`${prefix}WqiBadge`);
  badge.textContent = wqiVal !== null && wqiVal !== undefined ? Number(wqiVal).toFixed(1) : "N/A";
  badge.style.color = wqiColor(wqiVal);

  const isMon = d.wqi_2024 !== null && d.wqi_2024 !== undefined;
  const badges = [isMon ? "Measured CPCB" : `AI Estimate (${d.pred_low_90?.toFixed(0)}–${d.pred_high_90?.toFixed(0)})`];
  if (!isMon) badges.push(cleanConfidenceLabel(d.aoa_reliability_tier));
  if (d.maup_masking_flag) badges.push("Local Station Alert");
  if (d.state_lower_confidence) badges.push("Sparse State Data");
  if (d.is_pollution_corridor_bottleneck) badges.push("High-Risk River Corridor");
  document.getElementById(`${prefix}Badges`).innerHTML = badges.map(b => `<span class="mini-badge">${b}</span>`).join("");

  const lang = currentLang;
  if (prefix === "adv") {
    document.getElementById("txtWaterSummary").textContent = d[`water_summary_${lang}`] || d.water_summary_en;
    document.getElementById("irrTier").textContent = d.irrigation_suitability_tier;
    document.getElementById("txtFarmerAdvice").textContent = d[`farmer_advice_${lang}`] || d.farmer_advice_en;
    document.getElementById("healthTier").textContent = d.health_risk_tier;
    document.getElementById("txtHealthAdvice").textContent = d[`health_advice_${lang}`] || d.health_advice_en;
    document.getElementById("txtXaiReason").textContent = d[`xai_reason_${lang}`] || d.xai_reason_en;
  } else {
    document.getElementById("cmpWaterSummary").textContent = d[`water_summary_${lang}`] || d.water_summary_en;
    document.getElementById("cmpIrrTier").textContent = d.irrigation_suitability_tier;
    document.getElementById("cmpFarmerAdvice").textContent = d[`farmer_advice_${lang}`] || d.farmer_advice_en;
    document.getElementById("cmpHealthTier").textContent = d.health_risk_tier;
    document.getElementById("cmpHealthAdvice").textContent = d[`health_advice_${lang}`] || d.health_advice_en;
  }
}

function selectDistrict(sc, dc) {
  selectedKey = keyOf(sc, dc);
  const d = districtsByKey[selectedKey];
  if (!d) return;
  document.getElementById("advState").value = d.Census_State_Name;
  populateDistrictSelect("advState", "advDistrict", d.Census_State_Name, selectedKey);
  document.getElementById("repState").value = d.Census_State_Name;
  populateDistrictSelect("repState", "repDistrict", d.Census_State_Name, selectedKey);
  document.getElementById("repLat").value = Number(d.centroid_lat).toFixed(4);
  document.getElementById("repLon").value = Number(d.centroid_lon).toFixed(4);
  if (reporterPin) reporterPin.setLatLng([d.centroid_lat, d.centroid_lon]);
  fillAdvisorCard(d, "adv");
  if (hotspotsLayer) hotspotsLayer.setStyle(styleHotspotDistrict);
  document.getElementById("hotspotSelectedInfo").textContent = `Selected for simulation: ${d.Census_District_Name} (${d.Census_State_Name})`;
}

function answerVoiceQuery(qText) {
  const d = districtsByKey[selectedKey];
  if (!d) return "";
  const q = qText.toLowerCase();
  let ans = d[`water_summary_${currentLang}`];
  if (q.includes("crop") || q.includes("irrig")) ans = d[`farmer_advice_${currentLang}`];
  else if (q.includes("bath") || q.includes("health") || q.includes("treat")) ans = d[`health_advice_${currentLang}`];
  else if (q.includes("station") || q.includes("near")) ans = `Nearest active CPCB station: ${d.nearest_station_name} (${d.nearest_station_distance_km} km away on ${d.nearest_station_river}).`;
  else if (q.includes("why") || q.includes("driver")) ans = d[`xai_reason_${currentLang}`];
  document.getElementById("voiceAnswer").textContent = ans;
  return ans;
}

function speakText(text) {
  const notice = document.getElementById("voiceNotice");
  if (!("speechSynthesis" in window)) {
    notice.textContent = "Text-to-speech is not supported in this browser.";
    notice.classList.remove("hidden");
    return;
  }
  const langCode = currentLang === "kn" ? "kn-IN" : currentLang === "hi" ? "hi-IN" : "en-IN";
  const voices = window.speechSynthesis.getVoices();
  if (voices.length && !voices.some(v => v.lang.toLowerCase().startsWith(currentLang))) {
    notice.textContent = `Regional voice pack (${langCode}) unavailable on this device; using default browser voice.`;
    notice.classList.remove("hidden");
  } else {
    notice.classList.add("hidden");
  }
  window.speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = langCode;
  window.speechSynthesis.speak(u);
}

function updateHotspotsLegend() {
  const leg = document.getElementById("hotspotsLegend");
  if (currentLayer === "wqi" || currentLayer === "corridors") {
    leg.innerHTML = `<strong>${currentLayer === "corridors" ? "River Corridors + WQI" : "WQI Scale"}</strong><br/>🟢 ≤50 Compliant | 🟡 51–80 Moderate | 🟠 81–120 High | 🔴 >120 Critical`;
  } else if (currentLayer === "lisa") {
    leg.innerHTML = `<strong>Confirmed Pollution Clusters</strong><br/>🔴 Hotspot (5) | 🟢 Clean Cluster (8) | 🔵 Transitional (2) | 🟣 Isolated (4)`;
  } else {
    leg.innerHTML = `<strong>Localized River Hotspots</strong><br/>🟠 District mean ≤100 but local station >120 or fails safety (134 districts)`;
  }
}

function snapBudget(val) {
  const allowed = [5, 10, 15, 25, 40, 50];
  return allowed.reduce((a, b) => Math.abs(b - val) < Math.abs(a - val) ? b : a);
}

function updatePlannerView() {
  const rawK = Number(document.getElementById("budgetSlider").value);
  const K = snapBudget(rawK);
  const alpha = Number(document.getElementById("alphaSlider").value).toFixed(2);
  document.getElementById("budgetVal").textContent = K;
  document.getElementById("alphaVal").textContent = alpha;

  const sched = milpSchedules[`alpha_${alpha}_K_${K}`];
  plannerNewLayer.clearLayers();
  if (sched) {
    sched.selected_districts.forEach(s => {
      const d = districtsByKey[keyOf(s.State_Code, s.District_Code)];
      if (d) {
        L.circleMarker([d.centroid_lat, d.centroid_lon], { radius: 7, color: "#ffffff", weight: 2, fillColor: "#38bdf8", fillOpacity: 0.95 })
          .bindPopup(`<strong>Recommended New Station</strong><br/>${s.district_name}, ${s.state_name}<br/>Est. WQI: ${s.pred_wqi_2024}`).addTo(plannerNewLayer);
      }
    });
    document.getElementById("plannerTableBody").innerHTML = sched.selected_districts.map((s, i) =>
      `<tr><td>${i + 1}</td><td>${s.district_name}</td><td>${s.state_name}</td><td>${s.pred_wqi_2024}</td><td>${cleanConfidenceLabel(s.aoa_reliability_tier)}</td></tr>`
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
        { label: "Optimized Network (%)", data: rows.map(r => r.milp_weighted_coverage_pct), borderColor: "#38bdf8", tension: 0.25 },
        { label: "Standard Ranking (%)", data: rows.map(r => r.naive_weighted_coverage_pct), borderColor: "#ef4444", tension: 0.25 },
      ],
    },
    options: { plugins: { legend: { labels: { color: "#93a4c3", boxWidth: 12 } } }, scales: { x: { ticks: { color: "#93a4c3" } }, y: { ticks: { color: "#93a4c3" }, min: 0, max: 100 } } }
  });
}

function renderReportHistory() {
  const hist = JSON.parse(localStorage.getItem("aquaguard_reports") || "[]");
  const el = document.getElementById("reportHistory");
  if (!hist.length) { el.innerHTML = `<span class="hint">No citizen reports filed in this browser yet.</span>`; return; }
  el.innerHTML = hist.slice(0, 8).map(h => `<div><strong>${h.case_id}</strong> — ${h.concern} (${h.district}, ${h.state})</div>`).join("");
}

function buildComplaintLetterHtml(p) {
  const lab = p.cpcb_laboratory_reference, obs = p.citizen_field_observation, auth = p.spcb_authority;
  return `<!DOCTYPE html><html><head><meta charset="utf-8"><title>${p.case_id} - Official SPCB Complaint</title>
    <style>body{font-family:Georgia,serif;max-width:780px;margin:36px auto;color:#111827;line-height:1.55;padding:0 20px}h1{font-size:18px;text-transform:uppercase;border-bottom:2px solid #111827;padding-bottom:8px}h2{font-size:14px;margin-top:18px;border-bottom:1px solid #cbd5e1;padding-bottom:4px}table{width:100%;border-collapse:collapse;margin-top:8px;font-size:13px}th,td{border:1px solid #cbd5e1;padding:6px 8px;text-align:left}th{background:#f1f5f9}.tag{padding:2px 6px;font-size:11px;border:1px solid #94a3b8;border-radius:4px}@media print{body{margin:16px}}</style></head><body>
    <h1>Official Citizen Water Quality Complaint Letter</h1>
    <p><strong>Case ID:</strong> ${p.case_id} &nbsp;|&nbsp; <strong>Date (UTC):</strong> ${p.generated_utc}</p>
    <p><strong>To:</strong><br/>The Member Secretary,<br/><strong>${auth.name} (${auth.acronym})</strong><br/>District: ${auth.district}, State/UT: ${auth.state}</p>
    <p><strong>Subject:</strong> Urgent Field Report Regarding Observed Surface Water Pollution (${obs.observed_concern}) in ${auth.district}, ${auth.state}</p>
    <h2>1. Citizen Field Observation <span class="tag">UNVERIFIED FIELD REPORT</span></h2>
    <table><tr><th>Reported By</th><td>${obs.observer_name}</td></tr><tr><th>Coordinates</th><td>${obs.coordinates.lat}, ${obs.coordinates.lon}</td></tr><tr><th>Observed Issue</th><td>${obs.observed_concern}</td></tr><tr><th>Field Notes</th><td>${obs.field_notes}</td></tr></table>
    <h2>2. Nearest CPCB NWMP 2024 Laboratory Record <span class="tag">VERIFIED LAB RECORD</span></h2>
    <table><tr><th>Nearest Station</th><td>${lab.nearest_station_name} (${lab.nearest_station_code})</td></tr><tr><th>River / Distance</th><td>${lab.river_name} (${lab.distance_km} km away)</td></tr><tr><th>2024 Lab WQI</th><td>${lab.wqi_score} (${lab.pollution_archetype})</td></tr><tr><th>Key Parameters</th><td>DO: ${lab.do_mgl ?? "N/A"} mg/L | BOD: ${lab.bod_mgl ?? "N/A"} mg/L | pH: ${lab.ph ?? "N/A"} | FC: ${lab.fc_mpn ?? "N/A"} MPN/100mL</td></tr></table>
    <h2>3. Requested Action</h2>
    <p>I respectfully request ${auth.acronym} to inspect the reported ${obs.observed_concern.toLowerCase()} near (${obs.coordinates.lat}, ${obs.coordinates.lon}), collect water samples, and take action under the Water (Prevention and Control of Pollution) Act, 1974.</p>
    <p style="margin-top:28px;">Sincerely,<br/><strong>${obs.observer_name}</strong></p></body></html>`;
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
  dists.forEach(d => { districtsByKey[keyOf(d.State_Code, d.District_Code)] = d; });
  stationsData = sts;
  milpSchedules = scheds;
  sarLeontief = sar;
  sarLeontief.indexMap = {};
  sar.state_codes.forEach((sc, i) => { sarLeontief.indexMap[keyOf(sc, sar.district_codes[i])] = i; });
  auditSummary = aud;

  const states = [...new Set(dists.map(d => d.Census_State_Name))].sort();
  ["advState", "cmpState", "repState"].forEach(id => {
    document.getElementById(id).innerHTML = states.map(s => `<option value="${s}">${s}</option>`).join("");
  });

  // Home Overview Map
  homeMap = L.map("homeMap", { preferCanvas: true });
  homeTile = makeTileLayer(homeMap);
  homeLayer = L.geoJSON(gj, {
    style: f => {
      const d = districtsByKey[keyOf(f.properties.State_Code, f.properties.District_Code)];
      return { fillColor: wqiColor(d?.effective_wqi_2024), weight: 0.6, color: "#475569", fillOpacity: 0.78 };
    },
    onEachFeature: (f, l) => l.on("click", () => { selectDistrict(f.properties.State_Code, f.properties.District_Code); switchView("view-advisor"); })
  }).addTo(homeMap);
  homeMap.fitBounds(homeLayer.getBounds(), { padding: [16, 16] });

  // Hotspots & Cleanup Map
  hotspotsMap = L.map("hotspotsMap", { preferCanvas: true });
  hotspotsTile = makeTileLayer(hotspotsMap);
  stationLayer = L.layerGroup().addTo(hotspotsMap);
  hotspotsLayer = L.geoJSON(gj, {
    style: styleHotspotDistrict,
    onEachFeature: (f, l) => l.on("click", () => selectDistrict(f.properties.State_Code, f.properties.District_Code))
  }).addTo(hotspotsMap);
  hotspotsMap.fitBounds(hotspotsLayer.getBounds(), { padding: [18, 18] });

  // Planner Map
  plannerMap = L.map("plannerMap", { preferCanvas: true });
  plannerTile = makeTileLayer(plannerMap);
  plannerExistingLayer = L.layerGroup().addTo(plannerMap);
  plannerNewLayer = L.layerGroup().addTo(plannerMap);
  L.geoJSON(gj, { style: { fillColor: "#1e293b", weight: 0.6, color: "#334155", fillOpacity: 0.45 } }).addTo(plannerMap);
  sts.forEach(s => L.circleMarker([s.lat, s.lon], { radius: 2, color: "#94a3b8", fillOpacity: 0.5, weight: 0 }).addTo(plannerExistingLayer));
  plannerMap.fitBounds(homeLayer.getBounds(), { padding: [16, 16] });

  // Reporter Map
  reporterMap = L.map("reporterMap", { preferCanvas: true }).setView([20.5937, 78.9629], 4);
  reporterTile = makeTileLayer(reporterMap);
  reporterPin = L.marker([20.5937, 78.9629]).addTo(reporterMap);
  reporterMap.on("click", e => {
    document.getElementById("repLat").value = e.latlng.lat.toFixed(4);
    document.getElementById("repLon").value = e.latlng.lng.toFixed(4);
    reporterPin.setLatLng(e.latlng);
  });

  // Defaults
  const def = districtsByKey["29_555"] || dists[0];
  selectDistrict(def.State_Code, def.District_Code);
  const cmpDef = dists[1] || dists[0];
  compareKey = keyOf(cmpDef.State_Code, cmpDef.District_Code);
  document.getElementById("cmpState").value = cmpDef.Census_State_Name;
  populateDistrictSelect("cmpState", "cmpDistrict", cmpDef.Census_State_Name, compareKey);
  fillAdvisorCard(cmpDef, "cmp");

  renderWatchlist();
  updateHotspotsLegend();
  updatePlannerView();
  renderReportHistory();

  // Navigation & Theme & Language
  document.querySelectorAll(".nav-btn").forEach(b => b.addEventListener("click", () => switchView(b.dataset.view)));
  document.querySelectorAll(".launch-card").forEach(c => c.addEventListener("click", () => switchView(c.dataset.goto)));
  document.getElementById("ctaCheckDistrict").addEventListener("click", () => switchView("view-advisor"));
  document.getElementById("ctaReportIssue").addEventListener("click", () => switchView("view-reporter"));

  document.querySelectorAll(".lang-btn").forEach(btn => btn.addEventListener("click", () => {
    document.querySelectorAll(".lang-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    currentLang = btn.dataset.lang;
    fillAdvisorCard(districtsByKey[selectedKey], "adv");
    fillAdvisorCard(districtsByKey[compareKey], "cmp");
  }));

  document.getElementById("themeToggle").addEventListener("click", () => {
    isDark = !isDark;
    document.body.classList.toggle("theme-light", !isDark);
    document.getElementById("themeToggle").textContent = isDark ? "Light" : "Dark";
    const url = isDark ? ESRI_DARK : ESRI_LIGHT;
    [homeTile, hotspotsTile, plannerTile, reporterTile].forEach(t => { if (t) t.setUrl(url); });
  });

  // Advisor listeners
  document.getElementById("advState").addEventListener("change", e => {
    populateDistrictSelect("advState", "advDistrict", e.target.value);
    const [sc, dc] = document.getElementById("advDistrict").value.split("_");
    selectDistrict(sc, dc);
  });
  document.getElementById("advDistrict").addEventListener("change", e => {
    const [sc, dc] = e.target.value.split("_");
    selectDistrict(sc, dc);
  });
  document.getElementById("toggleCompareBtn").addEventListener("click", () => {
    const show = document.getElementById("compareControls").classList.toggle("hidden");
    document.getElementById("compareCol").classList.toggle("hidden", show);
    document.getElementById("advisorColumns").classList.toggle("comparing", !show);
  });
  document.getElementById("cmpState").addEventListener("change", e => {
    populateDistrictSelect("cmpState", "cmpDistrict", e.target.value);
    compareKey = document.getElementById("cmpDistrict").value;
    fillAdvisorCard(districtsByKey[compareKey], "cmp");
  });
  document.getElementById("cmpDistrict").addEventListener("change", e => {
    compareKey = e.target.value;
    fillAdvisorCard(districtsByKey[compareKey], "cmp");
  });
  document.getElementById("saveWatchlistBtn").addEventListener("click", () => {
    if (!selectedKey) return;
    const list = JSON.parse(localStorage.getItem("aquaguard_watchlist") || "[]");
    if (!list.includes(selectedKey)) list.unshift(selectedKey);
    localStorage.setItem("aquaguard_watchlist", JSON.stringify(list.slice(0, 8)));
    renderWatchlist();
  });

  // Voice & Alert Companion
  document.querySelectorAll(".chip").forEach(c => c.addEventListener("click", () => answerVoiceQuery(c.dataset.q)));
  document.getElementById("askBtn").addEventListener("click", () => answerVoiceQuery(document.getElementById("voiceInput").value));
  document.getElementById("speakBtn").addEventListener("click", () => speakText(document.getElementById("voiceAnswer").textContent));
  document.getElementById("copyAlertBtn").addEventListener("click", async () => {
    const d = districtsByKey[selectedKey];
    if (!d) return;
    const txt = `${d.Census_District_Name} (${d.Census_State_Name})\n${d[`water_summary_${currentLang}`]}\n${d[`farmer_advice_${currentLang}`]}\n${d[`health_advice_${currentLang}`]}`;
    await navigator.clipboard?.writeText(txt);
    document.getElementById("voiceAnswer").textContent = "Copied localized Citizen/Farmer Alert to clipboard.";
  });
  document.getElementById("micBtn").addEventListener("click", () => {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) { document.getElementById("voiceNotice").textContent = "Microphone input unsupported in this browser; please type your question."; document.getElementById("voiceNotice").classList.remove("hidden"); return; }
    const rec = new SR();
    rec.lang = currentLang === "kn" ? "kn-IN" : currentLang === "hi" ? "hi-IN" : "en-IN";
    rec.onresult = ev => { const t = ev.results[0][0].transcript; document.getElementById("voiceInput").value = t; speakText(answerVoiceQuery(t)); };
    rec.start();
  });

  // Hotspots listeners
  document.querySelectorAll("input[name='hotspotLayer']").forEach(r => r.addEventListener("change", e => {
    currentLayer = e.target.value; hotspotsLayer.setStyle(styleHotspotDistrict); updateHotspotsLegend();
  }));
  document.querySelectorAll(".tl-btn").forEach(b => b.addEventListener("click", () => {
    document.querySelectorAll(".tl-btn").forEach(x => x.classList.remove("active"));
    b.classList.add("active"); currentTimeline = b.dataset.yr; hotspotsLayer.setStyle(styleHotspotDistrict);
  }));
  document.getElementById("shockSlider").addEventListener("input", e => {
    currentShock = Number(e.target.value);
    document.getElementById("shockLabel").textContent = `${currentShock}%`;
    hotspotsLayer.setStyle(styleHotspotDistrict);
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

  // Planner listeners
  ["budgetSlider", "alphaSlider"].forEach(id => document.getElementById(id).addEventListener("input", updatePlannerView));

  // Reporter listeners
  document.getElementById("repState").addEventListener("change", e => {
    populateDistrictSelect("repState", "repDistrict", e.target.value);
    const [sc, dc] = document.getElementById("repDistrict").value.split("_");
    selectDistrict(sc, dc);
  });
  document.getElementById("repDistrict").addEventListener("change", e => {
    const [sc, dc] = e.target.value.split("_");
    selectDistrict(sc, dc);
  });

  document.getElementById("submitReportBtn").addEventListener("click", async () => {
    const [sc, dc] = (document.getElementById("repDistrict").value || selectedKey || "00_000").split("_");
    const res = await fetch("/api/complaint-report", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        lat: Number(document.getElementById("repLat").value),
        lon: Number(document.getElementById("repLon").value),
        state_code: sc, district_code: dc,
        concern_type: document.getElementById("repConcern").value,
        observer_name: document.getElementById("repObserver").value,
        notes: document.getElementById("repNotes").value,
      }),
    });
    const p = await res.json();
    const rand4 = String(Math.floor(1000 + Math.random() * 9000));
    p.case_id = `AQG-${p.spcb_authority.acronym}-2026-${rand4}`;
    lastComplaintPayload = p;

    document.getElementById("repCaseId").textContent = p.case_id;
    document.getElementById("reportPreviewBody").innerHTML = `
      <div class="cmp-box"><strong>Citizen Field Observation (Unverified)</strong><br/>Issue: ${p.citizen_field_observation.observed_concern}<br/>Coords: ${p.citizen_field_observation.coordinates.lat}, ${p.citizen_field_observation.coordinates.lon}<br/>Notes: ${p.citizen_field_observation.field_notes}</div>
      <div class="cmp-box"><strong>Nearest CPCB Laboratory Record (${p.cpcb_laboratory_reference.distance_km} km)</strong><br/>Station: ${p.cpcb_laboratory_reference.nearest_station_name}<br/>WQI: ${p.cpcb_laboratory_reference.wqi_score} | BOD: ${p.cpcb_laboratory_reference.bod_mgl ?? "N/A"} mg/L | FC: ${p.cpcb_laboratory_reference.fc_mpn ?? "N/A"} MPN</div>`;
    document.getElementById("reportPreviewCard").classList.remove("hidden");

    const hist = JSON.parse(localStorage.getItem("aquaguard_reports") || "[]");
    hist.unshift({ case_id: p.case_id, concern: p.citizen_field_observation.observed_concern, district: p.spcb_authority.district, state: p.spcb_authority.state });
    localStorage.setItem("aquaguard_reports", JSON.stringify(hist.slice(0, 15)));
    renderReportHistory();
  });

  document.getElementById("printComplaintBtn").addEventListener("click", () => {
    if (!lastComplaintPayload) return;
    const w = window.open("", "_blank", "width=860,height=900");
    if (!w) { alert("Please allow pop-ups to print or save as PDF."); return; }
    w.document.open(); w.document.write(buildComplaintLetterHtml(lastComplaintPayload)); w.document.close();
    w.focus(); setTimeout(() => w.print(), 250);
  });
  document.getElementById("downloadComplaintBtn").addEventListener("click", () => {
    if (!lastComplaintPayload) return;
    const blob = new Blob([buildComplaintLetterHtml(lastComplaintPayload)], { type: "text/html" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${lastComplaintPayload.case_id}_SPCB_Complaint.html`;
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
