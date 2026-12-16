"""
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
