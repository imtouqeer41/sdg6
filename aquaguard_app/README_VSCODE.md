# AquaGuard AI — VS Code Quick Start Guide

## Prerequisites
- Python 3.10+ (zero external pip dependencies required for `app.py`, or use `D:\6sdg6\venv\Scripts\python.exe`).
- A modern browser (Chrome, Edge, or Firefox).

## Running in VS Code
1. Open the `aquaguard_app` folder (or `D:\6sdg6`) in VS Code.
2. Open the integrated terminal (`Ctrl + ~`).
3. Run:
   ```powershell
   D:\6sdg6\venv\Scripts\python.exe aquaguard_app\app.py
   ```
   *(Or `python app.py` from inside `aquaguard_app/`.)*
4. Open `http://127.0.0.1:8050` in your browser.

## API Endpoints
- `GET /api/health` — Server status & dataset counts
- `GET /api/district/<state_code>/<district_code>` — Full district intelligence & EN/KN/HI summaries
- `GET /api/nearest-station?lat=12.97&lon=77.59` — Nearest active 2024 CPCB station + SPCB board
- `POST /api/complaint-report` — Compares citizen observation against CPCB lab record
