# Project Guardrails & Execution Rules (D:\6sdg6)

1. **Python Interpreter Lock:** Execute all Python scripts exclusively using `D:\6sdg6\venv\Scripts\python.exe`. Never invoke global `python` or global `pip`.
2. **Shell Environment:** Use Windows Command Prompt (`cmd`) syntax. Never pass unescaped `<`, `>`, or complex tuple strings in `python -c` one-liners that generate stray `('...` files; write `.py` files instead.
3. **Immutable Ground-Truth Data:** Treat `data/raw/`, `cleaned_datasets/`, `data/processed_locked_backup/`, and `audits_locked_backup/` as strictly read-only. Never re-run Phase 1–3 PDF/Excel scraping.
4. **Locked Verified Metrics (Must Remain Unchanged):**
   - Total districts: `640 / 640` (0 NaN demographics)
   - Resolved NWMP stations: `1,556 / 2,101` (`1,402` active in 2024)
   - Balanced Panel (2019–2024): `n = 299` districts (`Mean WQI 2019 = 76.19`, `2024 = 75.32`, paired `t = -0.884`, `p = 0.3774`, Wilcoxon `p = 0.6757`)
   - Spatial Lag SAR Model (`n = 364` connected districts): `Rho = 0.4459`, total spillover multiplier = `1.8047`
   - 4-Parameter Class B Bottlenecks: `272` unmonitored, `230` compliant, `138` non-compliant across BOD, Fecal Coliform, Low DO, and pH.
   