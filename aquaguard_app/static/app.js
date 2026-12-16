let districtsData = [], districtsByKey = {}, stationsData = [], milpSchedules = {}, sarLeontief = {}, auditSummary = {};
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
