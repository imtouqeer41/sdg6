let map, tileLayer, districtLayer, stationLayer, milpLayer;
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
