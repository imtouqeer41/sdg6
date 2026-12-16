let districtsData = [];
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
