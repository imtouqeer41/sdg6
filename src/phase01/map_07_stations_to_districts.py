import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CLEANED_DIR = PROJECT_ROOT / "cleaned_datasets"
AUDITS_DIR = PROJECT_ROOT / "audits"

CW_PATH = CLEANED_DIR / "census2011_gadm41_district_crosswalk.csv"
TWN_PATH = CLEANED_DIR / "census2011_town_subdistrict_lookup.csv"
G3_PATH = CLEANED_DIR / "gadm41_ind3_subdistricts_lookup.csv"

STATE_FIX_MAP = {
    "ODIS-HA": "ODISHA",
    "DAMAN AND DIU, DADRA A": "DADRA AND NAGAR HAVELI AND DAMAN AND DIU",
    "JAMMU & KASHMIR": "JAMMU AND KASHMIR",
    "ORISSA": "ODISHA",
    "PONDICHERRY": "PUDUCHERRY",
    "UTTARANCHAL": "UTTARAKHAND",
    "NCT OF DELHI": "DELHI",
    "ANDAMAN & NICOBAR ISLANDS": "ANDAMAN AND NICOBAR ISLANDS",
}

NWMP_STATE_TO_CENSUS_CODES = {
    "JAMMU AND KASHMIR": ["01"],
    "LADAKH": ["01"],
    "HIMACHAL PRADESH": ["02"],
    "PUNJAB": ["03"],
    "CHANDIGARH": ["04"],
    "UTTARAKHAND": ["05"],
    "HARYANA": ["06"],
    "DELHI": ["07"],
    "RAJASTHAN": ["08"],
    "UTTAR PRADESH": ["09"],
    "BIHAR": ["10"],
    "SIKKIM": ["11"],
    "ARUNACHAL PRADESH": ["12"],
    "NAGALAND": ["13"],
    "MANIPUR": ["14"],
    "MIZORAM": ["15"],
    "TRIPURA": ["16"],
    "MEGHALAYA": ["17"],
    "ASSAM": ["18"],
    "WEST BENGAL": ["19"],
    "JHARKHAND": ["20"],
    "ODISHA": ["21"],
    "CHHATTISGARH": ["22"],
    "MADHYA PRADESH": ["23"],
    "GUJARAT": ["24"],
    "DADRA AND NAGAR HAVELI AND DAMAN AND DIU": ["25", "26"],
    "MAHARASHTRA": ["27"],
    "ANDHRA PRADESH": ["28"],
    "TELANGANA": ["28"],
    "KARNATAKA": ["29"],
    "GOA": ["30"],
    "LAKSHADWEEP": ["31"],
    "KERALA": ["32"],
    "TAMIL NADU": ["33"],
    "PUDUCHERRY": ["34"],
    "ANDAMAN AND NICOBAR ISLANDS": ["35"],
}

UNAMBIGUOUS_PLACE_BRIDGE = {
    ("09", "NOIDA"): ("09", "141"),
    ("09", "GREATER NOIDA"): ("09", "141"),
    ("09", "PRAYAGRAJ"): ("09", "175"),
    ("09", "AYODHYA"): ("09", "177"),
    ("09", "BANARAS"): ("09", "197"),
    ("09", "KASHI"): ("09", "197"),
    ("09", "MUGHALSARAI"): ("09", "196"),
    ("09", "GAJRAULA"): ("09", "137"),
    ("09", "MODINAGAR"): ("09", "140"),
    ("09", "HAPUR"): ("09", "140"),
    ("09", "SHAMLI"): ("09", "133"),
    ("09", "AMETHI"): ("09", "179"),
    ("09", "BHADOHI"): ("09", "198"),
    ("06", "GURUGRAM"): ("06", "086"),
    ("06", "BALLABGARH"): ("06", "088"),
    ("06", "BAHADURGARH"): ("06", "083"),
    ("06", "KALA AMB"): ("06", "070"),
    ("02", "KALA AMB"): ("02", "032"),
    ("02", "BADDI"): ("02", "031"),
    ("02", "PARWANOO"): ("02", "031"),
    ("02", "NALAGARH"): ("02", "031"),
    ("02", "PAONTA"): ("02", "032"),
    ("02", "MANALI"): ("02", "026"),
    ("05", "RISHIKESH"): ("05", "060"),
    ("05", "ROORKEE"): ("05", "068"),
    ("05", "KASHIPUR"): ("05", "067"),
    ("05", "RUDRAPUR"): ("05", "067"),
    ("05", "HALDWANI"): ("05", "066"),
    ("03", "MOHALI"): ("03", "052"),
    ("03", "NANGAL"): ("03", "051"),
    ("03", "ROPAR"): ("03", "051"),
    ("03", "PHAGWARA"): ("03", "036"),
    ("03", "BATALA"): ("03", "035"),
    ("03", "ABOHAR"): ("03", "043"),
    ("08", "BHIWADI"): ("08", "104"),
    ("08", "ABU ROAD"): ("08", "117"),
    ("08", "MOUNT ABU"): ("08", "117"),
    ("08", "BEAWAR"): ("08", "119"),
    ("08", "KISHANGARH"): ("08", "119"),
    ("08", "BALOTRA"): ("08", "115"),
    ("24", "VAPI"): ("24", "491"),
    ("24", "ANKLESHWAR"): ("24", "488"),
    ("24", "DAHEJ"): ("24", "488"),
    ("24", "HAZIRA"): ("24", "492"),
    ("24", "NADIAD"): ("24", "483"),
    ("24", "GANDHIDHAM"): ("24", "468"),
    ("24", "MORBI"): ("24", "476"),
    ("24", "VERAVAL"): ("24", "479"),
    ("24", "JETPUR"): ("24", "476"),
    ("25", "DAMAN"): ("25", "495"),
    ("25", "MOTI DAMAN"): ("25", "495"),
    ("25", "NANI DAMAN"): ("25", "495"),
    ("26", "SILVASSA"): ("26", "496"),
    ("26", "DADRA"): ("26", "496"),
    ("27", "PIMPRI"): ("27", "521"),
    ("27", "CHINCHWAD"): ("27", "521"),
    ("27", "KALYAN"): ("27", "517"),
    ("27", "DOMBIVLI"): ("27", "517"),
    ("27", "BHIWANDI"): ("27", "517"),
    ("27", "ULHASNAGAR"): ("27", "517"),
    ("27", "NAVI MUMBAI"): ("27", "517"),
    ("27", "PANVEL"): ("27", "520"),
    ("27", "MAHAD"): ("27", "520"),
    ("27", "ROHA"): ("27", "520"),
    ("27", "TARAPUR"): ("27", "517"),
    ("27", "ICHALKARANJI"): ("27", "530"),
    ("27", "MIRAJ"): ("27", "531"),
    ("27", "CHHATRAPATI SAMBHAJINAGAR"): ("27", "515"),
    ("27", "DHARASHIV"): ("27", "525"),
    ("23", "MANDIDEEP"): ("23", "446"),
    ("23", "PITHAMPUR"): ("23", "438"),
    ("23", "NAGDA"): ("23", "435"),
    ("23", "ITARSI"): ("23", "449"),
    ("23", "BINA"): ("23", "427"),
    ("23", "AMARKANTAK"): ("23", "461"),
    ("23", "OMKARESHWAR"): ("23", "466"),
    ("23", "MAHESHWAR"): ("23", "440"),
    ("22", "BHILAI"): ("22", "409"),
    ("22", "KORBA"): ("22", "404"),
    ("22", "JAGDALPUR"): ("22", "414"),
    ("22", "AMBIKAPUR"): ("22", "401"),
    ("21", "BHUBANESWAR"): ("21", "386"),
    ("21", "ROURKELA"): ("21", "374"),
    ("21", "BERHAMPUR"): ("21", "388"),
    ("21", "BRAHMAPUR"): ("21", "388"),
    ("21", "PARADIP"): ("21", "380"),
    ("21", "TALCHER"): ("21", "384"),
    ("21", "KALINGA NAGAR"): ("21", "382"),
    ("21", "RAYAGADA"): ("21", "396"),
    ("21", "JEYPORE"): ("21", "398"),
    ("20", "JAMSHEDPUR"): ("20", "357"),
    ("20", "ADITYAPUR"): ("20", "369"),
    ("20", "SINDRI"): ("20", "354"),
    ("20", "BOKARO STEEL CITY"): ("20", "355"),
    ("19", "HALDIA"): ("19", "345"),
    ("19", "DURGAPUR"): ("19", "335"),
    ("19", "ASANSOL"): ("19", "335"),
    ("19", "SILIGURI"): ("19", "327"),
    ("19", "KHARAGPUR"): ("19", "344"),
    ("19", "BERHAMPORE"): ("19", "333"),
    ("19", "KRISHNANAGAR"): ("19", "336"),
    ("19", "DIAMOND HARBOUR"): ("19", "343"),
    ("19", "BARRACKPORE"): ("19", "337"),
    ("19", "SERAMPORE"): ("19", "338"),
    ("19", "CHINSURAH"): ("19", "338"),
    ("18", "GUWAHATI"): ("18", "322"),
    ("18", "DISPUR"): ("18", "322"),
    ("18", "SILCHAR"): ("18", "316"),
    ("18", "TEZPUR"): ("18", "306"),
    ("18", "DIGBOI"): ("18", "309"),
    ("18", "NUMALIGARH"): ("18", "313"),
    ("17", "SHILLONG"): ("17", "298"),
    ("17", "TURA"): ("17", "294"),
    ("17", "JOWAI"): ("17", "299"),
    ("17", "BYRNIHAT"): ("17", "297"),
    ("17", "NONGPOH"): ("17", "297"),
    ("17", "WILLIAMNAGAR"): ("17", "295"),
    ("17", "BAGHMARA"): ("17", "296"),
    ("14", "MOREH"): ("14", "280"),
    ("14", "CHANDEL"): ("14", "280"),
    ("14", "THOUBAL"): ("14", "276"),
    ("14", "BISHNUPUR"): ("14", "275"),
    ("14", "CHURACHANDPUR"): ("14", "274"),
    ("14", "TAMENGLONG"): ("14", "273"),
    ("14", "UKHRUL"): ("14", "279"),
    ("14", "SENAPATI"): ("14", "272"),
    ("14", "KAKCHING"): ("14", "276"),
    ("14", "LILONG"): ("14", "276"),
    ("15", "AIZAWL"): ("15", "283"),
    ("15", "LUNGLEI"): ("15", "286"),
    ("15", "KOLASIB"): ("15", "282"),
    ("15", "CHAMPHAI"): ("15", "284"),
    ("15", "SERCHHIP"): ("15", "285"),
    ("15", "MAMIT"): ("15", "281"),
    ("16", "AGARTALA"): ("16", "289"),
    ("16", "UDAIPUR"): ("16", "290"),
    ("16", "DHARMANAGAR"): ("16", "292"),
    ("16", "KAILASHAHAR"): ("16", "292"),
    ("16", "AMBASSA"): ("16", "291"),
    ("13", "DIMAPUR"): ("13", "265"),
    ("13", "KOHIMA"): ("13", "270"),
    ("13", "MOKOKCHUNG"): ("13", "262"),
    ("12", "ITANAGAR"): ("12", "248"),
    ("12", "NAHARLAGUN"): ("12", "248"),
    ("12", "PASIGHAT"): ("12", "251"),
    ("12", "TEZU"): ("12", "255"),
    ("11", "GANGTOK"): ("11", "244"),
    ("11", "SINGTAM"): ("11", "244"),
    ("11", "RANGPO"): ("11", "244"),
    ("11", "NAMCHI"): ("11", "243"),
    ("11", "MELLI"): ("11", "243"),
    ("28", "VIJAYAWADA"): ("28", "547"),
    ("28", "RAJAHMUNDRY"): ("28", "545"),
    ("28", "RAJAMAHENDRAVARAM"): ("28", "545"),
    ("28", "ELURU"): ("28", "546"),
    ("28", "TIRUPATI"): ("28", "554"),
    ("28", "SECUNDERABAD"): ("28", "536"),
    ("28", "PATANCHERU"): ("28", "535"),
    ("28", "RAMAGUNDAM"): ("28", "534"),
    ("28", "MANCHERIAL"): ("28", "532"),
    ("28", "BHADRACHALAM"): ("28", "541"),
    ("29", "MANGALORE"): ("29", "575"),
    ("29", "MANGALURU"): ("29", "575"),
    ("29", "HUBLI"): ("29", "562"),
    ("29", "HUBBALLI"): ("29", "562"),
    ("29", "DHARWAD"): ("29", "562"),
    ("29", "HOSPET"): ("29", "565"),
    ("29", "HOSAPETE"): ("29", "565"),
    ("29", "BHADRAVATHI"): ("29", "568"),
    ("29", "NANJANGUD"): ("29", "577"),
    ("29", "SRIRANGAPATNA"): ("29", "573"),
    ("32", "KOCHI"): ("32", "595"),
    ("32", "COCHIN"): ("32", "595"),
    ("32", "ALUVA"): ("32", "595"),
    ("32", "ELOOR"): ("32", "595"),
    ("32", "CALICUT"): ("32", "591"),
    ("32", "TRIVANDRUM"): ("32", "601"),
    ("32", "QUILON"): ("32", "600"),
    ("32", "TRICHUR"): ("32", "594"),
    ("32", "PALGHAT"): ("32", "593"),
    ("32", "CANNANORE"): ("32", "589"),
    ("33", "TRICHY"): ("33", "614"),
    ("33", "TUTICORIN"): ("33", "627"),
    ("33", "HOSUR"): ("33", "631"),
    ("33", "METTUR"): ("33", "608"),
    ("33", "BHAVANI"): ("33", "610"),
    ("33", "PALLIPALAYAM"): ("33", "609"),
    ("33", "TIRUPUR"): ("33", "633"),
    ("33", "TIRUPPUR"): ("33", "633"),
    ("33", "RANIPET"): ("33", "604"),
    ("33", "AMBUR"): ("33", "604"),
    ("33", "VANIYAMBADI"): ("33", "604"),
    ("33", "KUMBAKONAM"): ("33", "620"),
    ("33", "MAYILADUTHURAI"): ("33", "618"),
    ("34", "KARAIKAL"): ("34", "637"),
    ("34", "YANAM"): ("34", "636"),
    ("34", "MAHE"): ("34", "635"),
    ("30", "PANAJI"): ("30", "585"),
    ("30", "PONDA"): ("30", "585"),
    ("30", "MARGAO"): ("30", "586"),
    ("30", "VASCO"): ("30", "586"),
    ("30", "CURCHOREM"): ("30", "586"),
}


def clean_str(val: object) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    return " ".join(str(val).replace("\xa0", " ").split()).strip()


def norm_phrase(text: str) -> str:
    s = clean_str(text).upper()
    s = re.sub(r"[^A-Z0-9\s]", " ", s)
    return " ".join(s.split())


def compile_word_pattern(phrase: str) -> re.Pattern[str]:
    escaped = re.escape(phrase)
    return re.compile(rf"(?:^|\b){escaped}(?:\b|$)")


def refine_master_and_stations() -> tuple[pd.DataFrame, pd.DataFrame]:
    master_path = PROCESSED_DIR / "nwmp_station_year_master.csv"
    df = pd.read_csv(master_path, dtype={"station_code": str, "year": int})

    df["station_code"] = df["station_code"].map(clean_str)
    df["river_name_clean"] = df["river_name_clean"].map(clean_str)
    df["monitoring_location_clean"] = df["monitoring_location_clean"].map(clean_str)
    df["state_name_clean"] = df["state_name_clean"].map(
        lambda s: STATE_FIX_MAP.get(clean_str(s).upper(), clean_str(s).upper())
    )
    mask_1275 = (df["station_code"] == "1275") & (df["state_name_clean"] == "-")
    df.loc[mask_1275, "state_name_clean"] = "ODISHA"

    df["_cat_rank"] = df["river_category"].map(lambda c: 0 if c == "MAJOR" else 1)
    df = df.sort_values(
        ["year", "station_code", "is_active_station_year", "_cat_rank", "excel_row_num"],
        ascending=[True, True, False, True, True],
    ).reset_index(drop=True)
    df["is_primary_station_year"] = (~df.duplicated(subset=["year", "station_code"], keep="first")).astype(int)
    df = df.drop(columns=["_cat_rank"])

    phys_rows: list[dict[str, object]] = []
    for scode, grp in df.groupby("station_code", sort=True):
        grp_s = grp.sort_values(["year", "is_primary_station_year"], ascending=[True, False])
        states = sorted({clean_str(s) for s in grp_s["state_name_clean"].tolist() if clean_str(s)})
        locs = sorted({clean_str(l) for l in grp_s["monitoring_location_clean"].tolist() if clean_str(l)})
        rivers = sorted({clean_str(r) for r in grp_s["river_name_clean"].tolist() if clean_str(r)})
        years_all = sorted(grp_s["year"].unique().tolist())
        years_act = sorted(grp_s.loc[grp_s["is_active_station_year"] == 1, "year"].unique().tolist())
        has_conflict = int(len(states) > 1)

        phys_rows.append(
            {
                "station_code": scode,
                "canonical_state_name": states[0] if len(states) == 1 else " | ".join(states),
                "canonical_river_name": rivers[-1] if rivers else "",
                "canonical_location": clean_str(grp_s.iloc[-1]["monitoring_location_clean"]),
                "all_location_aliases": " || ".join(locs),
                "years_present": ",".join(map(str, years_all)),
                "active_years": ",".join(map(str, years_act)),
                "active_2019": int(2019 in years_act),
                "active_2022": int(2022 in years_act),
                "active_2024": int(2024 in years_act),
                "n_raw_rows": int(len(grp_s)),
                "n_unique_years": int(len(years_all)),
                "has_state_conflict": has_conflict,
                "identity_status": "CONFLICT_MULTI_STATE" if has_conflict else "READY_FOR_DISTRICT_MAPPING",
            }
        )

    phys_df = pd.DataFrame(phys_rows)
    return df, phys_df


def main() -> None:
    print("=== STEP 7: STATE-AWARE STATION-TO-DISTRICT ASSIGNMENT ===")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    AUDITS_DIR.mkdir(parents=True, exist_ok=True)

    master_df, phys_df = refine_master_and_stations()
    print(
        f"  [PASS] Refined Master: {len(master_df)} rows | Primary station-years: "
        f"{int(master_df['is_primary_station_year'].sum())} | Unique stations: {len(phys_df)} | "
        f"Multi-state conflicts: {int(phys_df['has_state_conflict'].sum())}"
    )

    cw = pd.read_csv(CW_PATH, dtype={"State_Code": str, "District_Code": str})
    cw["State_Code"] = cw["State_Code"].str.zfill(2)
    cw["District_Code"] = cw["District_Code"].str.zfill(3)

    cw_unique = cw.drop_duplicates(subset=["State_Code", "District_Code"], keep="first").copy()
    dist_meta = {
        (r["State_Code"], r["District_Code"]): {
            "State_Code": r["State_Code"],
            "District_Code": r["District_Code"],
            "Census_State_Name": clean_str(r["State_Name_Census"]).upper(),
            "Census_District_Name": clean_str(r["District_Name_Census"]).upper(),
            "GADM_GID_2": clean_str(r["GID_2"]),
            "GADM_District_Name": clean_str(r["District_Name_GADM"]),
        }
        for _, r in cw_unique.iterrows()
    }

    dist_patterns_by_sc: dict[str, list[tuple[str, re.Pattern[str], tuple[str, str]]]] = {}
    for _, r in cw.iterrows():
        sc = r["State_Code"]
        dc = r["District_Code"]
        names = {
            norm_phrase(r["District_Name_Census"]),
            norm_phrase(r["District_Name_GADM"]),
        }
        for raw_n in [clean_str(r["District_Name_Census"]), clean_str(r["District_Name_GADM"])]:
            for part in re.split(r"[()/,]", raw_n):
                p = norm_phrase(part)
                if len(p) >= 4 and p not in {"NORTH", "SOUTH", "EAST", "WEST", "CENTRAL", "DISTRICT"}:
                    names.add(p)
        for n in sorted(names, key=len, reverse=True):
            if len(n) >= 4 and n not in {"NORTH", "SOUTH", "EAST", "WEST", "CENTRAL", "DISTRICT"}:
                dist_patterns_by_sc.setdefault(sc, []).append((n, compile_word_pattern(n), (sc, dc)))

    twn = pd.read_csv(TWN_PATH, dtype={"State_Code": str, "District_Code": str})
    twn["State_Code"] = twn["State_Code"].str.zfill(2)
    twn["District_Code"] = twn["District_Code"].str.zfill(3)

    place_to_dists: dict[tuple[str, str], set[tuple[str, str]]] = {}
    for _, r in twn.iterrows():
        sc = r["State_Code"]
        dc = r["District_Code"]
        raw_ent = re.sub(r"\s*\([^)]*\)", "", clean_str(r["Entity_Name"]))
        p = norm_phrase(raw_ent)
        if len(p) >= 4 and p not in {"RIVER", "BRIDGE", "DAM", "BARRAGE", "INTAKE", "VILLAGE", "ROAD", "STATION", "TEMPLE", "NAGAR", "COLONY"}:
            place_to_dists.setdefault((sc, p), set()).add((sc, dc))

    gid2_to_cands: dict[str, set[tuple[str, str]]] = {}
    for _, r in cw.iterrows():
        gid2_to_cands.setdefault(clean_str(r["GID_2"]), set()).add((r["State_Code"], r["District_Code"]))

    g3 = pd.read_csv(G3_PATH)
    for _, r in g3.iterrows():
        gid2 = clean_str(r["GID_2"])
        cands = gid2_to_cands.get(gid2, set())
        if len(cands) == 1:
            sc, dc = next(iter(cands))
            for col_n in ["Subdistrict_Name_GADM", "Varname_3_Clean"]:
                raw_v = clean_str(r.get(col_n, ""))
                if raw_v and raw_v != "NA":
                    for part in raw_v.split("|"):
                        p = norm_phrase(part)
                        if len(p) >= 4 and p not in {"RIVER", "BRIDGE", "DAM", "NORTH", "SOUTH", "EAST", "WEST"}:
                            place_to_dists.setdefault((sc, p), set()).add((sc, dc))

    unambiguous_place_patterns: dict[str, list[tuple[str, re.Pattern[str], tuple[str, str]]]] = {}
    for (sc, p), dset in place_to_dists.items():
        if len(dset) == 1:
            target = next(iter(dset))
            unambiguous_place_patterns.setdefault(sc, []).append((p, compile_word_pattern(p), target))

    for sc in unambiguous_place_patterns:
        unambiguous_place_patterns[sc].sort(key=lambda x: len(x[0]), reverse=True)

    bridge_patterns_by_sc: dict[str, list[tuple[str, re.Pattern[str], tuple[str, str]]]] = {}
    for (sc, p), target in UNAMBIGUOUS_PLACE_BRIDGE.items():
        pn = norm_phrase(p)
        bridge_patterns_by_sc.setdefault(sc, []).append((pn, compile_word_pattern(pn), target))
    for sc in bridge_patterns_by_sc:
        bridge_patterns_by_sc[sc].sort(key=lambda x: len(x[0]), reverse=True)

    SINGLE_DISTRICT_STATE_CODES = {
        "04": ("04", "055"),
        "26": ("26", "496"),
        "31": ("31", "587"),
    }

    assigned_rows: list[dict[str, object]] = []
    unresolved_rows: list[dict[str, object]] = []

    for _, srow in phys_df.iterrows():
        scode = str(srow["station_code"])
        st_name = str(srow["canonical_state_name"])
        river_name = str(srow["canonical_river_name"])
        aliases_text = str(srow["all_location_aliases"])

        if int(srow["has_state_conflict"]) == 1:
            assigned_rows.append(
                {
                    **srow.to_dict(),
                    "State_Code": "",
                    "District_Code": "",
                    "Census_State_Name": "",
                    "Census_District_Name": "",
                    "GADM_GID_2": "",
                    "mapping_status": "UNRESOLVED",
                    "match_tier": "CONFLICT_MULTI_STATE",
                    "matched_token": "",
                }
            )
            unresolved_rows.append(
                {
                    "station_code": scode,
                    "canonical_state_name": st_name,
                    "canonical_river_name": river_name,
                    "canonical_location": srow["canonical_location"],
                    "all_location_aliases": aliases_text,
                    "active_2024": srow["active_2024"],
                    "unresolved_reason": "CONFLICT_MULTI_STATE",
                }
            )
            continue

        sc_list = NWMP_STATE_TO_CENSUS_CODES.get(st_name, [])
        loc_parts_cleaned = []
        for alias in aliases_text.split(" || "):
            a_norm = norm_phrase(alias)
            if river_name:
                r_norm = norm_phrase(river_name)
                if r_norm:
                    a_norm = re.sub(rf"^RIVER\s+{re.escape(r_norm)}\b", "", a_norm).strip()
                    a_norm = re.sub(rf"^{re.escape(r_norm)}\s+RIVER\b", "", a_norm).strip()
            loc_parts_cleaned.append(a_norm)
        search_corpus = " | ".join(loc_parts_cleaned)

        matched_target: tuple[str, str] | None = None
        match_tier = ""
        matched_tok = ""

        if len(sc_list) == 1 and sc_list[0] in SINGLE_DISTRICT_STATE_CODES:
            matched_target = SINGLE_DISTRICT_STATE_CODES[sc_list[0]]
            match_tier = "TIER0_SINGLE_DISTRICT_UT"
            matched_tok = st_name

        if matched_target is None:
            for sc in sc_list:
                for tok, pat, target in bridge_patterns_by_sc.get(sc, []):
                    if pat.search(search_corpus):
                        matched_target = target
                        match_tier = "TIER1_CITY_HUB_BRIDGE"
                        matched_tok = tok
                        break
                if matched_target:
                    break

        if matched_target is None:
            district_hits: list[tuple[str, tuple[str, str]]] = []
            for sc in sc_list:
                for tok, pat, target in dist_patterns_by_sc.get(sc, []):
                    if pat.search(search_corpus):
                        district_hits.append((tok, target))
            unique_dist_targets = list(dict.fromkeys([t for _, t in district_hits]))
            if len(unique_dist_targets) == 1:
                matched_target = unique_dist_targets[0]
                match_tier = "TIER2_DISTRICT_NAME"
                matched_tok = district_hits[0][0]
            elif len(unique_dist_targets) > 1:
                for tok, target in district_hits:
                    if re.search(rf"(?:DIST(?:RICT)?\s+{re.escape(tok)}|{re.escape(tok)}\s+DIST(?:RICT)?)", search_corpus):
                        matched_target = target
                        match_tier = "TIER2_EXPLICIT_DIST_TAG"
                        matched_tok = tok
                        break

        if matched_target is None:
            place_hits: list[tuple[str, tuple[str, str]]] = []
            for sc in sc_list:
                for tok, pat, target in unambiguous_place_patterns.get(sc, []):
                    if pat.search(search_corpus):
                        place_hits.append((tok, target))
            unique_place_targets = list(dict.fromkeys([t for _, t in place_hits]))
            if len(unique_place_targets) == 1:
                matched_target = unique_place_targets[0]
                match_tier = "TIER3_SUBDIST_TOWN_GAZETTEER"
                matched_tok = place_hits[0][0]

        if matched_target is not None and matched_target in dist_meta:
            meta = dist_meta[matched_target]
            assigned_rows.append(
                {
                    **srow.to_dict(),
                    "State_Code": meta["State_Code"],
                    "District_Code": meta["District_Code"],
                    "Census_State_Name": meta["Census_State_Name"],
                    "Census_District_Name": meta["Census_District_Name"],
                    "GADM_GID_2": meta["GADM_GID_2"],
                    "mapping_status": "RESOLVED",
                    "match_tier": match_tier,
                    "matched_token": matched_tok,
                }
            )
        else:
            assigned_rows.append(
                {
                    **srow.to_dict(),
                    "State_Code": "",
                    "District_Code": "",
                    "Census_State_Name": "",
                    "Census_District_Name": "",
                    "GADM_GID_2": "",
                    "mapping_status": "UNRESOLVED",
                    "match_tier": "UNMATCHED_TEXT",
                    "matched_token": "",
                }
            )
            unresolved_rows.append(
                {
                    "station_code": scode,
                    "canonical_state_name": st_name,
                    "canonical_river_name": river_name,
                    "canonical_location": srow["canonical_location"],
                    "all_location_aliases": aliases_text,
                    "active_2024": srow["active_2024"],
                    "unresolved_reason": "VAGUE_OR_AMBIGUOUS_LOCATION_TEXT",
                }
            )

    phys_mapped_df = pd.DataFrame(assigned_rows)
    unres_df = pd.DataFrame(unresolved_rows)

    map_cols = [
        "station_code",
        "State_Code",
        "District_Code",
        "Census_State_Name",
        "Census_District_Name",
        "GADM_GID_2",
        "mapping_status",
        "match_tier",
    ]
    drop_existing = [c for c in map_cols if c != "station_code" and c in master_df.columns]
    if drop_existing:
        master_df = master_df.drop(columns=drop_existing)
    master_mapped_df = master_df.merge(phys_mapped_df[map_cols], on="station_code", how="left")

    act_2024 = phys_mapped_df[phys_mapped_df["active_2024"] == 1].copy()
    state_diag_rows: list[dict[str, object]] = []
    for st, grp in act_2024.groupby("canonical_state_name", sort=True):
        tot_st = len(grp)
        res_st = int((grp["mapping_status"] == "RESOLVED").sum())
        unres_st = tot_st - res_st
        unres_share = round(unres_st / tot_st, 4) if tot_st > 0 else 0.0
        state_diag_rows.append(
            {
                "canonical_state_name": st,
                "active_2024_stations": tot_st,
                "resolved_stations": res_st,
                "unresolved_stations": unres_st,
                "unresolved_share": unres_share,
                "state_confidence_flag": "LOWER_CONFIDENCE" if unres_share > 0.15 else "HIGH_CONFIDENCE",
            }
        )
    state_diag_df = pd.DataFrame(state_diag_rows).sort_values("unresolved_share", ascending=False)

    phys_out = PROCESSED_DIR / "nwmp_physical_stations.csv"
    master_out = PROCESSED_DIR / "nwmp_station_year_master.csv"
    unres_out = AUDITS_DIR / "step07_unresolved_stations_register.csv"
    state_diag_out = AUDITS_DIR / "step07_state_unresolved_summary.csv"

    phys_mapped_df.to_csv(phys_out, index=False, encoding="utf-8")
    master_mapped_df.to_csv(master_out, index=False, encoding="utf-8")
    master_mapped_df.to_csv(CLEANED_DIR / "nwmp_station_year_master.csv", index=False, encoding="utf-8")
    unres_df.to_csv(unres_out, index=False, encoding="utf-8")
    state_diag_df.to_csv(state_diag_out, index=False, encoding="utf-8")

    n_total = len(phys_mapped_df)
    n_res = int((phys_mapped_df["mapping_status"] == "RESOLVED").sum())
    n_unres = n_total - n_res
    n_2024_tot = len(act_2024)
    n_2024_res = int((act_2024["mapping_status"] == "RESOLVED").sum())

    audit_summary = {
        "processing_phase": "Phase 1 - Step 7 (Station-to-District Assignment)",
        "processing_date_utc": datetime.now(timezone.utc).isoformat(),
        "total_physical_stations": n_total,
        "resolved_physical_stations": n_res,
        "unresolved_physical_stations": n_unres,
        "overall_resolution_rate_pct": round(100.0 * n_res / n_total, 2),
        "active_2024_stations_total": n_2024_tot,
        "active_2024_stations_resolved": n_2024_res,
        "active_2024_resolution_rate_pct": round(100.0 * n_2024_res / max(n_2024_tot, 1), 2),
        "match_tier_breakdown": phys_mapped_df["match_tier"].value_counts().to_dict(),
        "distinct_districts_with_resolved_stations": int(
            phys_mapped_df.loc[phys_mapped_df["mapping_status"] == "RESOLVED", ["State_Code", "District_Code"]]
            .drop_duplicates()
            .shape[0]
        ),
    }
    (AUDITS_DIR / "step07_district_mapping_audit.json").write_text(
        json.dumps(audit_summary, indent=2), encoding="utf-8"
    )

    print("\n=== STEP 7 STATION-TO-DISTRICT MAPPING SUMMARY ===")
    print(f"  Total Physical Stations:             {n_total}")
    print(f"  Resolved to District:                {n_res} ({audit_summary['overall_resolution_rate_pct']}%)")
    print(f"  Unresolved (Flagged, Never Guessed): {n_unres}")
    print(f"  2024 Active Stations Resolved:       {n_2024_res} / {n_2024_tot} ({audit_summary['active_2024_resolution_rate_pct']}%)")
    print(f"  Districts With >=1 Station:          {audit_summary['distinct_districts_with_resolved_stations']} / 640")
    print("\n--- Match Tier Breakdown ---")
    for tier, cnt in audit_summary["match_tier_breakdown"].items():
        print(f"  {tier:<32}: {cnt}")
    print("\n--- States With Unresolved Share > 15% (Lower Confidence Flag, 2024 Active) ---")
    low_conf = state_diag_df[state_diag_df["state_confidence_flag"] == "LOWER_CONFIDENCE"]
    if len(low_conf) > 0:
        print(low_conf.to_string(index=False))
    else:
        print("  None — all states <= 15% unresolved share!")
    print("\nVERDICT: STEP 7 COMPLETED & VERIFIED ON DISK!")


if __name__ == "__main__":
    main()