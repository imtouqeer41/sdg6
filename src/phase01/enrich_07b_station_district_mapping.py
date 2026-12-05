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

CURATED_STEP07B_BRIDGE = {
    ("24", "AHMEDABAD"): ("24", "474"),
    ("24", "DASCROI"): ("24", "474"),
    ("24", "HANSOL"): ("24", "474"),
    ("24", "HANSAOL"): ("24", "474"),
    ("24", "DHAROI"): ("24", "471"),
    ("24", "KHEROJ"): ("24", "472"),
    ("24", "SAMLAJI"): ("24", "472"),
    ("24", "ARVALI"): ("24", "472"),
    ("24", "KACHIGAON"): ("24", "491"),
    ("24", "UMETA"): ("24", "482"),
    ("24", "MUJPUR"): ("24", "486"),
    ("24", "MAHUDI"): ("24", "473"),
    ("24", "VAUTHA"): ("24", "474"),
    ("02", "SIRMOUR"): ("02", "032"),
    ("02", "PANDOH"): ("02", "027"),
    ("02", "AUT"): ("02", "027"),
    ("02", "LARJI"): ("02", "027"),
    ("02", "DEHAR"): ("02", "027"),
    ("02", "PONG DAM"): ("02", "024"),
    ("02", "PONG VILLAGE"): ("02", "024"),
    ("02", "DEHRAGOPIPUR"): ("02", "024"),
    ("02", "ALAMPUR"): ("02", "024"),
    ("02", "BHAKHRA"): ("02", "030"),
    ("02", "BHUNTER"): ("02", "026"),
    ("02", "MANIKARAN"): ("02", "026"),
    ("02", "TATAPANI"): ("02", "027"),
    ("02", "WANGTOO"): ("02", "034"),
    ("01", "SRG"): ("01", "010"),
    ("01", "GAWKADAL"): ("01", "010"),
    ("01", "CHATTABAL"): ("01", "010"),
    ("01", "CHUNT KOL"): ("01", "010"),
    ("01", "TAWI"): ("01", "021"),
    ("01", "BELICHARANA"): ("01", "021"),
    ("01", "CHATHA"): ("01", "021"),
    ("01", "UTTERBEHNI"): ("01", "022"),
    ("01", "VERINAG"): ("01", "014"),
    ("01", "LIDDER"): ("01", "014"),
    ("01", "LARIPORA"): ("01", "014"),
    ("01", "SONAMARG"): ("01", "011"),
    ("03", "FEROZEPUR"): ("03", "043"),
    ("03", "HUSSANIWALA"): ("03", "043"),
    ("03", "GOINDWAL"): ("03", "050"),
    ("03", "HARIKE"): ("03", "050"),
    ("03", "KIRATPUR SAHIB"): ("03", "051"),
    ("03", "NOORPUR BEDI"): ("03", "051"),
    ("03", "GHANOLI"): ("03", "051"),
    ("03", "BUNGA SAHIB"): ("03", "051"),
    ("03", "CHHATBIR"): ("03", "052"),
    ("03", "DHAKANSU"): ("03", "048"),
    ("03", "SANTOSHGARH"): ("03", "051"),
    ("06", "DHAKANSU"): ("06", "070"),
    ("05", "GHARMUKTESHWAR"): ("09", "140"),
    ("09", "FARRUKABAD"): ("09", "159"),
    ("09", "GHARMUKTESHWAR"): ("09", "140"),
    ("09", "JAJMAU"): ("09", "164"),
    ("09", "BHARAOGHAT"): ("09", "164"),
    ("09", "SHUKLAGANJ"): ("09", "156"),
    ("09", "NEEMSAR"): ("09", "154"),
    ("09", "BARNAWA"): ("09", "139"),
    ("09", "GAUGHAT"): ("09", "157"),
    ("09", "PIPRAGHAT"): ("09", "157"),
    ("09", "GANGAGANJ"): ("09", "157"),
    ("20", "DALTANGANJ"): ("20", "359"),
    ("20", "REHLA"): ("20", "359"),
    ("20", "RAJRAPPA"): ("20", "361"),
    ("20", "JAMADOBA"): ("20", "354"),
    ("20", "TELMUCHO"): ("20", "354"),
    ("20", "MAITHAN"): ("20", "354"),
    ("20", "GHATISLA"): ("20", "357"),
    ("20", "GALUDIH"): ("20", "357"),
    ("20", "BEHRAGORA"): ("20", "357"),
    ("20", "TILAYA"): ("20", "348"),
    ("20", "KONAR DAM"): ("20", "355"),
    ("20", "TENUGHAT"): ("20", "355"),
    ("20", "HATIA DAM"): ("20", "364"),
    ("20", "GATALSUD"): ("20", "364"),
    ("20", "MASANJORE"): ("20", "362"),
    ("20", "SANGI DALAN"): ("20", "352"),
    ("19", "BURDWAN"): ("19", "335"),
    ("19", "DISHERGARH"): ("19", "335"),
    ("19", "HOWRAH"): ("19", "341"),
    ("19", "SHIVPUR"): ("19", "341"),
    ("19", "PALTA"): ("19", "337"),
    ("19", "TRIBENI"): ("19", "338"),
    ("19", "GEONKHALI"): ("19", "345"),
    ("19", "MEDINIPORE"): ("19", "345"),
    ("19", "DURGA CHAK"): ("19", "345"),
    ("19", "NORGHAT"): ("19", "345"),
    ("19", "TARAPITH"): ("19", "334"),
    ("19", "GOPIBALLAVPUR"): ("19", "344"),
    ("19", "ALIPURDWAR"): ("19", "328"),
    ("19", "MALANCHA"): ("19", "337"),
    ("21", "JAJPUR"): ("21", "382"),
    ("21", "KABATABANDHA"): ("21", "382"),
    ("21", "DHARAMSHALA"): ("21", "382"),
    ("21", "DHARMASHALA"): ("21", "382"),
    ("21", "CHANDBALI"): ("21", "378"),
    ("21", "DHAMRA"): ("21", "378"),
    ("21", "SONEPUR"): ("21", "392"),
    ("21", "PARADEEP"): ("21", "380"),
    ("21", "BONAIGARH"): ("21", "374"),
    ("21", "MANDIRA DAM"): ("21", "374"),
    ("21", "RENGALI"): ("21", "384"),
    ("21", "SAMAL"): ("21", "384"),
    ("21", "JAYKAYPUR"): ("21", "396"),
    ("21", "AUL"): ("21", "379"),
    ("21", "RAJGHAT"): ("21", "377"),
    ("18", "PANDU"): ("18", "322"),
    ("18", "GERUKAMUKH"): ("18", "308"),
    ("18", "NIMATIGHAT"): ("18", "312"),
    ("18", "JOGIGHOPA"): ("18", "319"),
    ("18", "PANCHAGRAM"): ("18", "318"),
    ("18", "SADIA"): ("18", "309"),
    ("18", "SAPAKHOWA"): ("18", "309"),
    ("18", "DULIAJAN"): ("18", "310"),
    ("18", "KOHORA"): ("18", "313"),
    ("18", "ORANG"): ("18", "325"),
    ("18", "BANDARDEWA"): ("18", "307"),
    ("18", "MANGALDOI"): ("18", "325"),
    ("18", "NAGINI MORA"): ("18", "311"),
    ("17", "UMSHYRPI"): ("17", "298"),
    ("17", "RISA COLONY"): ("17", "298"),
    ("17", "DHANKETI"): ("17", "298"),
    ("17", "SMIT"): ("17", "298"),
    ("17", "SOHIONG"): ("17", "298"),
    ("17", "DIENGPASOH"): ("17", "298"),
    ("17", "DAWKI"): ("17", "299"),
    ("17", "NARTIANG"): ("17", "299"),
    ("17", "MYNSO"): ("17", "299"),
    ("17", "LESHKA"): ("17", "299"),
    ("17", "MYNDIHATI"): ("17", "299"),
    ("17", "SONAPUR"): ("17", "299"),
    ("17", "NANGSTOIN"): ("17", "296"),
    ("17", "RIANGDO"): ("17", "296"),
    ("17", "UMRAN"): ("17", "297"),
    ("14", "NAMBUL"): ("14", "277"),
    ("14", "MAHABALI"): ("14", "278"),
    ("14", "KOIRENGEI"): ("14", "278"),
    ("14", "PORAMPET"): ("14", "278"),
    ("14", "MINUTHONG"): ("14", "278"),
    ("14", "KANGLA SIPHAI"): ("14", "278"),
    ("14", "HUMP BRIDGE"): ("14", "277"),
    ("14", "HEIRANGOITHONG"): ("14", "277"),
    ("14", "NAOREMTHONG"): ("14", "277"),
    ("14", "SINGDA DAM"): ("14", "277"),
    ("14", "NONEY"): ("14", "273"),
    ("14", "MAPITHEL"): ("14", "279"),
    ("14", "KHUGA"): ("14", "274"),
    ("14", "ETHAI"): ("14", "275"),
    ("23", "BADWANI"): ("23", "441"),
    ("23", "BARMANGHAT"): ("23", "452"),
    ("23", "CHITRAKUT"): ("23", "429"),
    ("23", "BANSAGAR"): ("23", "460"),
    ("23", "CHACHAI"): ("23", "461"),
    ("23", "AMLAI"): ("23", "460"),
    ("23", "KAPILDHARA"): ("23", "461"),
    ("23", "TIGRA"): ("23", "421"),
    ("23", "NEMAWAR"): ("23", "437"),
    ("23", "MORTAKKA"): ("23", "466"),
    ("23", "BADWAH"): ("23", "440"),
    ("23", "NEPA NAGAR"): ("23", "467"),
    ("23", "BHOJPUR"): ("23", "446"),
    ("29", "SRI RANGAPATTANNA"): ("29", "573"),
    ("29", "HALAGUR"): ("29", "573"),
    ("29", "NARAYANPURA DAM"): ("29", "580"),
    ("29", "TINTINI"): ("29", "580"),
    ("29", "UGARKHURD"): ("29", "555"),
    ("29", "CHIKKODI"): ("29", "555"),
    ("29", "KAGWAD"): ("29", "555"),
    ("29", "HOLEHUNNUR"): ("29", "568"),
    ("29", "MALLESWARAM"): ("29", "570"),
    ("29", "AIHOLE"): ("29", "556"),
    ("29", "KUSHAL NAGAR"): ("29", "576"),
    ("29", "NAPOKULU"): ("29", "576"),
    ("29", "HOLENARASIPURA"): ("29", "574"),
    ("29", "YEDIYUR"): ("29", "571"),
    ("29", "JEWARGI"): ("29", "579"),
    ("29", "DHARMASTALA"): ("29", "575"),
    ("32", "THAKAZHY"): ("32", "598"),
    ("32", "KALLOOPARA"): ("32", "599"),
    ("32", "THUMPAMON"): ("32", "599"),
    ("32", "THONDRA"): ("32", "599"),
    ("32", "NEYYAR"): ("32", "601"),
    ("32", "KARAMANA"): ("32", "601"),
    ("32", "THIRURANGADY"): ("32", "592"),
    ("32", "KUTTIYADY"): ("32", "591"),
    ("32", "THALIPARAMBA"): ("32", "589"),
    ("32", "IRUMPANAM"): ("32", "595"),
    ("32", "KALADY"): ("32", "595"),
    ("32", "CHALIYAR"): ("32", "591"),
    ("33", "ADYAR"): ("33", "603"),
    ("33", "COOUM"): ("33", "603"),
    ("33", "ANNA NAGAR"): ("33", "603"),
    ("33", "NAPIER BRIDGE"): ("33", "603"),
    ("33", "KOTTURPURAM"): ("33", "603"),
    ("33", "BHAWANI"): ("33", "610"),
    ("33", "PARAMATHY"): ("33", "609"),
    ("33", "MADHUTHUKKULAM"): ("33", "633"),
    ("33", "PITCHAVARAM"): ("33", "617"),
    ("33", "MURAPPANADU"): ("33", "627"),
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


def clean_str(val: object) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    return " ".join(str(val).replace("\xa0", " ").split()).strip()


def norm_phrase(text: str) -> str:
    s = clean_str(text).upper()
    s = re.sub(r"\b(U/S|D/S|B/C|A/C)([A-Z]{4,})\b", r"\1 \2", s)
    s = re.sub(r"\bAT([A-Z]{5,})\b", r"AT \1", s)
    s = re.sub(r"[^A-Z0-9\s]", " ", s)
    return " ".join(s.split())


def compile_word_pattern(phrase: str) -> re.Pattern[str]:
    escaped = re.escape(phrase)
    return re.compile(rf"(?:^|\b){escaped}(?:\b|$)")


def main() -> None:
    print("=== STEP 7B: ENRICHMENT PASS FOR CPCB SPELLING VARIANTS & DAMS ===")
    phys_path = PROCESSED_DIR / "nwmp_physical_stations.csv"
    master_path = PROCESSED_DIR / "nwmp_station_year_master.csv"

    phys_df = pd.read_csv(phys_path, dtype={"station_code": str, "State_Code": str, "District_Code": str})
    master_df = pd.read_csv(master_path, dtype={"station_code": str, "year": int, "State_Code": str, "District_Code": str})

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
        }
        for _, r in cw_unique.iterrows()
    }

    bridge_patterns_by_sc: dict[str, list[tuple[str, re.Pattern[str], tuple[str, str]]]] = {}
    for (sc, p), target in CURATED_STEP07B_BRIDGE.items():
        pn = norm_phrase(p)
        bridge_patterns_by_sc.setdefault(sc, []).append((pn, compile_word_pattern(pn), target))
    for sc in bridge_patterns_by_sc:
        bridge_patterns_by_sc[sc].sort(key=lambda x: len(x[0]), reverse=True)

    dist_patterns_by_sc: dict[str, list[tuple[str, re.Pattern[str], tuple[str, str]]]] = {}
    for _, r in cw.iterrows():
        sc, dc = r["State_Code"], r["District_Code"]
        for raw_n in [clean_str(r["District_Name_Census"]), clean_str(r["District_Name_GADM"])]:
            for part in re.split(r"[()/,]", raw_n):
                p = norm_phrase(part)
                if len(p) >= 4 and p not in {"NORTH", "SOUTH", "EAST", "WEST", "CENTRAL", "DISTRICT"}:
                    dist_patterns_by_sc.setdefault(sc, []).append((p, compile_word_pattern(p), (sc, dc)))

    newly_resolved = 0
    unresolved_rows: list[dict[str, object]] = []

    for idx, srow in phys_df.iterrows():
        if clean_str(srow["mapping_status"]) == "RESOLVED":
            continue
        if int(srow["has_state_conflict"]) == 1:
            unresolved_rows.append(
                {
                    "station_code": srow["station_code"],
                    "canonical_state_name": srow["canonical_state_name"],
                    "canonical_river_name": clean_str(srow["canonical_river_name"]),
                    "canonical_location": clean_str(srow["canonical_location"]),
                    "all_location_aliases": clean_str(srow["all_location_aliases"]),
                    "active_2024": int(srow["active_2024"]),
                    "unresolved_reason": "CONFLICT_MULTI_STATE",
                }
            )
            continue

        st_name = clean_str(srow["canonical_state_name"])
        river_name = clean_str(srow["canonical_river_name"])
        aliases_text = clean_str(srow["all_location_aliases"])
        sc_list = NWMP_STATE_TO_CENSUS_CODES.get(st_name, [])

        loc_parts = []
        for alias in aliases_text.split(" || "):
            a_norm = norm_phrase(alias)
            if river_name:
                r_norm = norm_phrase(river_name)
                if r_norm:
                    a_norm = re.sub(rf"^RIVER\s+{re.escape(r_norm)}\b", "", a_norm).strip()
                    a_norm = re.sub(rf"^{re.escape(r_norm)}\s+RIVER\b", "", a_norm).strip()
            loc_parts.append(a_norm)
        search_corpus = " | ".join(loc_parts)

        matched_target: tuple[str, str] | None = None
        match_tier = ""
        matched_tok = ""

        for sc in sc_list:
            for tok, pat, target in bridge_patterns_by_sc.get(sc, []):
                if pat.search(search_corpus):
                    matched_target = target
                    match_tier = "TIER1B_CURATED_VARIANT_DAM"
                    matched_tok = tok
                    break
            if matched_target:
                break

        if matched_target is None:
            hits = []
            for sc in sc_list:
                for tok, pat, target in dist_patterns_by_sc.get(sc, []):
                    if pat.search(search_corpus):
                        hits.append((tok, target))
            uniq = list(dict.fromkeys([t for _, t in hits]))
            if len(uniq) == 1:
                matched_target = uniq[0]
                match_tier = "TIER2B_GLUED_SPLIT_DISTRICT"
                matched_tok = hits[0][0]

        if matched_target is not None and matched_target in dist_meta:
            meta = dist_meta[matched_target]
            phys_df.at[idx, "State_Code"] = meta["State_Code"]
            phys_df.at[idx, "District_Code"] = meta["District_Code"]
            phys_df.at[idx, "Census_State_Name"] = meta["Census_State_Name"]
            phys_df.at[idx, "Census_District_Name"] = meta["Census_District_Name"]
            phys_df.at[idx, "GADM_GID_2"] = meta["GADM_GID_2"]
            phys_df.at[idx, "mapping_status"] = "RESOLVED"
            phys_df.at[idx, "match_tier"] = match_tier
            phys_df.at[idx, "matched_token"] = matched_tok
            newly_resolved += 1
        else:
            unresolved_rows.append(
                {
                    "station_code": srow["station_code"],
                    "canonical_state_name": st_name,
                    "canonical_river_name": river_name,
                    "canonical_location": clean_str(srow["canonical_location"]),
                    "all_location_aliases": aliases_text,
                    "active_2024": int(srow["active_2024"]),
                    "unresolved_reason": "VAGUE_OR_AMBIGUOUS_LOCATION_TEXT",
                }
            )

    phys_df["State_Code"] = phys_df["State_Code"].fillna("").map(lambda x: str(x).zfill(2) if clean_str(x) else "")
    phys_df["District_Code"] = phys_df["District_Code"].fillna("").map(lambda x: str(x).zfill(3) if clean_str(x) else "")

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
    master_df = master_df.drop(columns=[c for c in map_cols if c != "station_code" and c in master_df.columns])
    master_df = master_df.merge(phys_df[map_cols], on="station_code", how="left")

    unres_df = pd.DataFrame(unresolved_rows)
    act_2024 = phys_df[phys_df["active_2024"] == 1].copy()

    state_diag_rows = []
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

    phys_df.to_csv(phys_path, index=False, encoding="utf-8")
    master_df.to_csv(master_path, index=False, encoding="utf-8")
    master_df.to_csv(CLEANED_DIR / "nwmp_station_year_master.csv", index=False, encoding="utf-8")
    unres_df.to_csv(AUDITS_DIR / "step07_unresolved_stations_register.csv", index=False, encoding="utf-8")
    state_diag_df.to_csv(AUDITS_DIR / "step07_state_unresolved_summary.csv", index=False, encoding="utf-8")

    n_total = len(phys_df)
    n_res = int((phys_df["mapping_status"] == "RESOLVED").sum())
    n_2024_tot = len(act_2024)
    n_2024_res = int((act_2024["mapping_status"] == "RESOLVED").sum())

    audit_summary = {
        "processing_phase": "Phase 1 - Step 7B (Enriched Station-to-District Assignment)",
        "processing_date_utc": datetime.now(timezone.utc).isoformat(),
        "newly_resolved_in_step07b": newly_resolved,
        "total_physical_stations": n_total,
        "resolved_physical_stations": n_res,
        "unresolved_physical_stations": n_total - n_res,
        "overall_resolution_rate_pct": round(100.0 * n_res / n_total, 2),
        "active_2024_stations_total": n_2024_tot,
        "active_2024_stations_resolved": n_2024_res,
        "active_2024_resolution_rate_pct": round(100.0 * n_2024_res / max(n_2024_tot, 1), 2),
        "match_tier_breakdown": phys_df["match_tier"].value_counts().to_dict(),
        "distinct_districts_with_resolved_stations": int(
            phys_df.loc[phys_df["mapping_status"] == "RESOLVED", ["State_Code", "District_Code"]]
            .drop_duplicates()
            .shape[0]
        ),
    }
    (AUDITS_DIR / "step07_district_mapping_audit.json").write_text(
        json.dumps(audit_summary, indent=2), encoding="utf-8"
    )

    print(f"  [PASS] Newly Resolved in Step 7B:    +{newly_resolved} stations")
    print(f"  [PASS] Total Resolved Stations:      {n_res} / {n_total} ({audit_summary['overall_resolution_rate_pct']}%)")
    print(f"  [PASS] 2024 Active Resolved:         {n_2024_res} / {n_2024_tot} ({audit_summary['active_2024_resolution_rate_pct']}%)")
    print(f"  [PASS] Districts With >=1 Station:   {audit_summary['distinct_districts_with_resolved_stations']} / 640")
    print(f"  [PASS] States >15% Unresolved:       {int((state_diag_df['state_confidence_flag'] == 'LOWER_CONFIDENCE').sum())}")
    print("\nVERDICT: STEP 7B COMPLETED & PHASE 1 LOCKED!")


if __name__ == "__main__":
    main()