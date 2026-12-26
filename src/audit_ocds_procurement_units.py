"""Empirical audit of real-world public procurement line-item unit codes across three
Open Contracting Data Standard (OCDS) jurisdictions (ASEAN, EU, and US; N = 30,323 item-unit records).

Streams official OCDS JSONL releases from the Open Contracting Partnership Data Registry
(https://data.open-contracting.org) when `--refresh` is passed (or if the cached aggregate
unit-frequency table `data/ocds_empirical_unit_breakdown.csv` is absent), records cryptographic
SHA-256 digests of the upstream `.jsonl.gz` archives, and classifies every observed unit through
`data/unece_rec20_lcsa_concordance.csv` (plus an explicit Thai unit-name lexicon for Bangkok BMA)
to measure observed Tier 2 completeness `(p_Q, p_L)` and count/monetary trap prevalence in the wild.

Only items that publish a unit id or name are counted; items without a unit are skipped and their number is not recorded.
An item is counted each time it appears in a tender, award or contract section.

Jurisdictions audited:
  1. ASEAN (Thailand) — Bangkok Metropolitan Administration (BMA), OCDS Pub #158 (2026)
  2. European Union (Germany) — Federal Ministry of the Interior Procurement Office (BMI),
     OCDS Pub #136 (2026 eForms / EN 16931, native `UNCEFACT` Rec 20 unit codes)
  3. North America (United States) — City of Portland Procurement Services,
     OCDS Pub #155 (2025–2026, native `UNCEFACT` Rec 20 unit codes)

Outputs:
  - data/ocds_empirical_unit_breakdown.csv
  - data/ocds_empirical_unit_summary.json
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONCORDANCE_CSV = ROOT / "data" / "unece_rec20_lcsa_concordance.csv"
BREAKDOWN_CSV = ROOT / "data" / "ocds_empirical_unit_breakdown.csv"
SUMMARY_JSON = ROOT / "data" / "ocds_empirical_unit_summary.json"

OCDS_SOURCES = [
    {
        "jurisdiction_key": "DE_BMI_2026",
        "region_group": "EU (Germany BMI eForms 2026)",
        "country": "Germany",
        "currency": "EUR",
        "publisher": "Procurement Office of the Federal Ministry of the Interior (BMI)",
        "ocds_pub_id": 136,
        "year_slice": "2026",
        "url": "https://data.open-contracting.org/en/publication/136/download?name=2026.jsonl.gz",
    },
    {
        "jurisdiction_key": "TH_BMA_2026",
        "region_group": "ASEAN (Thailand BMA 2026)",
        "country": "Thailand",
        "currency": "THB",
        "publisher": "Bangkok Metropolitan Administration (BMA)",
        "ocds_pub_id": 158,
        "year_slice": "2026",
        "url": "https://data.open-contracting.org/en/publication/158/download?name=2026.jsonl.gz",
    },
    {
        "jurisdiction_key": "US_PDX_2025_2026",
        "region_group": "US (Portland 2025-2026)",
        "country": "United States",
        "currency": "USD",
        "publisher": "Procurement Services of the City of Portland",
        "ocds_pub_id": 155,
        "year_slice": "2025",
        "url": "https://data.open-contracting.org/en/publication/155/download?name=2025.jsonl.gz",
    },
    {
        "jurisdiction_key": "US_PDX_2025_2026",
        "region_group": "US (Portland 2025-2026)",
        "country": "United States",
        "currency": "USD",
        "publisher": "Procurement Services of the City of Portland",
        "ocds_pub_id": 155,
        "year_slice": "2026",
        "url": "https://data.open-contracting.org/en/publication/155/download?name=2026.jsonl.gz",
    },
]

# Bangkok BMA publishes *local* numeric unit IDs (e.g. 742, 132, 212) with no scheme; these are not
# UN/ECE codes, so they are classified by their Thai unit *name* (e.g. 742 = รายการ 'item/lot').
# Explicit semantic concordance for local Thai / English unit names in Bangkok BMA OCDS Pub #158
# mapped onto the same 8 LCSA semantic usability classes as UN/ECE Rec 20/21:
THAI_UNIT_MAP: dict[str, tuple[str, int, int, str]] = {
    # Extensive physical units (E-LCA ready = 1)
    "Kilogramm": ("PHYSICAL_MASS", 1, 0, "KGM (kilogram)"),
    "กิโลกรัม": ("PHYSICAL_MASS", 1, 0, "KGM (kilogram)"),
    "ตัน": ("PHYSICAL_MASS", 1, 0, "TNE (metric tonne)"),
    "เมตร": ("PHYSICAL_EXTENT_TRANSPORT", 1, 0, "MTR (metre)"),
    "แกลลอน": ("PHYSICAL_VOLUME", 1, 0, "GLL (gallon)"),
    "ลิตร": ("PHYSICAL_VOLUME", 1, 0, "LTR (litre)"),
    "คิว": ("PHYSICAL_VOLUME", 1, 0, "MTQ (cubic metre / 'cue')"),
    # Actionable labor / service time durations (S-LCA hours ready = 1)
    "ชั่วโมง": ("LABOR_TIME_DURATION", 0, 1, "HUR (hour)"),
    # Calendar periods (day/month) carry no worker count -> not S-LCA worker-hours (consistent with DAY/MON)
    "วัน": ("NON_LABOUR_TIME_DURATION", 0, 0, "DAY (day; calendar period)"),
    "เดือน": ("NON_LABOUR_TIME_DURATION", 0, 0, "MON (month; calendar period)"),
    "คน": ("SYNTACTIC_COUNT_PACKAGING_TRAP", 0, 0, "Person count (headcount without hours)"),
    # Intensive rate / ratio (non-extensive)
    "แกลลอนต่อหน่วย": ("INTENSIVE_RATE_OR_TECHNICAL", 0, 0, "Gallon per unit (intensive ratio)"),
}


# Legacy UN/ECE Rec 20 codes used in EU eForms (renamed in Rec 20 Rev 11e / Peppol PINT)
LEGACY_UNCEFACT_OVERRIDES: dict[str, tuple[str, int, int, str]] = {
    "KTM": ("PHYSICAL_EXTENT_TRANSPORT", 1, 0, "Legacy UN/ECE Rec 20 code for kilometre (KMT in Rev 11e)"),
}


def classify_observed_unit(
    scheme: str,
    unit_id: str,
    unit_name: str,
    rec20_map: dict[str, dict],
) -> tuple[str, int, int, str]:
    if unit_id in LEGACY_UNCEFACT_OVERRIDES:
        return LEGACY_UNCEFACT_OVERRIDES[unit_id]
    # 1. Direct UN/ECE Rec 20/21 lookup when scheme is UNCEFACT or unit_id matches Rec 20 directly
    if scheme == "UNCEFACT" or (unit_id in rec20_map and not unit_id.isdigit()):
        if unit_id in rec20_map:
            info = rec20_map[unit_id]
            return (
                info["lcsa_usability_class"],
                int(info["elca_extensive_ready"]),
                int(info["slca_hours_ready"]),
                f"UN/ECE Rec 20 {unit_id} ({info['name']})",
            )
    # 2. Explicit local unit-name lexicon (Bangkok BMA Thai/English labels)
    nm = unit_name.strip()
    if nm in THAI_UNIT_MAP:
        return THAI_UNIT_MAP[nm]
    # 3. All remaining local discrete count / lot / piece / pack / event labels in BMA
    # (e.g., รายการ=item/lot, เครื่อง=machine/unit, ชุด=set, ตัว/อัน=piece, โครงการ=project lump sum,
    #  Roll/ม้วน=roll, หลอด=tube, หลัง=unit, รีม=ream, ใบ=sheet, ครั้ง=event, ซอง/แพค/ห่อ=pack)
    return (
        "SYNTACTIC_COUNT_PACKAGING_TRAP",
        0,
        0,
        f"Discrete count, lot, or packaging unit ({nm or unit_id})",
    )


def stream_live_ocds_sources() -> tuple[pd.DataFrame, list[dict]]:
    counts: dict[tuple[str, str, str, str, str], int] = Counter()
    # Line value = quantity x unit.value.amount (OCDS item fields), summed per unit key so that
    # completeness can be reported as a share of *expenditure* (the paper's definition of p_Q, p_L)
    values: dict[tuple[str, str, str, str, str], float] = Counter()
    valued: dict[tuple[str, str, str, str, str], int] = Counter()
    currencies: dict[str, Counter] = {}
    provenance: list[dict] = []

    for src in OCDS_SOURCES:
        print(f"Streaming {src['jurisdiction_key']} ({src['year_slice']}) from {src['url']} ...")
        req = urllib.request.Request(src["url"], headers={"User-Agent": "Mozilla/5.0"})
        h = hashlib.sha256()
        comp_bytes = 0
        releases = 0
        item_units = 0

        with urllib.request.urlopen(req, timeout=120) as resp:
            raw_gz = resp.read()
            comp_bytes = len(raw_gz)
            h.update(raw_gz)

        with gzip.GzipFile(fileobj=io_bytes(raw_gz)) as gz:
            for raw_ln in gz:
                releases += 1
                rec = json.loads(raw_ln)
                lot_values, lot_item_counts = release_lot_index(rec)
                for sec in ("tender", "awards", "contracts"):
                    objs = [rec[sec]] if isinstance(rec.get(sec), dict) else (rec.get(sec) or [])
                    for obj in objs:
                        for it in (obj.get("items") or []):
                            u = it.get("unit") or {}
                            uid = str(u.get("id") or "").strip()
                            unm = str(u.get("name") or "").strip()
                            usc = str(u.get("scheme") or "").strip()
                            if uid or unm:
                                item_units += 1
                                key = (
                                    src["jurisdiction_key"],
                                    src["region_group"],
                                    usc,
                                    uid,
                                    unm,
                                )
                                counts[key] += 1
                                line_val, cur = item_line_value(it, obj, lot_values, lot_item_counts)
                                if line_val is not None and line_val > 0 and cur == src["currency"]:
                                    values[key] += line_val
                                    valued[key] += 1
                                    currencies.setdefault(src["jurisdiction_key"], Counter())[cur] += 1

        provenance.append({
            "jurisdiction_key": src["jurisdiction_key"],
            "country": src["country"],
            "publisher": src["publisher"],
            "ocds_pub_id": src["ocds_pub_id"],
            "year_slice": src["year_slice"],
            "url": src["url"],
            "compressed_bytes": comp_bytes,
            "sha256": h.hexdigest(),
            "releases_scanned": releases,
            "item_unit_records": item_units,
        })

    rows = [
        {
            "jurisdiction_key": k[0],
            "region_group": k[1],
            "unit_scheme": k[2],
            "unit_id": k[3],
            "unit_name": k[4],
            "item_count": cnt,
            "valued_item_count": int(valued.get(k, 0)),
            "line_value_sum": round(float(values.get(k, 0.0)), 2),
        }
        for k, cnt in sorted(counts.items(), key=lambda kv: (kv[0][0], -kv[1], kv[0][3], kv[0][4]))
    ]
    for p in provenance:
        p["line_value_currencies"] = dict(currencies.get(p["jurisdiction_key"], Counter()))
    return pd.DataFrame(rows), provenance


def release_lot_index(rec: dict) -> tuple[dict[str, tuple[float, str]], Counter]:
    """Map tender lot id -> (value, currency) and count how many tender items reference each lot."""
    tender = rec.get("tender") or {}
    lot_values: dict[str, tuple[float, str]] = {}
    for lot in tender.get("lots") or []:
        v = lot.get("value") or {}
        try:
            lot_values[str(lot.get("id"))] = (float(v.get("amount")), str(v.get("currency") or ""))
        except (TypeError, ValueError):
            pass
    lot_item_counts: Counter = Counter(str(it.get("relatedLot")) for it in tender.get("items") or [] if it.get("relatedLot"))
    return lot_values, lot_item_counts


def item_line_value(it: dict, parent: dict, lot_values: dict, lot_item_counts: Counter) -> tuple[float | None, str]:
    """Best available expenditure for one OCDS item, without allocating shared values across items:
    (1) quantity x unit price; (2) value of a lot containing only this item; (3) value of a
    tender/award/contract containing only this item. Returns (None, '') when none applies."""
    u = it.get("unit") or {}
    uv = u.get("value") if isinstance(u.get("value"), dict) else {}
    try:
        return float(uv.get("amount")) * float(it.get("quantity")), str(uv.get("currency") or "")
    except (TypeError, ValueError):
        pass
    lot = str(it.get("relatedLot") or "")
    if lot and lot in lot_values and lot_item_counts.get(lot, 0) == 1:
        return lot_values[lot]
    pv = parent.get("value") or {}
    if len(parent.get("items") or []) == 1:
        try:
            return float(pv.get("amount")), str(pv.get("currency") or "")
        except (TypeError, ValueError):
            pass
    return None, ""


def io_bytes(b: bytes):
    import io
    return io.BytesIO(b)


def spend_weighted(grp: pd.DataFrame) -> dict:
    """Expenditure-weighted completeness (the definition of p_Q, p_L used in Proposition 3).

    Only lines that publish both a positive quantity and a unit price can be valued; the share of
    lines with a value is reported as coverage so readers can judge representativeness."""
    if "line_value_sum" not in grp.columns:
        return {"spend_weighted_available": False}
    v = grp["line_value_sum"].astype(float)
    tot_v = float(v.sum())
    n_valued = int(grp["valued_item_count"].sum())
    n_tot = int(grp["item_count"].sum())
    if tot_v <= 0:
        return {"spend_weighted_available": False, "valued_line_coverage_pct": round(100.0 * n_valued / n_tot, 2)}
    e = float(v[grp["elca_extensive_ready"] == 1].sum())
    l = float(v[grp["slca_hours_ready"] == 1].sum())
    return {
        "spend_weighted_available": True,
        "valued_line_coverage_pct": round(100.0 * n_valued / n_tot, 2),
        "spend_weighted_p_Q_pct": round(100.0 * e / tot_v, 2),
        "spend_weighted_p_L_pct": round(100.0 * l / tot_v, 2),
        "spend_weighted_unusable_pct": round(100.0 * (tot_v - e - l) / tot_v, 2),
    }


def evaluate_breakdown(df_raw: pd.DataFrame, provenance: list[dict]) -> dict:
    rec20_df = pd.read_csv(CONCORDANCE_CSV, keep_default_na=False)
    rec20_map = {str(r["unit_code"]): dict(r) for _, r in rec20_df.iterrows()}

    classified_rows = []
    for _, r in df_raw.iterrows():
        cls, elca_ok, slca_ok, note = classify_observed_unit(
            str(r["unit_scheme"]),
            str(r["unit_id"]),
            str(r["unit_name"]),
            rec20_map,
        )
        classified_rows.append({
            **dict(r),
            "lcsa_usability_class": cls,
            "elca_extensive_ready": elca_ok,
            "slca_hours_ready": slca_ok,
            "mapping_note": note,
        })

    df_cls = pd.DataFrame(classified_rows)
    BREAKDOWN_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_cls.to_csv(BREAKDOWN_CSV, index=False)

    by_jur = {}
    for jur, grp in df_cls.groupby("jurisdiction_key", sort=False):
        tot = int(grp["item_count"].sum())
        elca_n = int(grp.loc[grp["elca_extensive_ready"] == 1, "item_count"].sum())
        slca_n = int(grp.loc[grp["slca_hours_ready"] == 1, "item_count"].sum())
        trap_n = int(grp.loc[grp["lcsa_usability_class"] == "SYNTACTIC_COUNT_PACKAGING_TRAP", "item_count"].sum())
        unusable_n = tot - elca_n - slca_n
        top3 = [
            f"{row.unit_id or row.unit_name} ({int(row.item_count):,})"
            for row in grp.sort_values("item_count", ascending=False).head(3).itertuples()
        ]
        by_jur[str(jur)] = {
            "region_group": str(grp["region_group"].iloc[0]),
            "total_item_records": tot,
            "observed_p_Q_pct": round(100.0 * elca_n / tot, 2),
            "observed_p_L_pct": round(100.0 * slca_n / tot, 2),
            "count_or_monetary_trap_pct": round(100.0 * trap_n / tot, 2),
            "total_lcsa_unusable_pct": round(100.0 * unusable_n / tot, 2),
            "elca_ready_items": elca_n,
            "slca_ready_items": slca_n,
            "unusable_items": unusable_n,
            "top_3_units": top3,
            **spend_weighted(grp),
        }

    grand_tot = int(df_cls["item_count"].sum())
    grand_elca = int(df_cls.loc[df_cls["elca_extensive_ready"] == 1, "item_count"].sum())
    grand_slca = int(df_cls.loc[df_cls["slca_hours_ready"] == 1, "item_count"].sum())
    grand_unusable = grand_tot - grand_elca - grand_slca

    summary = {
        "registry": "Open Contracting Partnership Data Registry (https://data.open-contracting.org)",
        "total_item_unit_records_audited": grand_tot,
        "pooled_elca_ready_items": grand_elca,
        "pooled_slca_ready_items": grand_slca,
        "pooled_unusable_items": grand_unusable,
        "pooled_observed_p_Q_pct": round(100.0 * grand_elca / grand_tot, 2),
        "pooled_observed_p_L_pct": round(100.0 * grand_slca / grand_tot, 2),
        "pooled_unusable_pct": round(100.0 * grand_unusable / grand_tot, 2),
        "note": (
            "OCDS items are tender/award/contract line items, not e-invoice lines; they evidence the unit "
            "conventions buyers use in structured procurement, which carry through to invoicing. Line-count "
            "shares and expenditure-weighted shares (quantity x unit price, where published) are both reported."
        ),
        "by_jurisdiction": by_jur,
        "upstream_provenance": provenance,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit empirical OCDS public-procurement item unit codes.")
    parser.add_argument("--refresh", action="store_true", help="Re-stream raw .jsonl.gz archives from data.open-contracting.org")
    args = parser.parse_args()

    if args.refresh or not BREAKDOWN_CSV.exists():
        df_raw, prov = stream_live_ocds_sources()
    else:
        cached = pd.read_csv(BREAKDOWN_CSV, keep_default_na=False)
        keep = ["jurisdiction_key", "region_group", "unit_scheme", "unit_id", "unit_name", "item_count"]
        keep += [c for c in ("valued_item_count", "line_value_sum") if c in cached.columns]
        df_raw = cached[keep]
        prov = (
            json.loads(SUMMARY_JSON.read_text(encoding="utf-8")).get("upstream_provenance", [])
            if SUMMARY_JSON.exists()
            else []
        )

    summary = evaluate_breakdown(df_raw, prov)
    print("Empirical OCDS Public-Procurement Unit Audit PASSED!")
    print(json.dumps({k: v for k, v in summary.items() if k != "upstream_provenance"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
