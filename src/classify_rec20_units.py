"""Deterministic classification of all 2,162 OpenPeppol UN/ECE Recommendation 20
unit-of-measure codes into LCSA semantic usability classes.

Outputs:
  - data/unece_rec20_lcsa_concordance.csv (full 2,162-code Zenodo lookup table)
  - data/unece_rec20_summary.json         (exact counts & shares for manuscript Table 2)
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path
import lxml.etree as ET

ROOT = Path(__file__).resolve().parents[1]

SCHEMA_DIR = ROOT / "schemas"
OUT_CSV = ROOT / "data" / "unece_rec20_lcsa_concordance.csv"
OUT_JSON = ROOT / "data" / "unece_rec20_summary.json"

# Explicit anchor overrides for high-frequency commercial invoicing codes
EXPLICIT_OVERRIDES: dict[str, tuple[str, bool, bool, str]] = {
    # (lcsa_class, elca_extensive_ready, slca_hours_ready, note)
    "KGM": ("PHYSICAL_MASS", True, False, "SI base unit of mass (kg); direct E-LCA physical mass flow"),
    "TNE": ("PHYSICAL_MASS", True, False, "Metric tonne (1,000 kg); direct E-LCA physical mass flow"),
    "GRM": ("PHYSICAL_MASS", True, False, "Gram (0.001 kg); direct E-LCA physical mass flow"),
    "MGM": ("PHYSICAL_MASS", True, False, "Milligram; direct E-LCA physical mass flow"),
    "LBR": ("PHYSICAL_MASS", True, False, "Pound avoirdupois; convertible to kg for E-LCA"),
    "ONZ": ("PHYSICAL_MASS", True, False, "Ounce avoirdupois; convertible to kg for E-LCA"),
    "STN": ("PHYSICAL_MASS", True, False, "Short ton (US); convertible to kg for E-LCA"),
    "LTN": ("PHYSICAL_MASS", True, False, "Long ton (Imperial); convertible to kg for E-LCA"),
    "DTN": ("PHYSICAL_MASS", True, False, "Decitonne / quintal (100 kg); direct E-LCA mass flow"),
    "KWH": ("PHYSICAL_ENERGY", True, False, "Kilowatt-hour; direct E-LCA energy flow"),
    "MWH": ("PHYSICAL_ENERGY", True, False, "Megawatt-hour; direct E-LCA energy flow"),
    "GWH": ("PHYSICAL_ENERGY", True, False, "Gigawatt-hour; direct E-LCA energy flow"),
    "WHR": ("PHYSICAL_ENERGY", True, False, "Watt-hour; direct E-LCA energy flow"),
    "JOU": ("PHYSICAL_ENERGY", True, False, "Joule; direct E-LCA energy flow"),
    "KJO": ("PHYSICAL_ENERGY", True, False, "Kilojoule; direct E-LCA energy flow"),
    "MJO": ("PHYSICAL_ENERGY", True, False, "Megajoule; direct E-LCA energy flow"),
    "GJO": ("PHYSICAL_ENERGY", True, False, "Gigajoule; direct E-LCA energy flow"),
    "TJO": ("PHYSICAL_ENERGY", True, False, "Terajoule; direct E-LCA energy flow"),
    "LTR": ("PHYSICAL_VOLUME", True, False, "Litre; physical volume flow (convertible to mass via density)"),
    "MLT": ("PHYSICAL_VOLUME", True, False, "Millilitre; physical volume flow"),
    "HLT": ("PHYSICAL_VOLUME", True, False, "Hectolitre; physical volume flow"),
    "MTQ": ("PHYSICAL_VOLUME", True, False, "Cubic metre; physical volume flow"),
    "CMQ": ("PHYSICAL_VOLUME", True, False, "Cubic centimetre; physical volume flow"),
    "MMQ": ("PHYSICAL_VOLUME", True, False, "Cubic millimetre; physical volume flow"),
    "FTQ": ("PHYSICAL_VOLUME", True, False, "Cubic foot; physical volume flow"),
    "INQ": ("PHYSICAL_VOLUME", True, False, "Cubic inch; physical volume flow"),
    "GLL": ("PHYSICAL_VOLUME", True, False, "US gallon; physical volume flow"),
    "GLI": ("PHYSICAL_VOLUME", True, False, "Imperial gallon; physical volume flow"),
    "MTR": ("PHYSICAL_EXTENT_TRANSPORT", True, False, "Metre; physical length flow"),
    "KMT": ("PHYSICAL_EXTENT_TRANSPORT", True, False, "Kilometre; physical distance flow"),
    "CMT": ("PHYSICAL_EXTENT_TRANSPORT", True, False, "Centimetre; physical length flow"),
    "MMT": ("PHYSICAL_EXTENT_TRANSPORT", True, False, "Millimetre; physical length flow"),
    "MTK": ("PHYSICAL_EXTENT_TRANSPORT", True, False, "Square metre; physical area flow"),
    "KMK": ("PHYSICAL_EXTENT_TRANSPORT", True, False, "Square kilometre; physical area flow"),
    "HAR": ("PHYSICAL_EXTENT_TRANSPORT", True, False, "Hectare; physical land/area flow"),
    "ACR": ("PHYSICAL_EXTENT_TRANSPORT", True, False, "Acre; physical land/area flow"),
    "BLL": ("PHYSICAL_VOLUME", True, False, "US barrel (petroleum); physical volume flow"),
    # Labour (person-time) codes -> S-LCA worker-hours activity variable.
    # Only codes whose quantity measures *work performed by people* qualify; generic calendar
    # durations (DAY, WEE, MON, ANN, ...) measure a contract or rental period, not worker-hours.
    "HUR": ("LABOR_TIME_DURATION", False, True, "Hour; S-LCA working-hour activity variable when billed on labour/service lines"),
    "LH":  ("LABOR_TIME_DURATION", False, True, "Labour hour; explicit S-LCA worker-hour activity variable"),
    "OT":  ("LABOR_TIME_DURATION", False, True, "Overtime hour; explicit S-LCA worker-hour activity variable"),
    "3C":  ("LABOR_TIME_DURATION", False, True, "Man-month; person-time convertible to worker-hours via standard hours/month"),
    "WM":  ("LABOR_TIME_DURATION", False, True, "Working month; person-time convertible to worker-hours via standard hours/month"),
    "E49": ("LABOR_TIME_DURATION", False, True, "Working day; person-time convertible to worker-hours via standard shift length"),
    "DAY": ("NON_LABOUR_TIME_DURATION", False, False, "Day; calendar/contract period, carries no worker count (not worker-hours)"),
    "WEE": ("NON_LABOUR_TIME_DURATION", False, False, "Week; calendar/contract period, carries no worker count"),
    "MON": ("NON_LABOUR_TIME_DURATION", False, False, "Month; calendar/subscription period, carries no worker count"),
    "ANN": ("NON_LABOUR_TIME_DURATION", False, False, "Year; calendar/subscription period, carries no worker count"),
    "MIN": ("NON_LABOUR_TIME_DURATION", False, False, "Minute; typically telecom/usage metering, not worker-hours"),
    "SEC": ("NON_LABOUR_TIME_DURATION", False, False, "Second; usage metering, not worker-hours"),
    "RH":  ("NON_LABOUR_TIME_DURATION", False, False, "Running or operating hour; machine/equipment time, not worker-hours"),
    # Syntactic count / commercial unit traps
    "C62": ("SYNTACTIC_COUNT_PACKAGING_TRAP", False, False, "One / unit default; passes Peppol validation with zero physical/labor scale"),
    "EA":  ("SYNTACTIC_COUNT_PACKAGING_TRAP", False, False, "Each; discrete item count without unit mass/energy"),
    "H87": ("SYNTACTIC_COUNT_PACKAGING_TRAP", False, False, "Piece; discrete item count without unit mass/energy"),
    "NAR": ("SYNTACTIC_COUNT_PACKAGING_TRAP", False, False, "Number of articles; count trap"),
    "NMP": ("SYNTACTIC_COUNT_PACKAGING_TRAP", False, False, "Number of packs; packaging count trap"),
    "NPR": ("SYNTACTIC_COUNT_PACKAGING_TRAP", False, False, "Number of pairs; count trap"),
    "SET": ("SYNTACTIC_COUNT_PACKAGING_TRAP", False, False, "Set; heterogeneous bundle count trap"),
    "LS":  ("SYNTACTIC_COUNT_PACKAGING_TRAP", False, False, "Lump sum; pure monetary contract wrapper"),
    "1I":  ("SYNTACTIC_COUNT_PACKAGING_TRAP", False, False, "Fixed rate; pure billing rate wrapper"),
    "ZZ":  ("SYNTACTIC_COUNT_PACKAGING_TRAP", False, False, "Mutually defined; unstandardized bilateral unit trap"),
}


_SI_PREFIX = r"(?:yotta|zetta|exa|peta|tera|giga|mega|kilo|hecto|deca|deka|deci|centi|milli|micro|nano|pico|femto|atto)?"


def _has_word(text: str, keywords: list[str]) -> bool:
    """Whole-word / whole-phrase match, allowing an SI prefix (so 'kilowatt' matches 'watt' and
    'millibar' matches 'bar', but 'barrel' does not match 'bar')."""
    return any(
        re.search(r"(?<![a-z])" + _SI_PREFIX + re.escape(kw) + r"(?![a-z])", text) for kw in keywords
    )


def classify_code(cid: str, name: str, desc: str) -> tuple[str, bool, bool, str]:
    if cid in EXPLICIT_OVERRIDES:
        return EXPLICIT_OVERRIDES[cid]

    text = f"{name} {desc}".lower()
    nl = name.lower().strip()

    # 0. Reciprocal units, plane angles, and logarithmic quantities are never extensive inventory flows
    if nl.startswith("reciprocal") or "[unit of angle]" in nl or "(logarithmic)" in nl or "angle" in nl:
        return (
            "INTENSIVE_RATE_OR_TECHNICAL",
            False,
            False,
            "Reciprocal, angular, or logarithmic quantity; not an extensive life-cycle inventory flow",
        )

    # 0b. Rental/occupancy periods (e.g., 'Piece Month', 'Square Metre Week'): commercial billing
    # periods for hired assets, carrying neither net physical content nor worker-hours
    if (
        " per " not in nl
        and re.search(r"\b(month|week|day)\b", nl)
        and re.search(r"\b(piece|metre|meter|cubic|square)\b", nl)
    ):
        return (
            "NON_LABOUR_TIME_DURATION",
            False,
            False,
            "Asset-rental billing period (quantity x time); no net physical flow and no worker-hours",
        )

    # 1. UN/ECE Rec 21 packaging codes prefixed with 'X' in Peppol BIS Billing 3.0 (e.g., XBG bag, XBX box, XPK package, XPX pallet)
    if cid.startswith("X") and len(cid) >= 2:
        return (
            "SYNTACTIC_COUNT_PACKAGING_TRAP",
            False,
            False,
            "UN/ECE Rec 21 packaging/container count code (X-prefixed); lacks net physical content",
        )

    # 2. Rates, ratios, per-unit intensive properties (e.g., "kg per hour", "watt per square metre", "percent", "parts per million")
    # Exception: tonne-kilometre / passenger-kilometre / kilowatt-hour / watt-hour
    is_energy_wh = (
        _has_word(nl, ["watt hour", "watt-hour", "electronvolt", "joule", "calorie", "british thermal unit", "erg", "therm", "quad", "foot pound-force"])
        and " per " not in nl
        and "/" not in nl
        and "metre" not in nl
    )
    is_transport_work = _has_word(nl, ["tonne kilometre", "ton-mile", "tonne-kilometre", "passenger kilometre"]) and " per " not in nl

    if not is_energy_wh and not is_transport_work:
        if " per " in nl or "/" in nl or _has_word(
            nl,
            [
                "percent",
                "parts per",
                "degree",
                "kelvin",
                "celsius",
                "fahrenheit",
                "pascal",
                "bar",
                "volt",
                "ampere",
                "ohm",
                "siemens",
                "farad",
                "henry",
                "hertz",
                "decibel",
                "watt",
                "horsepower",
                "lumen",
                "lux",
                "candela",
                "becquerel",
                "curie",
                "gray",
                "sievert",
                "roentgen",
                "tesla",
                "weber",
                "poise",
                "stokes",
                "molar",
                "molality",
                "ph ",
                "newton",
                "dyne",
            ]
        ):
            return (
                "INTENSIVE_RATE_OR_TECHNICAL",
                False,
                False,
                "Intensive property, power/flow rate, or technical ratio; not an extensive life-cycle inventory quantity",
            )

    # 3a. Explicit person-time (labour) units -> S-LCA worker-hours
    if _has_word(
        nl,
        [
            "man-hour", "manhour", "man hour", "man-month", "manmonth", "man month", "man-year", "man-day",
            "person-hour", "person-day", "person-month", "person-year",
            "labour hour", "labor hour", "working day", "working month", "working hour", "overtime hour",
        ],
    ):
        return (
            "LABOR_TIME_DURATION",
            False,
            True,
            "Person-time (labour) unit; direct S-LCA worker-hour activity variable",
        )

    # 3a'. Energy units that contain a time word (kWh, TWh, ...) must be caught before the duration rule;
    # 'joule second' (action) is a physics constant unit, not an energy flow.
    if "joule second" in nl:
        return ("INTENSIVE_RATE_OR_TECHNICAL", False, False, "Unit of action (J.s); technical, not an inventory flow")
    if is_energy_wh:
        return ("PHYSICAL_ENERGY", True, False, "Extensive energy unit; convertible to MJ/kWh for E-LCA")

    # 3b. Generic calendar / usage durations: measure a period, not the number of workers
    if "light year" not in nl and _has_word(
        nl, ["hour", "minute", "second", "day", "week", "fortnight", "month", "year", "quarter (of a year)", "half year", "decade", "shift"]
    ):
        return (
            "NON_LABOUR_TIME_DURATION",
            False,
            False,
            "Calendar, contract-period, or usage-metering duration; no worker count, so not S-LCA worker-hours",
        )

    # 3c. Compound / derived technical units that merely *contain* a mass, length or energy word:
    # torque & moments (pound-force foot, ounce inch, kilogram metre), moments of inertia & second
    # moments of area (kilogram metre squared, metre to the fourth power), pressure heads (inch of
    # mercury, foot of water), electric dipole moment (coulomb metre), and energy x area units.
    mass_kw = ["gram", "tonne", "ton", "pound", "ounce", "poundal", "slug"]
    length_kw = ["metre", "meter", "inch", "foot", "feet", "yard", "mile"]
    is_transport_work_name = _has_word(nl, ["tonne kilometre", "tonne-kilometre", "ton mile", "ton-mile", "passenger kilometre", "passenger-kilometre"])
    is_compound_technical = (
        "fourth power" in nl
        or " of water" in nl
        or " of mercury" in nl
        or "squared" in nl
        or _has_word(nl, ["force", "poundal", "coulomb", "torque", "moment"])
        or (_has_word(nl, mass_kw) and _has_word(nl, length_kw))
        or (_has_word(nl, ["joule", "electronvolt"]) and _has_word(nl, ["metre"]))
    )
    # 'foot pound-force' on its own is a unit of work (energy) and stays extensive
    if is_compound_technical and not is_transport_work_name and nl != "foot pound-force":
        return (
            "INTENSIVE_RATE_OR_TECHNICAL",
            False,
            False,
            "Compound technical unit (torque, moment, pressure head, inertia, dipole); not an inventory flow",
        )

    # 3d. Freight-capacity and container conventions: billing units without a net physical flow
    if (_has_word(nl, ["container"]) and "including container" not in nl) or "carrying capacity" in nl or "freight ton" in nl:
        return (
            "SYNTACTIC_COUNT_PACKAGING_TRAP",
            False,
            False,
            "Container count or freight-capacity convention; no net mass/volume of goods",
        )
    if "fluid ounce" in nl or nl in ("ton, register", "ton (uk shipping)", "ton (us shipping)"):
        return ("PHYSICAL_VOLUME", True, False, "Defined volume unit (fluid ounce / register or shipping ton)")

    # 4. Energy extensive units
    if is_energy_wh or any(
        kw in nl for kw in ["joule", "calorie", "british thermal unit", "therm", "ton of oil equivalent", "tonne of oil equivalent", "coal equivalent"]
    ):
        return ("PHYSICAL_ENERGY", True, False, "Extensive energy unit; convertible to MJ/kWh for E-LCA")

    # 5. Transport work (tkm / pkm) or extensive length / area
    if any(kw in nl for kw in ["tonne-kilometre", "tonne kilometre", "ton mile", "ton-mile", "passenger-kilometre", "passenger kilometre"]):
        return ("PHYSICAL_EXTENT_TRANSPORT", True, False, "Extensive transport work unit (tkm/pkm); direct freight/transport E-LCA input")

    if re.search(r"\b(metre|meter|kilometre|centimetre|millimetre|micrometre|nanometre|inch|foot|feet|yard|mile|furlong|fathom|nautical mile|hectare|acre|are)\b", nl) and "cubic" not in nl:
        return ("PHYSICAL_EXTENT_TRANSPORT", True, False, "Extensive length or area unit; usable for spatial/material E-LCA")

    # 6. Extensive mass units
    if re.search(
        r"\b(gram|kilogram|milligram|microgram|tonne|metric ton|ton|pound|ounce|carat|grain|hundredweight|stone|slug|quintal|dram|pennyweight|scruple|kip)\b",
        nl,
    ) and "force" not in nl and "mol" not in nl:
        return ("PHYSICAL_MASS", True, False, "Extensive mass unit; convertible to kg for E-LCA")

    # 7. Extensive volume units
    if re.search(
        r"\b(litre|liter|millilitre|hectolitre|centilitre|cubic|gallon|quart|pint|fluid ounce|barrel|bushel|peck|gill|cord|board foot|stere|acre-foot)\b",
        nl,
    ):
        return ("PHYSICAL_VOLUME", True, False, "Extensive volume unit; convertible to physical E-LCA flow")

    # 8. Count / commercial / bundle / financial / telecom units -> Syntactic Count Trap
    if any(
        kw in text
        for kw in [
            "unit of count",
            "number of",
            "piece",
            "pack",
            "batch",
            "assortment",
            "kit",
            "dozen",
            "gross",
            "score",
            "pair",
            "roll",
            "sheet",
            "shipment",
            "consignment",
            "load",
            "container",
            "bottle",
            "box",
            "bag",
            "drum",
            "pallet",
            "session",
            "call",
            "message",
            "transaction",
            "monetary",
            "currency",
            "credit",
            "item",
            "person",
            "patient",
            "room",
            "seat",
            "ticket",
            "treatment",
            "dose",
        ]
    ):
        return (
            "SYNTACTIC_COUNT_PACKAGING_TRAP",
            False,
            False,
            "Discrete count, commercial bundle, or service event unit lacking physical mass/energy conversion",
        )

    # 9. Remaining chemical amount (mole) or specialized physical/technical units
    if re.search(r"\b(mole|millimole|kilomole)\b", nl):
        return ("PHYSICAL_MASS", True, False, "Stoichiometric chemical amount (mol); convertible to mass given molar mass")

    return (
        "INTENSIVE_RATE_OR_TECHNICAL",
        False,
        False,
        "Specialized technical, logarithmic, electromagnetic, or non-extensive unit",
    )


def main() -> None:
    doc = ET.parse(str(SCHEMA_DIR / "Peppol-UNECERec20.xml"))
    root = doc.getroot()
    codes = [el for el in root.iter() if isinstance(el.tag, str) and el.tag.endswith("Code")]

    rows = []
    counts = Counter()
    elca_ready_count = 0
    slca_ready_count = 0
    x_prefixed_count = 0

    for c in codes:
        fields = {ch.tag.split("}")[-1]: (ch.text or "").strip() for ch in c if isinstance(ch.tag, str)}
        cid = fields.get("Id", "")
        name = re.sub(r"\s+", " ", fields.get("Name", "")).strip()
        desc = re.sub(r"\s+", " ", fields.get("Description", "")).strip()

        cls, elca_ok, slca_ok, note = classify_code(cid, name, desc)
        counts[cls] += 1
        if elca_ok:
            elca_ready_count += 1
        if slca_ok:
            slca_ready_count += 1
        if cid.startswith("X"):
            x_prefixed_count += 1

        rows.append(
            {
                "unit_code": cid,
                "name": name,
                "description": desc,
                "lcsa_usability_class": cls,
                "elca_extensive_ready": int(elca_ok),
                "slca_hours_ready": int(slca_ok),
                "is_x_packaging_code": int(cid.startswith("X")),
                "rationale": note,
            }
        )

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    total = len(rows)
    summary = {
        "source_codelist": "OpenPeppol BIS Billing 3.0 / PINT UN/ECE Recommendation 20 + Rec 21 (UNECERec20-11e.xml)",
        "total_codes": total,
        "x_prefixed_rec21_packaging_codes": x_prefixed_count,
        "non_x_rec20_codes": total - x_prefixed_count,
        "class_counts": dict(counts),
        "class_shares_pct": {k: round(100.0 * v / total, 2) for k, v in counts.items()},
        "elca_extensive_ready_total": elca_ready_count,
        "elca_extensive_ready_pct": round(100.0 * elca_ready_count / total, 2),
        "slca_hours_ready_total": slca_ready_count,
        "slca_hours_ready_pct": round(100.0 * slca_ready_count / total, 2),
        "syntactic_valid_but_lcsa_unusable_total": total - elca_ready_count - slca_ready_count,
        "syntactic_valid_but_lcsa_unusable_pct": round(
            100.0 * (total - elca_ready_count - slca_ready_count) / total, 2
        ),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
