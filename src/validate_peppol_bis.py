"""Validate the Tier 3 LCSA `AdditionalItemProperty` encodings against the official
OpenPeppol BIS Billing 3.0 rule set (CEN EN 16931 UBL rules + PEPPOL-EN16931 rules).

Design (a controlled experiment rather than a single pass/fail):
  1. Take OpenPeppol's own valid example invoice (`base-example.xml`, BIS 3.0.22) as the baseline.
  2. Inject the LCSA item attributes into invoice line 1 under three encodings:
       - paper_v1  : the original encoding (cbc:Name + NameCode + TestMethod + ValueQuantity; no cbc:Value
                     on quantity properties)
       - rich_v2   : v1 plus a mandatory cbc:Value carrying the same number (BR-54 compliant)
       - strict_v2 : EN 16931 core only (cbc:Name + cbc:Value); unit carried as a Name suffix
                     (e.g. LCSA_NET_MASS_KGM) and evidence method as a separate attribute
  3. Validate each variant against the OASIS UBL 2.1 XSD and both Schematron rule sets, and
     report fatal errors and warnings by rule id, so any finding is attributable to the LCSA fields.

Rule files are pinned to BIS 3.0.22 (github.com/OpenPeppol/peppol-bis-invoice-3, tag 3.0.22) and
compiled with SchXslt2 v1.11.4 (codeberg.org/SchXslt/schxslt2) on Saxon-HE (saxonche).

Output: data/peppol_bis_validation_report.json
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import lxml.etree as ET

ROOT = Path(__file__).resolve().parents[1]
BIS_DIR = ROOT / "schemas" / "peppol_bis_3.0.22"
XSD = ROOT / "schemas" / "ubl21_xsd" / "maindoc" / "UBL-Invoice-2.1.xsd"
OUT = ROOT / "data" / "peppol_bis_validation_report.json"
OUT_XML_DIR = ROOT / "data" / "peppol_bis_variants"
SAMPLE = ROOT / "data" / "sample_tier3_lcsa_ubl21_invoice.xml"

NS = {
    "inv": "urn:oasis:names:specification:ubl:schema:xsd:Invoice-2",
    "cac": "urn:oasis:names:specification:ubl:schema:xsd:CommonAggregateComponents-2",
    "cbc": "urn:oasis:names:specification:ubl:schema:xsd:CommonBasicComponents-2",
    "svrl": "http://purl.oclc.org/dsdl/svrl",
}
CBC = "{%s}" % NS["cbc"]
CAC = "{%s}" % NS["cac"]
RULE_SETS = ["CEN-EN16931-UBL.sch", "PEPPOL-EN16931-UBL.sch"]

# (name, name_code, test_method, value_text, quantity, unit_code) — the LCSA payload for one goods line
PAYLOAD = [
    ("NetPhysicalMass", "LCSA_NET_MASS", "ISO_14044_WEIGHBRIDGE", "1250.0", "1250.0", "KGM"),
    ("DirectLaborHours", "SLCA_WORK_HOURS", "UNEP_SLCA_2020_PAYROLL", "38.5", "38.5", "HUR"),
    ("LivingWageFloorRatio", "SLCA_WAGE_RATIO", "ANKER_LIVING_WAGE_BENCHMARK", "1.22", None, None),
]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _el(tag: str, text: str | None = None, **attrs) -> ET._Element:
    e = ET.Element(tag, **attrs)
    if text is not None:
        e.text = text
    return e


def build_property(name: str, value: str | None = None, name_code: str | None = None,
                   test_method: str | None = None, qty: str | None = None, unit: str | None = None) -> ET._Element:
    # Child order follows UBL 2.1 ItemPropertyType: ID, Name, NameCode, TestMethod, Value, ValueQuantity, ...
    p = ET.Element(CAC + "AdditionalItemProperty")
    p.append(_el(CBC + "Name", name))
    if name_code:
        p.append(_el(CBC + "NameCode", name_code))
    if test_method:
        p.append(_el(CBC + "TestMethod", test_method))
    if value is not None:
        p.append(_el(CBC + "Value", value))
    if qty is not None:
        p.append(_el(CBC + "ValueQuantity", qty, unitCode=unit))
    return p


def encoding_properties(encoding: str) -> list[ET._Element]:
    props = []
    if encoding == "paper_v1":
        for name, code, method, val, qty, unit in PAYLOAD:
            props.append(build_property(name, None if qty else val, code, method, qty, unit))
    elif encoding == "rich_v2":
        for name, code, method, val, qty, unit in PAYLOAD:
            props.append(build_property(name, val, code, method, qty, unit))
    elif encoding == "strict_v2":
        for _name, code, method, val, _qty, unit in PAYLOAD:
            props.append(build_property(f"{code}_{unit}" if unit else code, val))
        evidence = ";".join(f"{code}={method}" for _n, code, method, *_ in PAYLOAD)
        props.append(build_property("LCSA_EVIDENCE", evidence))
    else:
        raise ValueError(encoding)
    return props


def make_variant(base: ET._ElementTree, encoding: str | None) -> ET._ElementTree:
    doc = copy.deepcopy(base)
    if encoding is None:
        return doc
    item = doc.find("cac:InvoiceLine/cac:Item", NS)
    # AdditionalItemProperty follows ClassifiedTaxCategory in the UBL ItemType sequence
    anchor = item.find("cac:ClassifiedTaxCategory", NS)
    idx = list(item).index(anchor) + 1
    for k, prop in enumerate(encoding_properties(encoding)):
        item.insert(idx + k, prop)
    return doc


def compile_rules(proc: PySaxonProcessor) -> dict:
    xslt = proc.new_xslt30_processor()
    transpiler = xslt.compile_stylesheet(stylesheet_file=str(BIS_DIR / "schxslt2-transpile-v1.11.4.xsl"))
    compiled = {}
    for rs in RULE_SETS:
        xsl_text = transpiler.transform_to_string(source_file=str(BIS_DIR / rs))
        compiled[rs] = xslt.compile_stylesheet(stylesheet_text=xsl_text)
    return compiled


def run_schematron(proc: PySaxonProcessor, executable, xml_bytes: bytes) -> list[dict]:
    node = proc.parse_xml(xml_text=xml_bytes.decode("utf-8"))
    svrl = executable.transform_to_string(xdm_node=node)
    root = ET.fromstring(svrl.encode("utf-8"))
    out = []
    for fa in root.iter("{%s}failed-assert" % NS["svrl"], "{%s}successful-report" % NS["svrl"]):
        txt = fa.find("svrl:text", NS)
        out.append({
            "id": fa.get("id"),
            "flag": fa.get("flag") or "fatal",
            "location": fa.get("location"),
            "text": (txt.text or "").strip() if txt is not None else "",
        })
    return out


def main() -> None:
    xsd = ET.XMLSchema(ET.parse(str(XSD)))
    base = ET.parse(str(BIS_DIR / "base-example.xml"))
    OUT_XML_DIR.mkdir(parents=True, exist_ok=True)

    from saxonche import PySaxonProcessor  # only needed here

    with PySaxonProcessor(license=False) as proc:
        rules = compile_rules(proc)
        results = {}
        for label, enc in [("baseline_official_example", None), ("paper_v1", "paper_v1"),
                           ("rich_v2", "rich_v2"), ("strict_v2", "strict_v2"),
                           ("paper_sample_tier3_invoice", "SAMPLE")]:
            doc = ET.parse(str(SAMPLE)) if enc == "SAMPLE" else make_variant(base, enc)
            xml_bytes = ET.tostring(doc, xml_declaration=True, encoding="UTF-8", pretty_print=True)
            (OUT_XML_DIR / f"{label}.xml").write_bytes(xml_bytes)
            xsd_ok = xsd.validate(ET.fromstring(xml_bytes))
            findings = []
            for rs, exe in rules.items():
                for f in run_schematron(proc, exe, xml_bytes):
                    findings.append({"rule_set": rs, **f})
            fatal = Counter(f["id"] for f in findings if f["flag"] == "fatal")
            warn = Counter(f["id"] for f in findings if f["flag"] == "warning")
            results[label] = {
                "xsd_valid": bool(xsd_ok),
                "fatal_count": sum(fatal.values()),
                "warning_count": sum(warn.values()),
                "fatal_by_rule": dict(fatal),
                "warning_by_rule": dict(warn),
                "fatal_messages": sorted({f["text"] for f in findings if f["flag"] == "fatal"}),
                "warning_messages": sorted({f["text"] for f in findings if f["flag"] == "warning"}),
            }

    base_fatal = set(results["baseline_official_example"]["fatal_by_rule"])
    base_warn = set(results["baseline_official_example"]["warning_by_rule"])
    for label, r in results.items():
        r["fatal_rules_added_vs_baseline"] = sorted(set(r["fatal_by_rule"]) - base_fatal)
        r["warning_rules_added_vs_baseline"] = sorted(set(r["warning_by_rule"]) - base_warn)
        r["peppol_network_acceptable"] = r["xsd_valid"] and not r["fatal_rules_added_vs_baseline"] and r["fatal_count"] == 0

    report = {
        "rule_source": "OpenPeppol BIS Billing 3.0.22 (github.com/OpenPeppol/peppol-bis-invoice-3, tag 3.0.22)",
        "schematron_engine": "SchXslt2 v1.11.4 transpiler on Saxon-HE (saxonche)",
        "artefact_sha256": {p.name: sha256(p) for p in sorted(BIS_DIR.iterdir()) if p.is_file()},
        "design": "Official example invoice, LCSA item attributes injected into line 1 under each encoding.",
        "results": results,
    }
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for label, r in results.items():
        print(f"{label:28s} XSD={r['xsd_valid']!s:5s} fatal={r['fatal_count']:2d} warnings={r['warning_count']:2d} "
              f"added_fatal={r['fatal_rules_added_vs_baseline']} added_warn={r['warning_rules_added_vs_baseline']}")
    assert results["baseline_official_example"]["fatal_count"] == 0, "official example must pass"
    assert results["strict_v2"]["peppol_network_acceptable"], "strict encoding must pass Peppol BIS"
    s = results["paper_sample_tier3_invoice"]
    assert s["xsd_valid"] and s["fatal_count"] == 0 and s["warning_count"] == 0, s


if __name__ == "__main__":
    main()
