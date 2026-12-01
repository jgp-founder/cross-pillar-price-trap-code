"""Reusable command-line and Python diagnostic tool for auditing OASIS UBL 2.1 / Peppol PINT
electronic invoices against the 5-Tier LCSA Accounting Credibility Ladder.

Usage:
  python src/ubl_lcsa_cli.py data/sample_tier3_lcsa_ubl21_invoice.xml
  python src/ubl_lcsa_cli.py path/to/invoice_folder/ --json-out audit_report.json
  python src/ubl_lcsa_cli.py --self-test

For each UBL 2.1 XML invoice (and aggregated across a batch), the tool:
  1. Validates official OASIS UBL-Invoice-2.1.xsd conformance (W3C XMLSchema);
  2. Evaluates the 6-pattern ISO Schematron governance profile (LCSA-R0..R4b);
  3. Audits line-level unitCode semantics against the 2,162-code UN/ECE Rec 20/21 concordance;
  4. Computes spend-weighted environmental completeness (p_Q) and labor/wage completeness (p_L)
     both before (Tier 2 native) and after (Tier 3 AdditionalItemProperty) remediation;
  5. Compares coverage with the Proposition 3 (Eq. 8) threshold for each claim and reports permitted vs.
     prohibited claims. Environment-and-cost comparisons use w_S = 0 and hours-and-cost tracking uses
     w_E = 0, each with the buyer's remaining weights rescaled; three-score ranking uses the buyer's
     weights, with 0.75 as a cautious default floor. Rival bids (--bid) add the several-supplier threshold
     of Proposition 3(b), Eq. 9.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import lxml.etree as ET
import pandas as pd
from lxml import isoschematron

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ubl_schema_audit_and_parser import ensure_full_ubl_xsd_tree  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONCORDANCE_CSV = ROOT / "data" / "unece_rec20_lcsa_concordance.csv"
SCH_PATH = ROOT / "schemas" / "peppol_lcsa_tier3_rules.sch"
SAMPLE_XML = ROOT / "data" / "sample_tier3_lcsa_ubl21_invoice.xml"
SELF_TEST_JSON = ROOT / "data" / "cli_diagnostic_self_test.json"

NS = {
    "inv": "urn:oasis:names:specification:ubl:schema:xsd:Invoice-2",
    "cac": "urn:oasis:names:specification:ubl:schema:xsd:CommonAggregateComponents-2",
    "cbc": "urn:oasis:names:specification:ubl:schema:xsd:CommonBasicComponents-2",
}
SVRL_NS = {"svrl": "http://purl.oclc.org/dsdl/svrl"}
PHYSICAL_PROP_CODES = {"LCSA_NET_MASS", "LCSA_TKM", "LCSA_ENERGY_USE", "LCSA_NET_VOLUME"}


def load_concordance() -> dict[str, dict[str, Any]]:
    df = pd.read_csv(CONCORDANCE_CSV, keep_default_na=False)
    return {
        str(r["unit_code"]): {
            "name": str(r["name"]),
            "lcsa_class": str(r["lcsa_usability_class"]),
            "elca_ready": bool(int(r["elca_extensive_ready"])),
            "slca_ready": bool(int(r["slca_hours_ready"])),
        }
        for _, r in df.iterrows()
    }


def _first_float(el: ET._Element, xpath: str, default: float = 0.0) -> float:
    vals = el.xpath(xpath, namespaces=NS)
    if not vals:
        return default
    txt = vals[0].text if hasattr(vals[0], "text") else str(vals[0])
    try:
        return float((txt or "").strip())
    except ValueError:
        return default


def _first_text(el: ET._Element, xpath: str, default: str = "") -> str:
    vals = el.xpath(xpath, namespaces=NS)
    if not vals:
        return default
    txt = vals[0].text if hasattr(vals[0], "text") else str(vals[0])
    return (txt or "").strip()


# Supplier-specific environmental data: line carbon footprint (kg CO2e) or metered energy use (for
# electricity-dominated services or processes such as electrolysis paired with a grid/supplier factor).
SUPPLIER_ENV_CODES = {"LCSA_PCF", "LCSA_ENERGY_USE"}
LCSA_KEYS = PHYSICAL_PROP_CODES | {"LCSA_PCF", "SLCA_WORK_HOURS", "SLCA_WAGE_RATIO"}


def parse_lcsa_property(prop: ET._Element) -> tuple[str, str, float]:
    """Return (LCSA key, Rec 20 unit, numeric value) for one item attribute, accepting both encodings:
    strict EN 16931 (cbc:Name='LCSA_NET_MASS_KGM', cbc:Value='1250') — the Peppol BIS-clean default —
    and rich UBL (cbc:NameCode='LCSA_NET_MASS', cbc:ValueQuantity/@unitCode='KGM', cbc:Value)."""
    name = _first_text(prop, "cbc:Name")
    code = _first_text(prop, "cbc:NameCode")
    value = _first_float(prop, "cbc:Value", _first_float(prop, "cbc:ValueQuantity"))
    if code in LCSA_KEYS:
        return code, _first_text(prop, "cbc:ValueQuantity/@unitCode"), value
    if name in LCSA_KEYS:
        return name, "", value
    for key in LCSA_KEYS:
        if name.startswith(key + "_"):
            return key, name[len(key) + 1:], value
    return "", "", 0.0


def compute_prop3_threshold(
    pi: float = 0.18,
    alpha: float = 0.34,
    beta: float = 0.44,
    w_e: float = 1.0 / 3.0,
    w_s: float = 1.0 / 3.0,
) -> dict[str, float]:
    w_c = max(0.0, 1.0 - w_e - w_s)

    def p_min(denom: float) -> float:
        return round(min(1.0, pi / denom), 4) if denom > 0 else 1.0

    # Two-score comparisons drop one pillar and rescale the other against cost.
    env_share = w_e / (w_e + w_c) if w_e + w_c > 0 else 0.0
    soc_share = w_s / (w_s + w_c) if w_s + w_c > 0 else 0.0
    return {
        "p_Q_env_cost_min": p_min(env_share * (alpha + pi)),
        "p_L_hours_cost_min": p_min(soc_share * (beta + pi)),
        "p_star_three_score": p_min(w_e * (alpha + pi) + w_s * (beta + pi)),
        "three_score_cautious_default": 0.75,
    }


def compute_selection_threshold(
    bids: list[tuple[float, float, float]],
    pi: float,
    alpha: float,
    beta: float,
    w_e: float,
    w_s: float,
) -> float:
    """Proposition 3(b), Eq. 9: coverage above which the estimate picks the truly best supplier among this
    supplier (alpha, beta, pi), the sector-average reference (0, 0, 0) and the other bids (alpha, beta, pi)."""
    options = [(alpha, beta, pi), (0.0, 0.0, 0.0), *bids]
    B = [w_e * (a + p) + w_s * (b + p) for a, b, p in options]
    t = min(range(len(options)), key=lambda j: 1.0 + options[j][2] - B[j])
    pi_t = options[t][2]
    ratios = [(pi_t - o[2]) / (B[t] - B[j]) for j, o in enumerate(options) if o[2] < pi_t]
    return round(max([0.0, *ratios]), 4)


def _covers(p: float, threshold: float) -> bool:
    """Coverage must exceed the threshold; full coverage always qualifies (estimate equals truth)."""
    return p > threshold or p >= 1.0


def classify_decision_readiness(
    xsd_valid: bool,
    failed_rules: list[str],
    p_q: float,
    p_l: float,
    p_hours: float,
    thresholds: dict[str, float],
) -> dict[str, Any]:
    if not xsd_valid:
        return {
            "achieved_tier": "Invalid XML (Below Tier 1)",
            "permitted_uses": ["None — fix UBL 2.1 XMLSchema syntax errors first"],
            "prohibited_uses": ["All spend-based or hybrid LCSA calculations"],
        }
    has_bids = "p_star_selection" in thresholds
    floor = max(
        thresholds["three_score_cautious_default"],
        thresholds["p_star_three_score"],
        thresholds.get("p_star_selection", 0.0),
    )
    if p_q >= floor and p_l >= floor and not failed_rules:
        return {
            "achieved_tier": "Tier 3 (Decision-Grade 3-Pillar LCSA)",
            "permitted_uses": [
                (
                    "Within-sector selection among the listed bids (Eq. 9)"
                    if has_bids
                    else "Comparing this supplier with the sector-average reference supplier (Eq. 8); "
                    "list rival bids with --bid before choosing among several suppliers"
                ),
                "Comparison on emissions, cost, and working hours, with wage ratios carried and checked (not yet used in scoring)",
            ],
            "prohibited_uses": [
                "Claiming cradle-to-gate Tier-2+ primary differentiation without upstream DPP linkage",
                "Claims on UNEP (2020) social subcategories beyond working time and fair salary, or regulatory compliance claims",
            ],
        }
    if _covers(p_q, thresholds["p_Q_env_cost_min"]):
        return {
            "achieved_tier": "Tier 2 (Environment and Cost Only — Social-Weighting Backfire Risk)",
            "permitted_uses": [
                "Environment and cost comparison on covered lines (no social weight)",
            ],
            "prohibited_uses": [
                "Adding spend-based social scores (Corollary 1 backfire)",
            ],
        }
    if _covers(p_hours, thresholds["p_L_hours_cost_min"]):
        return {
            "achieved_tier": "Tier 2 (Working Hours and Cost Only)",
            "permitted_uses": [
                "Tracking hours worked and cost in services",
            ],
            "prohibited_uses": [
                "Claims about fair wages without wage data",
                "Environmental rankings of goods",
            ],
        }
    return {
        "achieved_tier": "Tier 1 (Basic-Price Monetary UBL — Rank-1 Collapse Zone)",
        "permitted_uses": [
            "Aggregate portfolio Scope 3 / S-LCA hotspot screening across distinct MRIO sectors",
            "Basic-price LCC accounting (net of recoverable VAT/GST and unbundled freight)",
        ],
        "prohibited_uses": [
            "Within-sector comparative supplier ranking or ESG scorecards (100% Prop. 1 inversion)",
        ],
    }


def audit_invoice_file(
    xml_path: Path,
    xsd: ET.XMLSchema,
    sch: isoschematron.Schematron,
    concordance: dict[str, dict[str, Any]],
    thresholds: dict[str, float],
) -> dict[str, Any]:
    doc = ET.parse(str(xml_path))
    xsd_valid = xsd.validate(doc)
    sch.validate(doc)
    failed_rules = sorted({
        e.get("id")
        for e in sch.validation_report.xpath("//svrl:failed-assert", namespaces=SVRL_NS)
    })

    inv_id = _first_text(doc.getroot(), "/inv:Invoice/cbc:ID", xml_path.stem)
    currency = _first_text(doc.getroot(), "/inv:Invoice/cbc:DocumentCurrencyCode", "EUR")
    payable = _first_float(doc.getroot(), "/inv:Invoice/cac:LegalMonetaryTotal/cbc:PayableAmount")
    tax_amt = _first_float(doc.getroot(), "/inv:Invoice/cac:TaxTotal/cbc:TaxAmount")
    freight_amt = sum(
        float(el.text)
        for el in doc.xpath(
            "/inv:Invoice/cac:AllowanceCharge[cbc:ChargeIndicator='true']/cbc:Amount",
            namespaces=NS,
        )
        if el.text
    )

    lines_out = []
    tot_spend = 0.0
    t2_pq_spend = 0.0
    t2_pl_spend = 0.0
    hours_spend = 0.0
    t3_pq_spend = 0.0
    t3_pl_spend = 0.0
    trap_lines = 0

    for ln in doc.xpath("/inv:Invoice/cac:InvoiceLine", namespaces=NS):
        lid = _first_text(ln, "cbc:ID")
        amt = _first_float(ln, "cbc:LineExtensionAmount")
        ucode = _first_text(ln, "cbc:InvoicedQuantity/@unitCode", "MISSING")
        uinfo = concordance.get(ucode, {
            "name": "Unknown unit code",
            "lcsa_class": "UNKNOWN",
            "elca_ready": False,
            "slca_ready": False,
        })
        is_trap = uinfo["lcsa_class"] == "SYNTACTIC_COUNT_PACKAGING_TRAP"
        if is_trap:
            trap_lines += 1

        native_elca = uinfo["elca_ready"]
        native_slca = uinfo["slca_ready"]

        # Check Tier 3 AdditionalItemProperty overrides
        has_t3_phys = False
        has_supplier_env = False
        has_t3_hours = False
        has_t3_wage_ratio = False
        origin_country = _first_text(ln, "cac:Item/cac:OriginCountry/cbc:IdentificationCode")
        for prop in ln.xpath("cac:Item/cac:AdditionalItemProperty", namespaces=NS):
            ncode, unit, val = parse_lcsa_property(prop)
            if ncode in PHYSICAL_PROP_CODES and concordance.get(unit, {}).get("elca_ready") and val > 0:
                has_t3_phys = True
            if ncode in SUPPLIER_ENV_CODES and val > 0:
                has_supplier_env = True
            if ncode == "SLCA_WORK_HOURS" and unit == "HUR" and val > 0:
                has_t3_hours = True
            if ncode == "SLCA_WAGE_RATIO" and val > 0 and bool(origin_country):
                has_t3_wage_ratio = True

        # Tier 3 environment: a physical quantity AND supplier-specific data; a quantity alone cannot show
        # a supplier's own reduction. Tier 3 social: working hours AND wage ratio.
        t3_elca = (native_elca or has_t3_phys) and has_supplier_env
        t3_slca = (native_slca or has_t3_hours) and has_t3_wage_ratio

        tot_spend += amt
        t2_pq_spend += amt if native_elca else 0.0
        t2_pl_spend += amt if native_slca else 0.0
        t3_pq_spend += amt if t3_elca else 0.0
        t3_pl_spend += amt if t3_slca else 0.0
        # Hours-only tracking needs working hours, not the wage ratio.
        hours_spend += amt if (native_slca or has_t3_hours) else 0.0

        lines_out.append({
            "line_id": lid,
            "net_amount": round(amt, 2),
            "billed_unit_code": ucode,
            "lcsa_unit_class": uinfo["lcsa_class"],
            "is_count_trap": is_trap,
            "tier2_elca_ready": native_elca,
            "tier2_slca_hours_ready": native_slca,
            "tier3_elca_remediated": t3_elca,
            "tier3_slca_remediated": t3_slca,
            "has_wage_floor_ratio": has_t3_wage_ratio,
            "has_supplier_env_data": has_supplier_env,
        })

    denom = tot_spend if tot_spend > 0 else 1.0
    p_q_t2 = round(t2_pq_spend / denom, 4)
    p_l_t2 = round(t2_pl_spend / denom, 4)
    p_q_t3 = round(t3_pq_spend / denom, 4)
    p_l_t3 = round(t3_pl_spend / denom, 4)
    p_hours = round(hours_spend / denom, 4)

    readiness = classify_decision_readiness(
        xsd_valid, failed_rules, p_q_t3, p_l_t3, p_hours, thresholds
    )
    return {
        "file": xml_path.name,
        "invoice_id": inv_id,
        "currency": currency,
        "ubl21_xsd_valid": xsd_valid,
        "schematron_failed_rules": failed_rules,
        "monetary_reconciliation": {
            "tier0_gross_payable": round(payable, 2),
            "tier1_net_line_spend": round(tot_spend, 2),
            "stripped_tax": round(tax_amt, 2),
            "unbundled_freight": round(freight_amt, 2),
        },
        "completeness_metrics": {
            "line_count": len(lines_out),
            "count_trap_lines": trap_lines,
            "tier2_native_p_Q": p_q_t2,
            "tier2_native_p_L": p_l_t2,
            "tier3_remediated_p_Q": p_q_t3,
            "tier3_remediated_p_L": p_l_t3,
            "hours_only_p_L": p_hours,
        },
        "proposition3_benchmarks": thresholds,
        "decision_governance": readiness,
        "lines": lines_out,
    }


def audit_batch(
    paths: list[Path],
    pi: float = 0.18,
    alpha: float = 0.34,
    beta: float = 0.44,
    w_e: float = 1.0 / 3.0,
    w_s: float = 1.0 / 3.0,
    bids: list[tuple[float, float, float]] | None = None,
) -> dict[str, Any]:
    xsd = ET.XMLSchema(ET.parse(str(ensure_full_ubl_xsd_tree())))
    sch = isoschematron.Schematron(ET.parse(str(SCH_PATH)), store_report=True, store_schematron=False)
    concordance = load_concordance()
    thresholds = compute_prop3_threshold(pi=pi, alpha=alpha, beta=beta, w_e=w_e, w_s=w_s)
    if bids:
        thresholds["p_star_selection"] = compute_selection_threshold(bids, pi, alpha, beta, w_e, w_s)

    xml_files: list[Path] = []
    for p in paths:
        if p.is_dir():
            xml_files.extend(sorted(p.glob("*.xml")))
        elif p.exists():
            xml_files.append(p)
    if not xml_files:
        raise FileNotFoundError("No XML invoice files found in supplied paths.")

    reports = [audit_invoice_file(f, xsd, sch, concordance, thresholds) for f in xml_files]
    tot_net = sum(r["monetary_reconciliation"]["tier1_net_line_spend"] for r in reports)
    denom = tot_net if tot_net > 0 else 1.0
    agg_pq_t2 = sum(
        r["completeness_metrics"]["tier2_native_p_Q"] * r["monetary_reconciliation"]["tier1_net_line_spend"]
        for r in reports
    ) / denom
    agg_pl_t2 = sum(
        r["completeness_metrics"]["tier2_native_p_L"] * r["monetary_reconciliation"]["tier1_net_line_spend"]
        for r in reports
    ) / denom
    agg_pq_t3 = sum(
        r["completeness_metrics"]["tier3_remediated_p_Q"] * r["monetary_reconciliation"]["tier1_net_line_spend"]
        for r in reports
    ) / denom
    agg_pl_t3 = sum(
        r["completeness_metrics"]["tier3_remediated_p_L"] * r["monetary_reconciliation"]["tier1_net_line_spend"]
        for r in reports
    ) / denom

    return {
        "tool": "ubl-lcsa-pricetrap diagnostic CLI v1.2",
        "invoices_audited": len(reports),
        "batch_spend_weighted_completeness": {
            "total_net_spend": round(tot_net, 2),
            "tier2_native_p_Q": round(agg_pq_t2, 4),
            "tier2_native_p_L": round(agg_pl_t2, 4),
            "tier3_remediated_p_Q": round(agg_pq_t3, 4),
            "tier3_remediated_p_L": round(agg_pl_t3, 4),
        },
        "proposition3_benchmarks": thresholds,
        "invoice_reports": reports,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Audit UBL 2.1 / Peppol PINT XML invoices for 3-pillar LCSA readiness.")
    parser.add_argument("paths", nargs="*", help="One or more UBL 2.1 XML invoice files or directories")
    parser.add_argument("--pi", type=float, default=0.18, help="Target fair/clean unit-price premium pi (default: 0.18)")
    parser.add_argument("--alpha", type=float, default=0.34, help="Expected environmental abatement alpha (default: 0.34)")
    parser.add_argument("--beta", type=float, default=0.44, help="Expected social risk reduction beta (default: 0.44)")
    parser.add_argument("--w-e", type=float, default=1.0 / 3.0, help="Buyer's environmental weight (default: 1/3)")
    parser.add_argument("--w-s", type=float, default=1.0 / 3.0, help="Buyer's social weight (default: 1/3)")
    parser.add_argument("--bid", action="append", default=[], metavar="ALPHA,BETA,PI",
                        help="A rival bid as alpha,beta,pi relative to the sector average (repeatable)")
    parser.add_argument("--json-out", type=str, default="", help="Optional path to save full JSON diagnostic report")
    parser.add_argument("--self-test", action="store_true", help="Run deterministic self-test on sample Tier 3 UBL invoice")
    args = parser.parse_args(argv)
    if args.w_e < 0 or args.w_s < 0 or args.w_e + args.w_s > 1 + 1e-9:
        parser.error("--w-e and --w-s must be non-negative and sum to at most 1")
    bids = []
    for text in args.bid:
        parts = text.split(",")
        if len(parts) != 3:
            parser.error("--bid expects ALPHA,BETA,PI, for example --bid=0.36,0.04,0.13")
        bids.append((float(parts[0]), float(parts[1]), float(parts[2])))

    if args.self_test or not args.paths:
        res = audit_batch([SAMPLE_XML], pi=args.pi, alpha=args.alpha, beta=args.beta, w_e=args.w_e, w_s=args.w_s)
        # Table 4 gates at the documented defaults: two-score claims have their own thresholds, not 0.75.
        t = compute_prop3_threshold()
        assert (t["p_Q_env_cost_min"], t["p_L_hours_cost_min"]) == (0.6923, 0.5806)
        assert classify_decision_readiness(True, [], 0.70, 0.0, 0.0, t)["achieved_tier"].startswith("Tier 2 (Env")
        assert classify_decision_readiness(True, [], 0.65, 0.0, 0.0, t)["achieved_tier"].startswith("Tier 1")
        assert classify_decision_readiness(True, [], 0.0, 0.0, 0.60, t)["achieved_tier"].startswith("Tier 2 (Work")
        assert classify_decision_readiness(True, [], 0.80, 0.80, 0.80, t)["achieved_tier"].startswith("Tier 3")
        # Eq. 9: with no rival beyond the reference it equals Eq. 8.
        third = 1.0 / 3.0
        assert compute_selection_threshold([], 0.18, 0.34, 0.44, third, third) == t["p_star_three_score"]
        inv = res["invoice_reports"][0]
        assert inv["ubl21_xsd_valid"] is True
        assert inv["schematron_failed_rules"] == []
        # Sample invoice: EUR 1500 H87 packaging (1250 KGM, supplier footprint, hours, wage ratio) and
        # EUR 800 HUR service (110 KWH, wage ratio): native p_Q=0, native p_L=800/2300, Tier 3 p_Q=p_L=1.
        assert inv["completeness_metrics"]["tier2_native_p_Q"] == 0.0
        assert round(inv["completeness_metrics"]["tier2_native_p_L"], 4) == round(800.0 / 2300.0, 4)
        assert inv["completeness_metrics"]["tier3_remediated_p_Q"] == 1.0
        assert inv["completeness_metrics"]["tier3_remediated_p_L"] == 1.0
        assert "Tier 3" in inv["decision_governance"]["achieved_tier"]
        SELF_TEST_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("UBL LCSA Diagnostic CLI self-test PASSED!")
        print(json.dumps(res["batch_spend_weighted_completeness"], indent=2))
        return

    res = audit_batch(
        [Path(p) for p in args.paths], pi=args.pi, alpha=args.alpha, beta=args.beta, w_e=args.w_e, w_s=args.w_s,
        bids=bids,
    )
    out_str = json.dumps(res, indent=2)
    if args.json_out:
        Path(args.json_out).write_text(out_str, encoding="utf-8")
    print(out_str)


if __name__ == "__main__":
    main()
