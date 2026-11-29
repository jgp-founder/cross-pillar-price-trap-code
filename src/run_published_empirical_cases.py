"""Evaluate the 5-Tier LCSA Credibility Ladder on two published, peer-reviewed empirical
3-pillar LCSA benchmarks — zero synthetic supplier profiles:

  Benchmark 1 (OECD Industrial Goods — European Pressurized Hydrogen, 1,000 kg H2 at 30 bar):
    - Wulf, C., Zapp, P., Schreiber, A., & Kuckshinrichs, W. (2022). Integrated life cycle
      sustainability assessment: Hydrogen production as a showcase for an emerging methodology.
      In Towards a Sustainable Future – Life Cycle Management (pp. 97–106). Springer.
      https://doi.org/10.1007/978-3-030-77127-0_9  (Table 2: 14 ILCD LCA indicators, LCOH,
      and 23 PSILCA S-LCA indicators in medium-risk hours per kg H2 across Germany, Austria, Spain)
    - Kuckshinrichs, W., Ketelaer, T., & Koj, J. C. (2017). Economic analysis of improved alkaline
      water electrolysis. Frontiers in Energy Research, 5, 1. https://doi.org/10.3389/fenrg.2017.00001
      (Tables 2–5: 6 MW AWE plant, 118.25 kg H2/h = 8.46 h per 1,000 kg H2, 53.9 kWh_el/kg H2,
      10.11 kg deionized water/kg H2, wage rate index DE=1.00, AT=0.93, ES=0.62)

  Benchmark 2 (Global South Smallholder MSME — Indonesian Cocoa Cultivation, 1,000 kg batch):
    - Rahmah, D. M., Januardi, Nurlilasari, P., Mardawati, E., Kastaman, R., Agus Kurniawan, K. I.,
      Sofyana, N. T., & Noguchi, R. (2024). Integrating life cycle assessment and multi criteria
      decision making analysis towards sustainable cocoa production system in Indonesia: An
      environmental, economic, and social impact perspective. Heliyon, 10(19), e38630.
      https://doi.org/10.1016/j.heliyon.2024.e38630  (Table 1: direct farm labor hours & physical
      inputs; Table 4: unallocated GWP kg CO2e/kg; Table 6: LCC expenditure & farmer income USD/kg;
      Table 8: field-measured Social Sustainability Index; Table 9: value-allocated eco-efficiency
      GWP; Table 10: TOPSIS benchmark ranking across Monocropping CM, Intercropping I, Intercropping II)

For each supplier in both benchmarks, this script:
  1. Emits both a count-trap invoice (commercial cylinder lots `LO` or jute bags `XBG`, native p_Q=0, p_L=0)
     and a remediated Tier 3 OASIS UBL 2.1 / Peppol BIS Billing 3.0.22 XML invoice carrying Layout C
     `AdditionalItemProperty` attributes;
  2. Validates all generated XML invoices against official OASIS UBL-Invoice-2.1.xsd, our executable
     ISO Schematron rules (`schemas/peppol_lcsa_tier3_rules.sch` via `src/ubl_lcsa_cli.py`), AND the
     official OpenPeppol BIS Billing 3.0.22 CEN EN 16931 + PEPPOL rule sets (SchXslt2 + Saxon-HE);
  3. Parses the validated XML invoices directly to compute Tier 1 (spend-based), Tier 2 (physical quantity
     with spend-based social score), and Tier 3 (item-detail) 3-pillar LCSA decision matrices;
  4. Runs seed-locked SMAA (10,000 Dirichlet weight vectors, seed 20261126) and TOPSIS against the
     published peer-reviewed ground truth, verifying Proposition 1 Eq. (3), Corollary 1
     (Social-Weighting Backfire), and Proposition 3 minimum completeness thresholds.

Outputs:
  - data/empirical_case_invoices/*.xml
  - data/published_empirical_cases_summary.json
  - data/published_empirical_cases_table.csv
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import lxml.etree as ET
import numpy as np
import pandas as pd
from saxonche import PySaxonProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ubl_lcsa_cli import audit_batch, parse_lcsa_property  # noqa: E402
from validate_peppol_bis import compile_rules, run_schematron  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
XML_DIR = DATA_DIR / "empirical_case_invoices"
OUT_JSON = DATA_DIR / "published_empirical_cases_summary.json"
OUT_CSV = DATA_DIR / "published_empirical_cases_table.csv"
XSD_PATH = ROOT / "schemas" / "ubl21_xsd" / "maindoc" / "UBL-Invoice-2.1.xsd"

SEED = 20261126
N_WEIGHTS = 10_000
NS = {
    "inv": "urn:oasis:names:specification:ubl:schema:xsd:Invoice-2",
    "cac": "urn:oasis:names:specification:ubl:schema:xsd:CommonAggregateComponents-2",
    "cbc": "urn:oasis:names:specification:ubl:schema:xsd:CommonBasicComponents-2",
}

# ---------------------------------------------------------------------------
# Verbatim published data from Wulf et al. (2022, Table 2) & Kuckshinrichs et al. (2017, Tables 2-4)
# Order of tuple entries: (Germany DE, Austria AT, Spain ES) per 1 kg H2 (30 bar, 6 MW AWE)
# ---------------------------------------------------------------------------
WULF_LCA_14_INDICATORS: dict[str, tuple[float, float, float]] = {
    "Human toxicity, non-cancer (nCTUh)": (37.5, 14.8, 27.1),
    "Human toxicity, cancer (100 nCTUh)": (9.77, 5.07, 4.34),
    "Ionizing radiation (100 Bq U235 eq)": (27.6, 0.33, 32.0),
    "Ozone depletion (ng CFC-11 eq)": (6.32, 4.38, 5.03),
    "Particulate matter (100 mg PM2.5 eq)": (20.0, 8.7, 24.6),
    "Photochemical ozone formation (g NMVOC)": (30.0, 16.4, 33.0),
    "Ecotoxicity, freshwater (CTUe)": (5.59, 3.31, 3.71),
    "Eutrophication, freshwater (10 mg P eq)": (12.8, 13.3, 9.32),
    "Eutrophication, marine (mg N-eq)": (11.2, 7.31, 11.6),
    "Water depletion (m3 world eq.)": (22.0, 22.3, 43.1),
    "Acidification (mMole H+ eq.)": (44.5, 21.6, 50.3),
    "Eutrophication, terrestrial (10 mMole N eq.)": (11.6, 6.5, 12.1),
    "Climate change (kg CO2 eq)": (29.8, 29.8, 29.8),
    "Resource depletion (10 mg Sb eq)": (12.9, 3.88, 9.38),
}

WULF_SLCA_23_INDICATORS_MED_RH: dict[str, tuple[float, float, float]] = {
    "Child labour, total": (0.98, 1.08, 0.60),
    "Frequency of forced labour": (0.46, 0.57, 0.16),
    "Goods produced by forced labour": (0.30, 0.29, 0.22),
    "Trafficking in persons": (2.30, 2.81, 1.34),
    "Weekly hours of work per employee": (0.26, 0.48, 0.45),
    "Fatal accidents": (0.40, 0.55, 0.26),
    "Health expenditure": (6.07, 6.24, 3.59),
    "Non-fatal accidents": (4.03, 13.82, 27.12),
    "Safety measures": (4.89, 5.71, 5.15),
    "Social security expenditures": (5.79, 5.72, 2.62),
    "Drinking water coverage": (2.60, 2.90, 1.65),
    "Education": (3.01, 2.32, 4.56),
    "Illiteracy, total": (4.45, 4.43, 2.21),
    "Youth illiteracy, total": (0.75, 0.81, 0.45),
    "Association and bargaining rights": (6.54, 16.48, 1.81),
    "Trade unionism": (25.75, 18.46, 43.89),
    "Violations of employment laws and regulations": (1.93, 3.22, 3.04),
    "Sanitation coverage": (13.89, 14.17, 8.15),
    "Gender wage gap": (5.47, 31.94, 7.96),
    "Unemployment": (0.81, 0.77, 37.43),
    "Women in the sectoral labour force": (1.85, 1.93, 3.93),
    "Fair salary": (5.46, 7.73, 2.30),
    "Indigenous rights": (1.44, 1.79, 0.78),
}

# Kuckshinrichs et al. (2017): 1,000 kg H2 batch -> 53.9 kWh/kg = 53,900 kWh; 118.25 kg H2/h -> 8.4567 h plant operation
H2_BATCH_KG = 1000.0
H2_BUNDLES = 20  # 20 pressurized cylinder bundles of 50 kg each (billed in count-trap unit LO)
H2_KWH_PER_KG = 53.9
H2_HOURS_PER_BATCH = round(H2_BATCH_KG / 118.25, 2)  # 8.46 HUR
H2_LCOH_EUR_PER_KG = (3.64, 4.22, 4.31)
H2_WAGE_RATE_INDEX = (1.00, 0.93, 0.62)  # Kuckshinrichs et al. (2017), Table 4 (Statistisches Bundesamt)

# ---------------------------------------------------------------------------
# Verbatim published data from Rahmah et al. (2024, Heliyon 10(19), e38630)
# Order of tuple entries: (Monocropping CM, Intercropping I IC-I, Intercropping II IC-II) per 1 kg cocoa
# ---------------------------------------------------------------------------
COCOA_BATCH_KG = 1000.0
COCOA_BAGS = 20  # 20 standard 50-kg jute sacks (billed in Rec 21 packaging count-trap unit XBG)
# Table 1 exact sum of Human labor (hr/kg) across Seeding & Nursery + Land Prep + Maint. I + Maint. II + Harvesting:
COCOA_LABOR_HR_BY_STAGE = {
    "Seeding and Nursery": (0.00053, 0.00036, 0.00041),
    "Land Preparation and Planting": (0.00427, 0.00284, 0.00328),
    "Maintenance I": (0.00711, 0.05689, 0.02626),
    "Maintenance II": (0.00747, 0.08533, 0.03938),
    "Harvesting": (0.00960, 0.00924, 0.01231),
}
COCOA_LABOR_HR_PER_KG = tuple(
    round(sum(v[idx] for v in COCOA_LABOR_HR_BY_STAGE.values()), 5) for idx in range(3)
)  # (0.02898, 0.15466, 0.08164) hr/kg -> (28.98, 154.66, 81.64) HUR per 1,000 kg batch
COCOA_LCC_USD_PER_KG = (0.186, 0.336, 0.256)          # Table 6: Total expenditure (USD/kg)
COCOA_INCOME_USD_PER_KG = (0.317, 0.507, 0.665)       # Table 6: Total farm income (USD/kg)
COCOA_GWP_UNALLOC_KG_CO2E = (0.22, 0.34, 0.26)        # Table 4: Unallocated GWP (kg CO2 eq/kg cocoa)
COCOA_GWP_ECOEFF_KG_CO2E = (1.25355, 1.73295, 0.52665)  # Table 9: Value-allocated eco-efficiency GWP
COCOA_SSI = (0.6057, 0.7556, 0.7947)                  # Table 8: Social Sustainability Index (0-1, higher=better)
COCOA_SOCIAL_DEFICIT = tuple(round(1.0 - s, 4) for s in COCOA_SSI)  # (0.3943, 0.2444, 0.2053)


def build_ubl_invoice_xml(
    inv_id: str,
    currency: str,
    supplier_name: str,
    origin_country: str,
    buyer_country: str,
    commodity_code: str,
    item_name: str,
    billed_qty: int,
    billed_unit: str,
    unit_price: float,
    vat_pct: float,
    tier3_props: list[tuple[str, str]] | None = None,
) -> bytes:
    """Emit a Peppol BIS Billing 3.0.22-compliant OASIS UBL 2.1 XML invoice."""
    line_amt = round(billed_qty * unit_price, 2)
    tax_amt = round(line_amt * (vat_pct / 100.0), 2)
    payable = round(line_amt + tax_amt, 2)
    props_xml = ""
    if tier3_props:
        chunks = [
            f"""      <cac:AdditionalItemProperty>
        <cbc:Name>{k}</cbc:Name>
        <cbc:Value>{v}</cbc:Value>
      </cac:AdditionalItemProperty>"""
            for k, v in tier3_props
        ]
        props_xml = "\n" + "\n".join(chunks)

    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Invoice xmlns="urn:oasis:names:specification:ubl:schema:xsd:Invoice-2"
         xmlns:cac="urn:oasis:names:specification:ubl:schema:xsd:CommonAggregateComponents-2"
         xmlns:cbc="urn:oasis:names:specification:ubl:schema:xsd:CommonBasicComponents-2">
  <cbc:CustomizationID>urn:cen.eu:en16931:2017#compliant#urn:fdc:peppol.eu:2017:poacc:billing:3.0</cbc:CustomizationID>
  <cbc:ProfileID>urn:fdc:peppol.eu:2017:poacc:billing:01:1.0</cbc:ProfileID>
  <cbc:ID>{inv_id}</cbc:ID>
  <cbc:IssueDate>2026-11-26</cbc:IssueDate>
  <cbc:DueDate>2026-12-26</cbc:DueDate>
  <cbc:InvoiceTypeCode>380</cbc:InvoiceTypeCode>
  <cbc:DocumentCurrencyCode>{currency}</cbc:DocumentCurrencyCode>
  <cbc:BuyerReference>BENCHMARK-LCSA-2026</cbc:BuyerReference>
  <cac:AccountingSupplierParty>
    <cac:Party>
      <cbc:EndpointID schemeID="0088">0000000000017</cbc:EndpointID>
      <cac:PartyName><cbc:Name>{supplier_name}</cbc:Name></cac:PartyName>
      <cac:PostalAddress>
        <cbc:CityName>Benchmark Site</cbc:CityName>
        <cac:Country><cbc:IdentificationCode>{origin_country}</cbc:IdentificationCode></cac:Country>
      </cac:PostalAddress>
      <cac:PartyTaxScheme>
        <cbc:CompanyID>{origin_country}999999999</cbc:CompanyID>
        <cac:TaxScheme><cbc:ID>VAT</cbc:ID></cac:TaxScheme>
      </cac:PartyTaxScheme>
      <cac:PartyLegalEntity>
        <cbc:RegistrationName>{supplier_name}</cbc:RegistrationName>
      </cac:PartyLegalEntity>
    </cac:Party>
  </cac:AccountingSupplierParty>
  <cac:AccountingCustomerParty>
    <cac:Party>
      <cbc:EndpointID schemeID="0088">0000000000024</cbc:EndpointID>
      <cac:PartyName><cbc:Name>Benchmark Procurement Buyer</cbc:Name></cac:PartyName>
      <cac:PostalAddress>
        <cbc:CityName>Buyer City</cbc:CityName>
        <cac:Country><cbc:IdentificationCode>{buyer_country}</cbc:IdentificationCode></cac:Country>
      </cac:PostalAddress>
      <cac:PartyLegalEntity>
        <cbc:RegistrationName>Benchmark Procurement Buyer</cbc:RegistrationName>
      </cac:PartyLegalEntity>
    </cac:Party>
  </cac:AccountingCustomerParty>
  <cac:TaxTotal>
    <cbc:TaxAmount currencyID="{currency}">{tax_amt:.2f}</cbc:TaxAmount>
    <cac:TaxSubtotal>
      <cbc:TaxableAmount currencyID="{currency}">{line_amt:.2f}</cbc:TaxableAmount>
      <cbc:TaxAmount currencyID="{currency}">{tax_amt:.2f}</cbc:TaxAmount>
      <cac:TaxCategory>
        <cbc:ID>S</cbc:ID>
        <cbc:Percent>{vat_pct:.1f}</cbc:Percent>
        <cac:TaxScheme><cbc:ID>VAT</cbc:ID></cac:TaxScheme>
      </cac:TaxCategory>
    </cac:TaxSubtotal>
  </cac:TaxTotal>
  <cac:LegalMonetaryTotal>
    <cbc:LineExtensionAmount currencyID="{currency}">{line_amt:.2f}</cbc:LineExtensionAmount>
    <cbc:TaxExclusiveAmount currencyID="{currency}">{line_amt:.2f}</cbc:TaxExclusiveAmount>
    <cbc:TaxInclusiveAmount currencyID="{currency}">{payable:.2f}</cbc:TaxInclusiveAmount>
    <cbc:PayableAmount currencyID="{currency}">{payable:.2f}</cbc:PayableAmount>
  </cac:LegalMonetaryTotal>
  <cac:InvoiceLine>
    <cbc:ID>1</cbc:ID>
    <cbc:InvoicedQuantity unitCode="{billed_unit}">{billed_qty}</cbc:InvoicedQuantity>
    <cbc:LineExtensionAmount currencyID="{currency}">{line_amt:.2f}</cbc:LineExtensionAmount>
    <cac:Item>
      <cbc:Name>{item_name}</cbc:Name>
      <cac:OriginCountry><cbc:IdentificationCode>{origin_country}</cbc:IdentificationCode></cac:OriginCountry>
      <cac:CommodityClassification>
        <cbc:ItemClassificationCode listID="TST">{commodity_code}</cbc:ItemClassificationCode>
      </cac:CommodityClassification>
      <cac:ClassifiedTaxCategory>
        <cbc:ID>S</cbc:ID>
        <cbc:Percent>{vat_pct:.1f}</cbc:Percent>
        <cac:TaxScheme><cbc:ID>VAT</cbc:ID></cac:TaxScheme>
      </cac:ClassifiedTaxCategory>{props_xml}
    </cac:Item>
    <cac:Price>
      <cbc:PriceAmount currencyID="{currency}">{unit_price:.2f}</cbc:PriceAmount>
    </cac:Price>
  </cac:InvoiceLine>
</Invoice>
"""
    return xml.encode("utf-8")


def parse_tier3_invoice_metrics(xml_path: Path) -> dict[str, float]:
    """Parse net spend and verified Tier 3 sustainability properties directly from a UBL 2.1 XML invoice."""
    doc = ET.parse(str(xml_path))
    ln = doc.xpath("/inv:Invoice/cac:InvoiceLine[1]", namespaces=NS)[0]
    net_spend = float(ln.xpath("string(cbc:LineExtensionAmount)", namespaces=NS))
    props: dict[str, float] = {}
    for p in ln.xpath("cac:Item/cac:AdditionalItemProperty", namespaces=NS):
        name = str(p.xpath("string(cbc:Name)", namespaces=NS)).strip()
        val_txt = str(p.xpath("string(cbc:Value)", namespaces=NS)).strip()
        key, _unit, val = parse_lcsa_property(p)
        if key:
            props[key] = val
        else:
            try:
                props[name] = float(val_txt)
            except ValueError:
                pass
    props["net_spend"] = net_spend
    return props


def topsis_winners(W: np.ndarray, E_rel: np.ndarray, C_rel: np.ndarray, S_rel: np.ndarray) -> np.ndarray:
    """Vectorized TOPSIS winner index for each weight vector in W (lower raw pillar values = better)."""
    X = np.vstack([E_rel, C_rel, S_rel])  # (3, J)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    R = X / norms  # (3, J)
    # Weighted normalized matrix V: (N, 3, J)
    V = W[:, :, None] * R[None, :, :]
    ideal_best = np.min(V, axis=2, keepdims=True)
    ideal_worst = np.max(V, axis=2, keepdims=True)
    d_best = np.linalg.norm(V - ideal_best, axis=1)
    d_worst = np.linalg.norm(V - ideal_worst, axis=1)
    denom = d_best + d_worst
    closeness = np.where(denom > 0, d_worst / denom, 0.5)
    return np.argmax(closeness, axis=1)


def run_smaa_comparison(
    W: np.ndarray,
    regimes: dict[str, np.ndarray],
    options: list[str],
    E_true: np.ndarray,
    C_true: np.ndarray,
    S_true: np.ndarray,
    E_t3: np.ndarray,
    C_t3: np.ndarray,
    S_t3: np.ndarray,
    pro_indices: list[int],
) -> dict[str, Any]:
    """Evaluate Truth, Tier 1 (spend), Tier 2 (physical E + spend S), and Tier 3 (parsed UBL XML)."""
    en_true = E_true / E_true[0]
    cn_true = C_true / C_true[0]
    sn_true = S_true / S_true[0]

    # Tier 1: single sector spend multiplier -> every pillar scales with net invoice amount C_t3
    cn_inv = C_t3 / C_t3[0]
    en_t1, cn_t1, sn_t1 = cn_inv.copy(), cn_inv.copy(), cn_inv.copy()

    # Tier 2: physical quantity resolves E, while S still scales with invoice spend
    en_t2 = E_t3 / E_t3[0]
    cn_t2 = cn_inv.copy()
    sn_t2 = cn_inv.copy()

    # Tier 3: parsed directly from validated Peppol BIS 3.0.22 UBL XML item attributes
    en_t3 = E_t3 / E_t3[0]
    cn_t3 = cn_inv.copy()
    sn_t3 = S_t3 / S_t3[0]

    tiers = {
        "Truth": (en_true, cn_true, sn_true),
        "Tier1_UBL_Monetary": (en_t1, cn_t1, sn_t1),
        "Tier2_UBL_Quantity": (en_t2, cn_t2, sn_t2),
        "Tier3_UBL_ItemProp": (en_t3, cn_t3, sn_t3),
    }

    out: dict[str, Any] = {
        "normalized_pillars": {
            opt: {
                "E_rel": round(float(en_true[j]), 4),
                "C_rel": round(float(cn_true[j]), 4),
                "S_rel": round(float(sn_true[j]), 4),
            }
            for j, opt in enumerate(options)
        },
        "by_regime": {},
    }

    for rname, mask in regimes.items():
        Wm = W[mask]
        u_true = Wm[:, [0]] * en_true + Wm[:, [1]] * cn_true + Wm[:, [2]] * sn_true
        w_true_wsm = np.argmin(u_true, axis=1)
        w_true_top = topsis_winners(Wm, en_true, cn_true, sn_true)
        reg_dict: dict[str, Any] = {}
        for tname, (e_v, c_v, s_v) in tiers.items():
            u_t = Wm[:, [0]] * e_v + Wm[:, [1]] * c_v + Wm[:, [2]] * s_v
            w_t_wsm = np.argmin(u_t, axis=1)
            w_t_top = topsis_winners(Wm, e_v, c_v, s_v)
            b1 = {options[j]: round(float(np.mean(w_t_wsm == j) * 100.0), 2) for j in range(len(options))}
            pro_sum = round(sum(b1[options[j]] for j in pro_indices), 2)
            inv_wsm = 0.0 if tname == "Truth" else round(float(np.mean(w_t_wsm != w_true_wsm) * 100.0), 2)
            inv_top = 0.0 if tname == "Truth" else round(float(np.mean(w_t_top != w_true_top) * 100.0), 2)
            reg_dict[tname] = {
                "b1_pct": b1,
                "pro_sustainability_b1_pct": pro_sum,
                "wrong_choice_wsm_pct": inv_wsm,
                "wrong_choice_topsis_pct": inv_top,
            }
        out["by_regime"][rname] = reg_dict

    # Verify Proposition 1 Eq. (3) exact identity on Global_Simplex: Inv_T1 == 100 - b1_true(cheapest)
    b1_cheap_true = out["by_regime"]["Global_Simplex"]["Truth"]["b1_pct"][options[0]]
    inv_t1_obs = out["by_regime"]["Global_Simplex"]["Tier1_UBL_Monetary"]["wrong_choice_wsm_pct"]
    out["prop1_eq3_predicted_inv_pct"] = round(100.0 - b1_cheap_true, 2)
    out["prop1_eq3_observed_inv_pct"] = inv_t1_obs
    assert abs(out["prop1_eq3_predicted_inv_pct"] - inv_t1_obs) < 1e-6
    return out


def main() -> None:
    XML_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    W = rng.dirichlet([1.0, 1.0, 1.0], size=N_WEIGHTS)
    regimes = {
        "Global_Simplex": np.ones(N_WEIGHTS, dtype=bool),
        "Balanced_ESG": (W[:, 0] >= 0.20) & (W[:, 1] >= 0.20) & (W[:, 2] >= 0.20),
        "Climate_Regulator": (W[:, 0] >= 0.45) & (W[:, 0] <= 0.75),
        "Worker_MSME_Advocate": (W[:, 2] >= 0.45) & (W[:, 2] <= 0.75),
    }

    # 1. Compute published H2 indicators from Wulf et al. (2022, Table 2)
    h2_e_rel = [
        float(np.mean([vals[idx] / vals[0] for vals in WULF_LCA_14_INDICATORS.values()]))
        for idx in range(3)
    ]
    h2_fair_salary = list(WULF_SLCA_23_INDICATORS_MED_RH["Fair salary"])
    h2_all23_slca = [
        round(sum(vals[idx] for vals in WULF_SLCA_23_INDICATORS_MED_RH.values()), 2)
        for idx in range(3)
    ]

    # 2. Emit count-trap (Tier 1/2 native) and remediated (Tier 3) UBL 2.1 XML invoices for both cases
    h2_sites = [("DE", "Germany AWE Site"), ("AT", "Austria AWE Site"), ("ES", "Spain AWE Site")]
    h2_trap_paths: list[Path] = []
    h2_t3_paths: list[Path] = []
    for idx, (cc, sname) in enumerate(h2_sites):
        bundle_price = round((H2_BATCH_KG * H2_LCOH_EUR_PER_KG[idx]) / H2_BUNDLES, 2)
        p_trap = XML_DIR / f"h2_{cc.lower()}_count_trap.xml"
        p_trap.write_bytes(
            build_ubl_invoice_xml(
                inv_id=f"INV-H2-TRAP-{cc}",
                currency="EUR",
                supplier_name=sname,
                origin_country=cc,
                buyer_country="NL",
                commodity_code="24111500",
                item_name="Compressed electrolytic hydrogen (30 bar, 50-kg cylinder bundle)",
                billed_qty=H2_BUNDLES,
                billed_unit="LO",
                unit_price=bundle_price,
                vat_pct=19.0,
                tier3_props=None,
            )
        )
        h2_trap_paths.append(p_trap)

        p_t3 = XML_DIR / f"h2_{cc.lower()}_tier3.xml"
        p_t3.write_bytes(
            build_ubl_invoice_xml(
                inv_id=f"INV-H2-T3-{cc}",
                currency="EUR",
                supplier_name=sname,
                origin_country=cc,
                buyer_country="NL",
                commodity_code="24111500",
                item_name="Compressed electrolytic hydrogen (30 bar, 50-kg cylinder bundle)",
                billed_qty=H2_BUNDLES,
                billed_unit="LO",
                unit_price=bundle_price,
                vat_pct=19.0,
                tier3_props=[
                    ("LCSA_NET_MASS_KGM", f"{H2_BATCH_KG:.1f}"),
                    ("LCSA_ENERGY_USE_KWH", f"{H2_BATCH_KG * H2_KWH_PER_KG:.1f}"),
                    ("SLCA_WORK_HOURS_HUR", f"{H2_HOURS_PER_BATCH:.2f}"),
                    ("SLCA_WAGE_RATIO", f"{H2_WAGE_RATE_INDEX[idx]:.2f}"),
                    ("LCSA_ILCD_ENV_INDEX", f"{h2_e_rel[idx]:.6f}"),
                    ("SLCA_FAIR_SALARY_MRH_PER_KG", f"{h2_fair_salary[idx]:.2f}"),
                    ("SLCA_ALL23_MRH_PER_KG", f"{h2_all23_slca[idx]:.2f}"),
                    ("LCSA_EVIDENCE", "DOI:10.1007/978-3-030-77127-0_9;DOI:10.3389/fenrg.2017.00001"),
                ],
            )
        )
        h2_t3_paths.append(p_t3)

    cocoa_systems = [
        ("CM", "West Java Smallholder Cocoa Monocropping"),
        ("ICI", "West Java Smallholder Cocoa-Cabbage Intercropping I"),
        ("ICII", "West Java Smallholder Cocoa-Corn Intercropping II"),
    ]
    cocoa_trap_paths: list[Path] = []
    cocoa_t3_paths: list[Path] = []
    for idx, (code, sname) in enumerate(cocoa_systems):
        bag_price = round((COCOA_BATCH_KG * COCOA_LCC_USD_PER_KG[idx]) / COCOA_BAGS, 2)
        p_trap = XML_DIR / f"cocoa_{code.lower()}_count_trap.xml"
        p_trap.write_bytes(
            build_ubl_invoice_xml(
                inv_id=f"INV-COCOA-TRAP-{code}",
                currency="USD",
                supplier_name=sname,
                origin_country="ID",
                buyer_country="SG",
                commodity_code="01144100",
                item_name="Fermented smallholder cocoa beans (50-kg jute sack)",
                billed_qty=COCOA_BAGS,
                billed_unit="XBG",
                unit_price=bag_price,
                vat_pct=11.0,
                tier3_props=None,
            )
        )
        cocoa_trap_paths.append(p_trap)

        p_t3 = XML_DIR / f"cocoa_{code.lower()}_tier3.xml"
        # Farmer income-to-expenditure ratio from Table 6 (0.317/0.186=1.70, 0.507/0.336=1.51, 0.665/0.256=2.60)
        income_ratio = round(COCOA_INCOME_USD_PER_KG[idx] / COCOA_LCC_USD_PER_KG[idx], 2)
        p_t3.write_bytes(
            build_ubl_invoice_xml(
                inv_id=f"INV-COCOA-T3-{code}",
                currency="USD",
                supplier_name=sname,
                origin_country="ID",
                buyer_country="SG",
                commodity_code="01144100",
                item_name="Fermented smallholder cocoa beans (50-kg jute sack)",
                billed_qty=COCOA_BAGS,
                billed_unit="XBG",
                unit_price=bag_price,
                vat_pct=11.0,
                tier3_props=[
                    ("LCSA_NET_MASS_KGM", f"{COCOA_BATCH_KG:.1f}"),
                    ("SLCA_WORK_HOURS_HUR", f"{COCOA_BATCH_KG * COCOA_LABOR_HR_PER_KG[idx]:.2f}"),
                    ("SLCA_WAGE_RATIO", f"{income_ratio:.2f}"),
                    ("LCSA_ECOEFF_GWP_KG_CO2E", f"{COCOA_GWP_ECOEFF_KG_CO2E[idx]:.5f}"),
                    ("LCSA_UNALLOC_GWP_KG_CO2E", f"{COCOA_GWP_UNALLOC_KG_CO2E[idx]:.2f}"),
                    ("SLCA_SOCIAL_DEFICIT_INDEX", f"{COCOA_SOCIAL_DEFICIT[idx]:.4f}"),
                    ("LCSA_EVIDENCE", "DOI:10.1016/j.heliyon.2024.e38630"),
                ],
            )
        )
        cocoa_t3_paths.append(p_t3)

    # 3. Validate all 12 invoices via ubl_lcsa_cli.py AND official OpenPeppol BIS Billing 3.0.22 (Saxon-HE)
    trap_cli = audit_batch(h2_trap_paths + cocoa_trap_paths)
    t3_cli = audit_batch(h2_t3_paths + cocoa_t3_paths)
    assert trap_cli["batch_spend_weighted_completeness"]["tier2_native_p_Q"] == 0.0
    assert trap_cli["batch_spend_weighted_completeness"]["tier2_native_p_L"] == 0.0
    assert all("LCSA-R1" in r["schematron_failed_rules"] for r in trap_cli["invoice_reports"])
    assert t3_cli["batch_spend_weighted_completeness"]["tier3_remediated_p_Q"] == 1.0
    assert t3_cli["batch_spend_weighted_completeness"]["tier3_remediated_p_L"] == 1.0
    assert all(
        r["ubl21_xsd_valid"] and r["schematron_failed_rules"] == [] and "Tier 3" in r["decision_governance"]["achieved_tier"]
        for r in t3_cli["invoice_reports"]
    )

    xsd = ET.XMLSchema(ET.parse(str(XSD_PATH)))
    peppol_bis_checks: dict[str, Any] = {}
    with PySaxonProcessor(license=False) as proc:
        bis_rules = compile_rules(proc)
        # All 12 case invoices (count-trap and Tier 3) must pass Peppol BIS: count traps are syntactically valid
        for p in h2_trap_paths + cocoa_trap_paths + h2_t3_paths + cocoa_t3_paths:
            raw = p.read_bytes()
            xsd_ok = bool(xsd.validate(ET.fromstring(raw)))
            findings = []
            for rs, exe in bis_rules.items():
                for f in run_schematron(proc, exe, raw):
                    findings.append({"rule_set": rs, **f})
            fatals = Counter(f["id"] for f in findings if f["flag"] == "fatal")
            warns = Counter(f["id"] for f in findings if f["flag"] == "warning")
            peppol_bis_checks[p.name] = {
                "xsd_valid": xsd_ok,
                "fatal_count": sum(fatals.values()),
                "warning_count": sum(warns.values()),
            }
            assert xsd_ok and sum(fatals.values()) == 0 and sum(warns.values()) == 0, (p.name, fatals, warns)

    # 4. Parse Tier 3 XML invoices directly and run SMAA & TOPSIS comparisons
    h2_parsed = [parse_tier3_invoice_metrics(p) for p in h2_t3_paths]
    cocoa_parsed = [parse_tier3_invoice_metrics(p) for p in cocoa_t3_paths]

    h2_opts = ["Germany (3.64 EUR/kg)", "Austria (4.22 EUR/kg)", "Spain (4.31 EUR/kg)"]
    res_h2_main = run_smaa_comparison(
        W,
        regimes,
        h2_opts,
        E_true=np.array(h2_e_rel),
        C_true=np.array(H2_LCOH_EUR_PER_KG) * H2_BATCH_KG,
        S_true=np.array(h2_fair_salary) * H2_BATCH_KG,
        E_t3=np.array([d["LCSA_ILCD_ENV_INDEX"] for d in h2_parsed]),
        C_t3=np.array([d["net_spend"] for d in h2_parsed]),
        S_t3=np.array([d["LCSA_NET_MASS"] * d["SLCA_FAIR_SALARY_MRH_PER_KG"] for d in h2_parsed]),
        pro_indices=[1, 2],
    )
    res_h2_all23 = run_smaa_comparison(
        W,
        regimes,
        h2_opts,
        E_true=np.array(h2_e_rel),
        C_true=np.array(H2_LCOH_EUR_PER_KG) * H2_BATCH_KG,
        S_true=np.array(h2_all23_slca) * H2_BATCH_KG,
        E_t3=np.array([d["LCSA_ILCD_ENV_INDEX"] for d in h2_parsed]),
        C_t3=np.array([d["net_spend"] for d in h2_parsed]),
        S_t3=np.array([d["LCSA_NET_MASS"] * d["SLCA_ALL23_MRH_PER_KG"] for d in h2_parsed]),
        pro_indices=[1, 2],
    )

    cocoa_opts = ["Monocropping CM ($0.186/kg)", "Intercropping I ($0.336/kg)", "Intercropping II ($0.256/kg)"]
    res_cocoa_ecoeff = run_smaa_comparison(
        W,
        regimes,
        cocoa_opts,
        E_true=np.array(COCOA_GWP_ECOEFF_KG_CO2E) * COCOA_BATCH_KG,
        C_true=np.array(COCOA_LCC_USD_PER_KG) * COCOA_BATCH_KG,
        S_true=np.array(COCOA_SOCIAL_DEFICIT) * COCOA_BATCH_KG,
        E_t3=np.array([d["LCSA_NET_MASS"] * d["LCSA_ECOEFF_GWP_KG_CO2E"] for d in cocoa_parsed]),
        C_t3=np.array([d["net_spend"] for d in cocoa_parsed]),
        S_t3=np.array([d["LCSA_NET_MASS"] * d["SLCA_SOCIAL_DEFICIT_INDEX"] for d in cocoa_parsed]),
        pro_indices=[1, 2],
    )
    res_cocoa_unalloc = run_smaa_comparison(
        W,
        regimes,
        cocoa_opts,
        E_true=np.array(COCOA_GWP_UNALLOC_KG_CO2E) * COCOA_BATCH_KG,
        C_true=np.array(COCOA_LCC_USD_PER_KG) * COCOA_BATCH_KG,
        S_true=np.array(COCOA_SOCIAL_DEFICIT) * COCOA_BATCH_KG,
        E_t3=np.array([d["LCSA_NET_MASS"] * d["LCSA_UNALLOC_GWP_KG_CO2E"] for d in cocoa_parsed]),
        C_t3=np.array([d["net_spend"] for d in cocoa_parsed]),
        S_t3=np.array([d["LCSA_NET_MASS"] * d["SLCA_SOCIAL_DEFICIT_INDEX"] for d in cocoa_parsed]),
        pro_indices=[1, 2],
    )

    # Proposition 3 symmetric completeness thresholds p*(1/3, 1/3, 1/3) on real published options:
    # Cocoa IC-II vs CM: pi = 0.256/0.186 - 1 = 0.3763; alpha = 1 - 0.52665/1.25355 = 0.5799; beta = 1 - 0.2053/0.3943 = 0.4793
    pi_cocoa = COCOA_LCC_USD_PER_KG[2] / COCOA_LCC_USD_PER_KG[0] - 1.0
    alpha_cocoa = 1.0 - COCOA_GWP_ECOEFF_KG_CO2E[2] / COCOA_GWP_ECOEFF_KG_CO2E[0]
    beta_cocoa = 1.0 - COCOA_SOCIAL_DEFICIT[2] / COCOA_SOCIAL_DEFICIT[0]
    p_star_cocoa_equal = pi_cocoa / ((1.0 / 3.0) * (alpha_cocoa + pi_cocoa) + (1.0 / 3.0) * (beta_cocoa + pi_cocoa))

    # Same Proposition 3 threshold for each hydrogen site against cheapest Germany (equal weights).
    # beta < 0 (worse fair-salary risk than Germany) can make the threshold exceed 1 or turn negative,
    # meaning no coverage level makes that site truly preferable at equal weights; reported as None.
    def p_star_equal(pi: float, alpha: float, beta: float) -> float | None:
        denom = (1.0 / 3.0) * (alpha + pi) + (1.0 / 3.0) * (beta + pi)
        val = pi / denom if denom > 0 else float("inf")
        return round(val, 4) if 0.0 < val <= 1.0 else None

    h2_prop3 = {}
    for idx, site in ((1, "AT"), (2, "ES")):
        pi_h = H2_LCOH_EUR_PER_KG[idx] / H2_LCOH_EUR_PER_KG[0] - 1.0
        alpha_h = 1.0 - h2_e_rel[idx] / h2_e_rel[0]
        beta_h = 1.0 - h2_fair_salary[idx] / h2_fair_salary[0]
        h2_prop3[f"{site}_vs_DE"] = {
            "pi_premium": round(pi_h, 4),
            "alpha_env_reduction": round(alpha_h, 4),
            "beta_fair_salary_reduction": round(beta_h, 4),
            "prop3_p_star_equal_weights": p_star_equal(pi_h, alpha_h, beta_h),
        }

    # Flat CSV table for Supporting Information (Online Resource 1)
    rows = []
    case_specs = [
        ("European hydrogen (Wulf et al., 2022; Fair salary S-LCA)", res_h2_main, h2_opts[0]),
        ("European hydrogen (Wulf et al., 2022; all 23 PSILCA S-LCA rows)", res_h2_all23, h2_opts[0]),
        ("Indonesian cocoa MSMEs (Rahmah et al., 2024; eco-efficiency GWP)", res_cocoa_ecoeff, cocoa_opts[0]),
        ("Indonesian cocoa MSMEs (Rahmah et al., 2024; unallocated GWP)", res_cocoa_unalloc, cocoa_opts[0]),
    ]
    for label, res_obj, cheap_opt in case_specs:
        for rkey in ("Global_Simplex", "Balanced_ESG", "Worker_MSME_Advocate"):
            for tkey in ("Truth", "Tier1_UBL_Monetary", "Tier2_UBL_Quantity", "Tier3_UBL_ItemProp"):
                cell = res_obj["by_regime"][rkey][tkey]
                rows.append({
                    "benchmark": label,
                    "regime": rkey,
                    "tier": tkey,
                    "cheapest_option_b1_pct": cell["b1_pct"][cheap_opt],
                    "cleaner_fairer_b1_pct": cell["pro_sustainability_b1_pct"],
                    "wrong_choice_wsm_pct": cell["wrong_choice_wsm_pct"],
                    "wrong_choice_topsis_pct": cell["wrong_choice_topsis_pct"],
                })
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)

    summary = {
        "seed": SEED,
        "smaa_weight_draws": N_WEIGHTS,
        "xml_validation": {
            "count_trap_invoices_audited": len(trap_cli["invoice_reports"]),
            "count_trap_native_p_Q": trap_cli["batch_spend_weighted_completeness"]["tier2_native_p_Q"],
            "count_trap_native_p_L": trap_cli["batch_spend_weighted_completeness"]["tier2_native_p_L"],
            "count_trap_rejected_by_LCSA_R1": True,
            "tier3_invoices_audited": len(t3_cli["invoice_reports"]),
            "tier3_remediated_p_Q": t3_cli["batch_spend_weighted_completeness"]["tier3_remediated_p_Q"],
            "tier3_remediated_p_L": t3_cli["batch_spend_weighted_completeness"]["tier3_remediated_p_L"],
            "peppol_bis_3_0_22_checks": peppol_bis_checks,
        },
        "benchmark_1_european_hydrogen": {
            "sources": [
                "Wulf, Zapp, Schreiber, & Kuckshinrichs (2022), https://doi.org/10.1007/978-3-030-77127-0_9",
                "Kuckshinrichs, Ketelaer, & Koj (2017), https://doi.org/10.3389/fenrg.2017.00001",
            ],
            "batch_kg_h2": H2_BATCH_KG,
            "electricity_kwh_per_kg": H2_KWH_PER_KG,
            "plant_hours_per_batch": H2_HOURS_PER_BATCH,
            "lcoh_eur_per_kg": dict(zip(["DE", "AT", "ES"], H2_LCOH_EUR_PER_KG)),
            "ilcd_14_env_index_vs_DE": {k: round(v, 4) for k, v in zip(["DE", "AT", "ES"], h2_e_rel)},
            "fair_salary_med_rh_per_kg": dict(zip(["DE", "AT", "ES"], h2_fair_salary)),
            "all23_psilca_med_rh_per_kg": dict(zip(["DE", "AT", "ES"], h2_all23_slca)),
            "prop3_vs_DE": h2_prop3,
            "results_fair_salary": res_h2_main,
            "results_all23_psilca": res_h2_all23,
        },
        "benchmark_2_indonesian_cocoa_msme": {
            "sources": [
                "Rahmah et al. (2024), Heliyon 10(19), e38630, https://doi.org/10.1016/j.heliyon.2024.e38630",
            ],
            "batch_kg_cocoa": COCOA_BATCH_KG,
            "direct_labor_hr_per_kg": dict(zip(["CM", "IC_I", "IC_II"], COCOA_LABOR_HR_PER_KG)),
            "lcc_expenditure_usd_per_kg": dict(zip(["CM", "IC_I", "IC_II"], COCOA_LCC_USD_PER_KG)),
            "ecoeff_gwp_kg_co2e": dict(zip(["CM", "IC_I", "IC_II"], COCOA_GWP_ECOEFF_KG_CO2E)),
            "unalloc_gwp_kg_co2e": dict(zip(["CM", "IC_I", "IC_II"], COCOA_GWP_UNALLOC_KG_CO2E)),
            "social_deficit_1_minus_ssi": dict(zip(["CM", "IC_I", "IC_II"], COCOA_SOCIAL_DEFICIT)),
            "ic_ii_vs_cm_parameters": {
                "pi_premium": round(pi_cocoa, 4),
                "alpha_ecoeff_abatement": round(alpha_cocoa, 4),
                "beta_social_reduction": round(beta_cocoa, 4),
                "prop3_p_star_equal_weights": round(p_star_cocoa_equal, 4),
            },
            "results_ecoefficiency_gwp": res_cocoa_ecoeff,
            "results_unallocated_gwp": res_cocoa_unalloc,
        },
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Published empirical LCSA cases verified & Peppol BIS 3.0.22 XML validated!")
    for label, res_obj, _ in case_specs:
        g = res_obj["by_regime"]["Global_Simplex"]
        w = res_obj["by_regime"]["Worker_MSME_Advocate"]
        print(
            f"  {label:66s} | Global cleaner/fairer: Truth={g['Truth']['pro_sustainability_b1_pct']:5.2f}% "
            f"T1={g['Tier1_UBL_Monetary']['pro_sustainability_b1_pct']:5.2f}% "
            f"T2={g['Tier2_UBL_Quantity']['pro_sustainability_b1_pct']:5.2f}% "
            f"T3={g['Tier3_UBL_ItemProp']['pro_sustainability_b1_pct']:5.2f}% | "
            f"Worker T2 inv={w['Tier2_UBL_Quantity']['wrong_choice_wsm_pct']:5.2f}%"
        )


if __name__ == "__main__":
    main()
