"""Build and validate a Frictionless Data Package v1.0 (`datapackage.json`) and a standalone,
checksum-verified Zenodo Dataset archive (`dist/peppol-lcsa-units-and-procurement-dataset-v1.2.2.zip`)
packaging the reusable empirical data products of Study 3:

  1. 2,162-unit UN/ECE Rec 20/21 LCSA usability concordance (`data/unece_rec20_lcsa_concordance.csv`)
  2. 30,323-item OCDS public-procurement unit audit (`data/ocds_empirical_unit_breakdown.csv`)
  3. Published 3-pillar LCSA benchmark results & 12 Peppol-validated UBL 2.1 XML invoices
  4. Executable ISO Schematron rules (`schemas/peppol_lcsa_tier3_rules.sch`), sample Tier 3 invoice,
     and official OpenPeppol BIS Billing 3.0.22 controlled validation report.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_DP = ROOT / "datapackage.json"
DIST_DIR = ROOT / "dist"
OUT_ZIP = DIST_DIR / "peppol-lcsa-units-and-procurement-dataset-v1.2.2.zip"
OUT_SW_ZIP = DIST_DIR / "ubl-lcsa-pricetrap-v1.24.0.zip"
ZENODO_META = ROOT / ".zenodo.dataset.json"
ZENODO_SW_META = ROOT / ".zenodo.json"

DETERMINISTIC_ZIP_DT = (2026, 11, 27, 0, 0, 0)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_resource(
    name: str,
    rel_path: str,
    title: str,
    description: str,
    fields: list[dict[str, str]],
) -> dict[str, Any]:
    full = ROOT / rel_path
    df = pd.read_csv(full, keep_default_na=False)
    expected_cols = [f["name"] for f in fields]
    assert list(df.columns) == expected_cols, f"{rel_path} columns {list(df.columns)} != {expected_cols}"
    return {
        "name": name,
        "path": rel_path.replace("\\", "/"),
        "profile": "tabular-data-resource",
        "format": "csv",
        "mediatype": "text/csv",
        "encoding": "utf-8",
        "title": title,
        "description": description,
        "bytes": full.stat().st_size,
        "hash": f"sha256:{sha256_file(full)}",
        "row_count": int(len(df)),
        "schema": {"fields": fields},
    }


def file_resource(name: str, rel_path: str, fmt: str, mediatype: str, title: str, description: str) -> dict[str, Any]:
    full = ROOT / rel_path
    assert full.exists() and full.stat().st_size > 0, f"Missing resource: {rel_path}"
    return {
        "name": name,
        "path": rel_path.replace("\\", "/"),
        "profile": "data-resource",
        "format": fmt,
        "mediatype": mediatype,
        "encoding": "utf-8",
        "title": title,
        "description": description,
        "bytes": full.stat().st_size,
        "hash": f"sha256:{sha256_file(full)}",
    }


def main() -> None:
    resources: list[dict[str, Any]] = [
        csv_resource(
            name="unece-rec20-rec21-lcsa-concordance",
            rel_path="data/unece_rec20_lcsa_concordance.csv",
            title="UN/ECE Recommendation 20 & 21 (Peppol BIS 3.0 / PINT) LCSA Unit Usability Concordance (2,162 codes)",
            description=(
                "Complete classification of all 2,162 unit-of-measure codes in OpenPeppol UNECERec20-11e.xml "
                "(1,755 Rec 20 codes + 407 X-prefixed Rec 21 packaging codes) into eight LCSA semantic usability classes."
            ),
            fields=[
                {"name": "unit_code", "type": "string", "description": "UN/ECE Rec 20 or X-prefixed Rec 21 code"},
                {"name": "name", "type": "string", "description": "Official OpenPeppol / UN/ECE unit name"},
                {"name": "description", "type": "string", "description": "Official unit definition where provided"},
                {"name": "lcsa_usability_class", "type": "string", "description": "One of 8 mutually exclusive LCSA usability classes"},
                {"name": "elca_extensive_ready", "type": "integer", "description": "1 if extensive physical unit usable for E-LCA; 0 otherwise"},
                {"name": "slca_hours_ready", "type": "integer", "description": "1 if human working-time unit usable for activity S-LCA; 0 otherwise"},
                {"name": "is_x_packaging_code", "type": "integer", "description": "1 if X-prefixed UN/ECE Rec 21 packaging code; 0 otherwise"},
                {"name": "rationale", "type": "string", "description": "Classification rule explanation"},
            ],
        ),
        csv_resource(
            name="ocds-procurement-unit-audit-breakdown",
            rel_path="data/ocds_empirical_unit_breakdown.csv",
            title="Empirical Public-Procurement Unit Breakdown Across 30,323 OCDS Line Items (2025-2026)",
            description=(
                "Aggregated item counts, valued-item counts, and expenditure sums by jurisdiction and unit code across "
                "30,323 line items from Germany BMI eForms (2026), Bangkok BMA (2026), and US City of Portland (2025-2026)."
            ),
            fields=[
                {"name": "jurisdiction_key", "type": "string", "description": "Dataset identifier (DE_BMI_2026, TH_BMA_2026, US_PDX_2025_2026)"},
                {"name": "region_group", "type": "string", "description": "Human-readable jurisdiction and publication label"},
                {"name": "unit_scheme", "type": "string", "description": "Reported OCDS unit codelist scheme"},
                {"name": "unit_id", "type": "string", "description": "Reported unit code"},
                {"name": "unit_name", "type": "string", "description": "Reported unit name (including Thai unit labels for TH_BMA_2026)"},
                {"name": "item_count", "type": "integer", "description": "Number of procurement line items carrying this unit"},
                {"name": "valued_item_count", "type": "integer", "description": "Number of line items with a uniquely attributable monetary value"},
                {"name": "line_value_sum", "type": "number", "description": "Sum of attributable monetary values in local currency"},
                {"name": "lcsa_usability_class", "type": "string", "description": "Mapped LCSA semantic usability class"},
                {"name": "elca_extensive_ready", "type": "integer", "description": "1 if extensive physical unit; 0 otherwise"},
                {"name": "slca_hours_ready", "type": "integer", "description": "1 if human working-time unit; 0 otherwise"},
                {"name": "mapping_note", "type": "string", "description": "Concordance mapping note"},
            ],
        ),
        csv_resource(
            name="published-empirical-lcsa-benchmarks",
            rel_path="data/published_empirical_cases_table.csv",
            title="SMAA & TOPSIS Supplier-Selection Benchmark Results on One Published 3-Pillar LCSA Case",
            description=(
                "Selection shares and wrong-choice rates across Truth, Tier 1 (spend), Tier 2 (supplier environmental data + "
                "spend-based social score), and Tier 3 (published results carried in Peppol-valid item attributes) for "
                "European electrolytic hydrogen (Wulf et al., 2022; climate change per site from Wulf et al., 2021)."
            ),
            fields=[
                {"name": "benchmark", "type": "string", "description": "Published case and indicator specification"},
                {"name": "regime", "type": "string", "description": "SMAA stakeholder weight regime"},
                {"name": "tier", "type": "string", "description": "Credibility Ladder data tier"},
                {"name": "cheapest_option_b1_pct", "type": "number", "description": "First-place acceptability share of cheapest supplier (%)"},
                {"name": "cleaner_fairer_b1_pct", "type": "number", "description": "Combined first-place share of cleaner/fairer suppliers (%)"},
                {"name": "wrong_choice_wsm_pct", "type": "number", "description": "Decision error rate under weighted-sum model (%)"},
                {"name": "wrong_choice_topsis_pct", "type": "number", "description": "Decision error rate under TOPSIS (%)"},
            ],
        ),
        file_resource(
            name="unece-rec20-summary",
            rel_path="data/unece_rec20_summary.json",
            fmt="json",
            mediatype="application/json",
            title="Summary Counts and Shares of the 2,162 Peppol UN/ECE Rec 20/21 Units",
            description="Class totals and percentages for the E-Invoicing Semantic Gap audit.",
        ),
        file_resource(
            name="ocds-procurement-unit-summary",
            rel_path="data/ocds_empirical_unit_summary.json",
            fmt="json",
            mediatype="application/json",
            title="OCDS Procurement Audit Summary & Upstream Archive SHA-256 Checksums",
            description="Jurisdiction-level observed and spend-weighted p_Q and p_L shares plus SHA-256 digests of source archives.",
        ),
        file_resource(
            name="peppol-bis-3-0-22-validation-report",
            rel_path="data/peppol_bis_validation_report.json",
            fmt="json",
            mediatype="application/json",
            title="Controlled Peppol BIS Billing 3.0.22 Validation Report (CEN EN 16931 + PEPPOL Schematron)",
            description="Saxon-HE + SchXslt2 validation results comparing three UBL AdditionalItemProperty encodings.",
        ),
        file_resource(
            name="published-empirical-cases-summary",
            rel_path="data/published_empirical_cases_summary.json",
            fmt="json",
            mediatype="application/json",
            title="Detailed JSON Summary & Peppol XML Audit of the Published 3-Pillar LCSA Case",
            description="Published indicators (climate change per site from Wulf et al., 2021), XML validation status, and full regime-by-tier SMAA results.",
        ),
        file_resource(
            name="peppol-lcsa-tier3-schematron-rules",
            rel_path="schemas/peppol_lcsa_tier3_rules.sch",
            fmt="sch",
            mediatype="application/xml",
            title="Executable ISO Schematron Rules (LCSA-R0 to LCSA-R4b) for Peppol/UBL 2.1 Invoices",
            description="Zero-schema-extension business rules enforcing BR-54 compliance, dual units on count traps, supplier footprint unit syntax (LCSA-R1b), working hours, wage ratio, and tax/freight reconciliation.",
        ),
        file_resource(
            name="sample-tier3-lcsa-ubl21-invoice",
            rel_path="data/sample_tier3_lcsa_ubl21_invoice.xml",
            fmt="xml",
            mediatype="application/xml",
            title="Illustrative Two-Line Peppol BIS Billing 3.0.22-Compliant Tier 3 UBL 2.1 Invoice",
            description="Reference UBL 2.1 invoice passing OASIS XSD, CEN-EN16931-UBL.sch, and PEPPOL-EN16931-UBL.sch with zero errors and zero warnings.",
        ),
    ]

    for xml_p in sorted((ROOT / "data" / "empirical_case_invoices").glob("*.xml")):
        rel = xml_p.relative_to(ROOT).as_posix()
        resources.append(
            file_resource(
                name=xml_p.stem.replace("_", "-"),
                rel_path=rel,
                fmt="xml",
                mediatype="application/xml",
                title=f"Empirical Benchmark UBL 2.1 Invoice ({xml_p.name})",
                description="Generated OASIS UBL 2.1 / Peppol BIS 3.0.22 invoice for empirical LCSA benchmark testing.",
            )
        )

    assert resources[0]["row_count"] == 2162
    assert sum(pd.read_csv(ROOT / "data/ocds_empirical_unit_breakdown.csv")["item_count"]) == 30323

    datapackage = {
        "profile": "data-package",
        "name": "peppol-lcsa-units-and-procurement-dataset",
        "title": (
            "Peppol / UN/ECE Rec 20-21 LCSA Unit Concordance (2,162 Codes), 30,323-Item OCDS Public-Procurement "
            "Unit Audit, and Validated UBL 2.1 Sustainability Benchmark Invoices"
        ),
        "version": "1.2.2",
        "created": "2026-11-27",
        "id": "https://doi.org/10.5281/zenodo.24575849",
        "homepage": "https://github.com/jgp-founder/ubl-lcsa-pricetrap",
        "licenses": [
            {
                "name": "CC-BY-4.0",
                "title": "Creative Commons Attribution 4.0 International",
                "path": "https://creativecommons.org/licenses/by/4.0/",
            }
        ],
        "contributors": [
            {
                "title": "John Goyena Pardiñas",
                "role": "author",
                "organization": "Independent Researcher, Daraga, Albay, Philippines",
                "path": "https://orcid.org/0009-0004-1092-671X",
            }
        ],
        "keywords": [
            "industrial ecology",
            "life cycle sustainability assessment",
            "social life cycle assessment",
            "electronic invoicing",
            "OASIS UBL 2.1",
            "Peppol BIS Billing 3.0",
            "UN/ECE Recommendation 20",
            "Open Contracting Data Standard",
        ],
        "related_identifiers": [
            {
                "relation": "isSupplementedBy",
                "scheme": "doi",
                "identifier": "10.5281/zenodo.24648167",
                "note": "Companion replication software repository ubl-lcsa-pricetrap (https://github.com/jgp-founder/ubl-lcsa-pricetrap)",
            },
            {
                "relation": "isSupplementTo",
                "scheme": "url",
                "identifier": "https://github.com/ConnectingEurope/eInvoicing-EN16931/issues/558",
                "note": "CEN EN 16931 public technical discussion thread on BG-32 sustainability item attributes (plus OpenPeppol RFC PEPPOL-27145)",
            },
        ],
        "resources": resources,
    }
    OUT_DP.write_text(json.dumps(datapackage, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    zenodo_meta = {
        "upload_type": "dataset",
        "title": datapackage["title"],
        "version": "1.2.2",
        "publication_date": "2026-12-26",
        "creators": [
            {
                "name": "Pardiñas, John Goyena",
                "affiliation": "Independent Researcher, Daraga, Albay, Philippines",
                "orcid": "0009-0004-1092-671X",
            }
        ],
        "license": "cc-by-4.0",
        "keywords": datapackage["keywords"],
        "description": (
            "Standalone versioned dataset accompanying the study 'Higher Price, Worse Score: A Price Trap in Spend-Based "
            "Sustainability Assessment of Suppliers'. Includes the "
            "2,162-code UN/ECE Rec 20/21 LCSA usability concordance, the 30,323-item OCDS public-procurement unit audit "
            "(Germany, Thailand, United States), executable ISO Schematron rules (LCSA-R0..R4b), and 7 OASIS UBL 2.1 / "
            "Peppol BIS Billing 3.0.22 benchmark invoices."
        ),
    }
    ZENODO_META.write_text(json.dumps(zenodo_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Build deterministic standalone Zenodo Dataset ZIP
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    bundle_files: list[tuple[str, Path]] = [
        ("datapackage.json", OUT_DP),
        ("README.md", ROOT / "DATASET_README.md"),
        (".zenodo.json", ZENODO_META),
    ]
    for res in resources:
        bundle_files.append((res["path"], ROOT / res["path"]))

    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for arcname, fpath in bundle_files:
            zi = zipfile.ZipInfo(arcname, date_time=DETERMINISTIC_ZIP_DT)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zf.writestr(zi, fpath.read_bytes())

    # Verify ZIP integrity and SHA-256 round-trip
    with zipfile.ZipFile(OUT_ZIP, "r") as zf:
        assert zf.testzip() is None
        for res in resources:
            digest = hashlib.sha256(zf.read(res["path"])).hexdigest()
            assert f"sha256:{digest}" == res["hash"], f"Hash mismatch in ZIP for {res['path']}"

    # Also build the clean Software Replication Archive (`ubl-lcsa-pricetrap-v1.24.0.zip`) from tracked git files
    sw_meta = {
        "upload_type": "software",
        "title": "ubl-lcsa-pricetrap: Code, schema validation, and EXIOBASE 3.11.2 simulation benchmark for 'Higher Price, Worse Score: A Price Trap in Spend-Based Sustainability Assessment of Suppliers'",
        "version": "1.24.0",
        # No publication_date: Zenodo's GitHub integration then dates each version by its GitHub release
        "creators": zenodo_meta["creators"],
        "license": "MIT",
        # Zenodo's GitHub integration reads these on every release; it adds the release-tag link itself
        "related_identifiers": [
            {
                "identifier": "10.5281/zenodo.24575849",
                "relation": "isSupplementedBy",
                "resource_type": "dataset",
                "scheme": "doi",
            },
            {
                "identifier": "https://github.com/jgp-founder/ubl-lcsa-pricetrap",
                "relation": "isSupplementTo",
                "resource_type": "software",
                "scheme": "url",
            },
        ],
        "keywords": datapackage["keywords"] + ["EXIOBASE 3", "SMAA"],
        "description": (
            "End-to-end reproducibility code, SymPy symbolic proofs, OpenPeppol BIS Billing 3.0.22 Saxon-HE validation harness, ubl_lcsa_cli.py diagnostic tool, EXIOBASE v3.11.2 9,800-sector SMAA simulation scripts, and publication figure builders ('ubl-lcsa-pricetrap'). Version 1.24.0 adds three tests to src/run_decision_cost.py (added rows in data/sim_decision_cost.csv): upstream impacts that rise with a bidder's price, orders with lines of very unequal size, and the three ways of filling gaps with pay-linked profiles. src/run_brazil_fill_check.py now also takes the right choice from the undocumented workers only (added rows in data/observed_brazil_fill_check.csv). Other results do not change. Version 1.23.0 adds three tests to src/run_decision_cost.py (added rows in data/sim_decision_cost.csv): the choice without a clear lead by cost weight, an unknown error shared by all of a bidder's lines, and cradle-to-gate data whose upstream part follows the supplier's price. Other results do not change. Version 1.22.0 adds src/run_decision_cost.py (data/sim_decision_cost.csv): what it costs to take the cheapest bidder when no lead is clear, separate own-operations shares for emissions and working hours, and the main error rates without freight. Supplier labels in the figures are now P1-P5 (S1-S5 in data files and code). Other results do not change. Version 1.21.0 adds src/run_award_limits.py (data/sim_award_limits.csv): who wins under the rule for when to rank, upstream impacts linked to price, orders of 20 to 400 lines, and the main error rates by cost weight and by the size of improvements. The accuracy and social-weight figures are now separate files, and equation and figure numbers follow the revised paper. Other results do not change. Version 1.20.0 adds three tests to src/run_scale_up_limits.py (added rows in data/sim_scale_up_limits.csv): the rule for when to rank with upstream differences added to the standard error, documenting the largest lines instead of random ones, and the three ways of filling gaps under several problems at once. Other results do not change. Version 1.19.0 adds four tests to src/run_scale_up_limits.py (added rows in data/sim_scale_up_limits.csv): upstream impacts that differ between suppliers, own work that is outsourced, an error shared by all of a bidder's lines in the rule for when to rank, and supplier and sector social measures on different scales. It also corrects section and table numbers in script comments. Other results do not change. Version 1.18.0 adds two tests to src/run_scale_up_limits.py (added rows in data/sim_scale_up_limits.csv): wrong choices when suppliers' own operations are only a share of the product's impact, and noisy supplier data when better suppliers tend to be cheaper or dearer. Other results do not change. Version 1.17.0 changes the spending and neutral fills in src/run_fill_comparison.py so that all three ways of filling gaps use the sector averages of the same lines (changed rows, for orders of different products, in data/sim_fill_comparison.csv), and adds a test of bidders that choose to send no data to src/run_scale_up_limits.py (added rows in data/sim_scale_up_limits.csv). Section, table and figure numbers in the scripts follow the revised Online Resource 1. Other results do not change. Version 1.16.0 adds src/run_scale_up_limits.py, which tests the limits of scaling up a supplier's own documented lines (data/sim_scale_up_limits.csv): wrong sector averages, noisy data, a rule for when to rank, data on own operations only, and a silent bidder among random supplier profiles, with a worked example (data/worked_example_scale_up.csv). It also repeats the Brazilian gap-filling test with a reference value that a buyer would know (added rows in data/observed_brazil_fill_check.csv). Earlier results do not change. Version 1.15.0 corrects the rule for scaling up partial supplier data: documented impacts are compared with the sector-average impacts of the same lines, with a symbolic proof and 20,000 random checks (src/prove_propositions.py). It adds orders of different products and bidders that send no data to src/run_fill_comparison.py (data/sim_fill_comparison.csv), adds src/run_brazil_fill_check.py, which tests three ways of filling gaps on cost and pay in Brazilian outsourcing records (data/observed_brazil_fill_check.csv, summary results only), updates the study title and corrects a symbol on an axis of Fig. 1a. Earlier numerical results do not change. Version 1.14.0 recomputes every row of the comparison of three ways of filling gaps over all weight draws (src/run_fill_comparison.py, data/sim_fill_comparison.csv); before, some rows used only the draws in which the cheapest supplier was not truly best. It also renames two supplier profiles in printed labels. Other results do not change. Version 1.13.0 adds src/run_normalisation_check.py, which repeats the main data levels under four ways of scaling scores (data/sim_normalisation.csv), and makes the Fig. 1 image shorter. Earlier results do not change. Version 1.12.0 adds src/run_fill_comparison.py, which compares three ways of filling gaps in supplier data: from spending, with a neutral score, or by scaling up each supplier's own covered lines (data/sim_fill_comparison.csv); mean regret in src/run_threshold_margin.py, src/run_two_score_check.py and src/run_pay_profiles.py; and Tiers 0 and 0.5 in src/run_pay_profiles.py. Earlier results do not change. Version 1.11.0 added src/run_split_coverage.py, wrong choices when emissions and social data cover different shares of spend (data/sim_split_coverage.csv), with a symbolic proof of the general condition; errors in the spend-based scores that fill the gaps, in src/run_threshold_margin.py and src/run_two_score_check.py; and, in src/run_claim_limits.py, other ways of scaling scores and of combining the 23 social indicators of the hydrogen case. Earlier results do not change. Version 1.10.0 adds src/run_claim_limits.py, which tests the limits of the headline results (data/sim_claim_limits.csv): cost weight, number of bidders, worker-focused buyers, covered lines that are not typical of the rest, and unknown improvements; loads the Saxon library only where it is used; and corrects the title of the study in the dataset files. Earlier results do not change. Version 1.9.0 adds src/run_pay_profiles.py, supplier profiles whose social changes come from pay (data/sim_pay_profiles.csv); src/run_brazil_coverage_check.py, which scores Brazilian outsourcing contractors on recorded cost and pay (summary results only); src/run_two_score_check.py, coverage thresholds for comparisons on two scores; and src/run_coverage_guide.py, thresholds by number of bidders and a worked three-bid example; adds a neutral social score to the backfire, threshold-range and margin checks; and simplifies Fig. 1b. Version 1.8.1 adds src/run_backfire_check.py, which separates the social-weighting backfire from hourly billing and missing footprints (data/sim_backfire_check.csv), and src/run_threshold_margin.py, the margin needed above the coverage threshold when supplier data are noisy (data/sim_threshold_margin.csv); adds a proportional mark-up benchmark to the Brazil pay check; and shows the joint share of the improved suppliers in Fig. 1b; earlier results do not change. Version 1.8.0 adds src/run_price_scenarios.py and src/run_tier3_noise.py, which test other price patterns and noisier supplier data; src/run_coal_check.py, a check of US coal deliveries against mine records (data/coal_mine_deliveries.csv); and src/run_brazil_pay_check.py, a check of pay and cost in Brazilian federal outsourcing records (summary results only); earlier results do not change. Version 1.7.3 adds src/run_threshold_range.py, the range of the coverage threshold over scaled supplier profiles (data/sim_threshold_range.csv), and src/run_txdot_check.py, a check of Texas highway bids against wage-violation and injury records (aggregate results only), and renames the figure script to src/generate_figures.py; earlier results do not change. Version 1.7.2 adds src/run_unequal_coverage.py, which repeats the Tier 3 simulation when item-detail coverage differs between bidders (data/sim_unequal_coverage.csv), and rewords some figure labels; earlier results do not change. Version 1.7.1 adds src/run_seed_check.py, which repeats the main simulation under ten seeds (data/sim_seed_check.csv); earlier results do not change. Version 1.7.0 updates the title to the revised manuscript and documents which figure file is which figure; no results change. Version 1.6.1 relabels the region groups in the Fig. 1b legend and computes the hydrogen country-factor check from unrounded inputs, which changes some of its shares in the second decimal. Version 1.6.0 adds scope checks (src/run_scope_checks.py): suppliers in different countries, the hydrogen case with country factors, random supplier profiles with a controlled price-performance correlation, and the supplier social estimator scored against the sector-indicator construction. Version 1.5.1 only widened the right axis of Fig. 2a. Version 1.5.0 moved the analysis from the EXIOBASE 2024 to the 2023 tables, on the EXIOBASE team's advice, and leaves one cell with no recorded working hours out of the cross-regional check."
        ),
    }
    ZENODO_SW_META.write_text(json.dumps(sw_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # The software archive (like the public GitHub repository it mirrors) must contain STRICTLY what is needed to
    # reproduce the results: code, inputs, schemas, reference outputs, licence, and run/citation instructions.
    # Anything else (manuscript drafts, submission/governance files, exploratory scripts, regenerated dataset-record
    # metadata) fails this allowlist and stops the build.
    # A copy unpacked from the Zenodo archive has no git metadata; the software archive is a maintainer step, so skip it.
    try:
        git_files = subprocess.check_output(
            ["git", "ls-files"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).splitlines()
    except (OSError, subprocess.CalledProcessError):
        print(
            f"Frictionless datapackage.json ({len(resources)} resources) & dataset ZIP verified:\n"
            f"  Dataset ZIP : {OUT_ZIP.name} ({OUT_ZIP.stat().st_size:,} bytes)\n"
            "  Software ZIP: skipped (not a git checkout)"
        )
        return
    sw_paths = sorted(set(git_files) | {".zenodo.json"})
    allowed_root_files = {
        "run_all.py", "requirements.txt", "README.md", "LICENSE", "CITATION.cff",
        "DATASET_README.md",  # read by this script to build the dataset ZIP, so a fresh clone needs it
        ".zenodo.json", ".gitignore", ".gitattributes",
    }
    allowed_dirs = ("src/", "data/", "schemas/", "figures/")
    forbidden_paths = {
        "src/build_docx.py",
        "src/build_supporting_information.py",
        "src/omml.py",
        "src/package_submission_files.py",
        "VENUE_SPEC.md",
        "TEAM_CHARTER.md",
    }
    # EXIOBASE licence: no original or derived coefficients or data points may be redistributed.
    redistributed = [
        rel for rel in sw_paths
        if rel.startswith(("data/exiobase_", "figures/fig1_"))
    ]
    assert not redistributed, f"EXIOBASE-derived files must not be tracked: {redistributed}"
    for rel in sw_paths:
        assert rel in allowed_root_files or rel.startswith(allowed_dirs), f"Not needed for reproduction: {rel}"
        assert (
            not rel.startswith("paper/")
            and "JIE_submission_guidelines" not in rel
            and rel not in forbidden_paths
        ), f"Forbidden path: {rel}"

    with zipfile.ZipFile(OUT_SW_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as szf:
        for rel in sw_paths:
            fp = ROOT / rel
            if not fp.is_file():
                continue
            zi = zipfile.ZipInfo(rel.replace("\\", "/"), date_time=DETERMINISTIC_ZIP_DT)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            szf.writestr(zi, fp.read_bytes())

    with zipfile.ZipFile(OUT_SW_ZIP, "r") as szf:
        assert szf.testzip() is None
        assert not any(
            n.startswith("paper/")
            or n in forbidden_paths
            or "JIE_submission_guidelines" in n
            for n in szf.namelist()
        )

    print(
        f"Frictionless datapackage.json ({len(resources)} resources) & both Zenodo ZIPs verified:\n"
        f"  1. Dataset ZIP : {OUT_ZIP.name} ({OUT_ZIP.stat().st_size:,} bytes)\n"
        f"  2. Software ZIP: {OUT_SW_ZIP.name} ({OUT_SW_ZIP.stat().st_size:,} bytes)"
    )


if __name__ == "__main__":
    main()
