"""Master one-command reproducibility script for Study 3 ('ubl-lcsa-pricetrap').

Reproduces end-to-end (run from any location; all paths are relative to this file):
  0. Fetch EXIOBASE 3.11.2 (2023 PxP) if the raw extract is absent (network required, large download)
  1. Symbolic verification of Propositions 1-4 & Corollary 1 (SymPy)
  2. Audit & classification of 2,162 OpenPeppol UN/ECE Rec 20/21 unit codes
  3. OASIS UBL 2.1 XMLSchema validation & 5-Tier XPath audit
  4. Executable Schematron profile build + verification (sample passes, 6 mutations rejected),
     plus official Peppol BIS Billing 3.0.22 (CEN EN 16931 + PEPPOL) validation of the LCSA encodings
  5. 2023 EXIOBASE v3.11.2 9,800-sector multi-pillar LCSA table construction
  6. Seed-locked Monte Carlo LCSA + SMAA simulation and the sensitivity grid
  6b. Scope checks: suppliers in different countries, random supplier profiles, social estimator
  6c. Seed-to-seed spread of the main-run wrong-choice rates (ten seeds)
  6d. Unequal item-detail coverage between bidders
  6e. Range of the coverage threshold over scaled supplier profiles
  6f. Tier 1 errors under other price patterns; Tier 3 choices under noisier supplier data
  6g. Backfire without hourly billing or missing footprints; margin needed above the coverage threshold;
      different coverage of emissions and social data
  6h. Coverage threshold by number of bidders and the worked three-bid example
  6i. Supplier profiles whose social changes come from pay; comparisons on two scores only; three ways of filling gaps
      and who wins under the award rule;
      Table 2 under other ways of scaling scores
  6j. Observed coal-delivery check, from the prepared table (raw-file rebuild: see src/run_coal_check.py)
  7. Publication figures (PDF + 600-DPI PNG)
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "exiobase_2023_pxp" / "x.txt"
CORE_SCRIPTS = [
    "src/prove_propositions.py",
    "src/classify_rec20_units.py",
    "src/audit_ocds_procurement_units.py",
    "src/ubl_schema_audit_and_parser.py",
    "src/validate_schematron.py",
    "src/validate_peppol_bis.py",
    "src/ubl_lcsa_cli.py",
    "src/build_exiobase_2023_lcsa_table.py",
    "src/compute_exiobase_leontief_theta1.py",
    "src/run_lcsa_smaa_simulation.py",
    "src/run_sensitivity.py",
    "src/run_published_empirical_cases.py",
    "src/run_strengthening_upgrades.py",
    "src/run_review_robustness.py",
    "src/run_input_sensitivity.py",
    "src/run_scope_checks.py",
    "src/run_seed_check.py",
    "src/run_unequal_coverage.py",
    "src/run_threshold_range.py",
    "src/run_price_scenarios.py",
    "src/run_tier3_noise.py",
    "src/run_backfire_check.py",
    "src/run_threshold_margin.py",
    "src/run_split_coverage.py",
    "src/run_coverage_guide.py",
    "src/run_pay_profiles.py",
    "src/run_two_score_check.py",
    "src/run_claim_limits.py",
    "src/run_fill_comparison.py",
    "src/run_scale_up_limits.py",
    "src/run_award_limits.py",
    "src/run_decision_cost.py",
    "src/run_normalisation_check.py",
    "src/run_coal_check.py",
    "src/build_zenodo_dataset_package.py",
    "src/generate_figures.py",
]


def main() -> None:
    scripts = list(CORE_SCRIPTS)
    if not RAW.exists():
        scripts.insert(0, "src/fetch_exiobase_multipliers.py")
    for rel in scripts:
        print(f"\n>>> Running {rel} ...")
        subprocess.run([sys.executable, str(ROOT / rel)], check=True, cwd=ROOT)
    print("\nAll public Study 3 checks, data tables, and figures verified!")


if __name__ == "__main__":
    main()
