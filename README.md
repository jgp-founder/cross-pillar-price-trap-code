# ubl-lcsa-pricetrap

Replication code for *Higher Price, Worse Score: A Price Trap in Spend-Based Sustainability Assessment of Suppliers*.

**Author:** John Goyena Pardiñas, Independent Researcher, Daraga, Albay, Philippines

- **Software Repository & DOI:** `https://github.com/jgp-founder/ubl-lcsa-pricetrap` · `https://doi.org/10.5281/zenodo.24648167` (all versions; current version 1.24.0)
- **Standalone Dataset DOI (CC-BY-4.0):** `https://doi.org/10.5281/zenodo.24575849` (all versions; current version 1.2.2)

## Reproduce End-to-End

```powershell
python -m venv .venv; .\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python run_all.py
```

`run_all.py` is path-independent. It downloads EXIOBASE only if `data/exiobase_2023_pxp/` is missing (large; git-ignored); a fresh clone also streams the EXIOBASE `Z.txt` matrix and solves a dense 9,800 x 9,800 system, which needs several GB of memory. It then runs:
1. Symbolic proofs of Propositions 1–4 (including the several-supplier threshold, Proposition 3(b), and scaling up a supplier's own lines, Proposition 4), Lemma 1, Corollary 1, $K$-indicator rank-1 collapse, PROMETHEE II entering-flow collapse, and Leontief / physical-anchor hybrid upstream invariance (`src/prove_propositions.py`)
2. OpenPeppol `2,162`-code UN/ECE Rec 20/21 semantic classification (`src/classify_rec20_units.py`)
3. Empirical `30,323`-item OCDS public-procurement unit audit across ASEAN (`TH`), EU (`DE`), and `US` (`src/audit_ocds_procurement_units.py`; pass `--refresh` to re-stream live `.jsonl.gz` archives from `data.open-contracting.org`). Only items that publish a unit are counted, and an item counts each time it appears in a tender, award or contract.
4. OASIS `UBL 2.1` XSD validation, ISO Schematron `LCSA-R0..R4b` verification (`src/validate_schematron.py`), official OpenPeppol BIS Billing `3.0.22` (`CEN-EN16931-UBL` + `PEPPOL-EN16931-UBL`) Saxon-HE validation (`src/validate_peppol_bis.py`), and the reusable CLI diagnostic self-test (`src/ubl_lcsa_cli.py`)
5. 2023 EXIOBASE v3.11.2 `9,800`-sector multi-pillar LCSA table (`src/build_exiobase_2023_lcsa_table.py`) and exact `9,800 x 9,800` Leontief $(\mathbf{I}-\mathbf{A})^{-1}$ direct tier-1 shares $\theta_1$ (`src/compute_exiobase_leontief_theta1.py`), seed-locked (`20261126`) SMAA simulation, multi-indicator ($K=5$) + parameter sensitivity suites (`src/run_sensitivity.py`), one published three-pillar LCSA case encoded as Peppol-valid UBL 2.1 invoices (`src/run_published_empirical_cases.py`), non-compensatory PROMETHEE II outranking + hybrid upstream $\theta_1$ + Tier 3 misreporting tolerance checks (`src/run_strengthening_upgrades.py`), review robustness tests: correlated classifier errors, mass over-statement and collusion, reporting error in the published case, and alternative EXIOBASE social factors (`src/run_review_robustness.py`), the several-supplier coverage-threshold check and the sensitivity of results to assumed simulation inputs (`src/run_input_sensitivity.py`), scope checks for suppliers in different countries, random supplier profiles and the supplier social estimator (`src/run_scope_checks.py`), the seed-to-seed spread of the main-run wrong-choice rates (`src/run_seed_check.py`), Tier 3 choices when item-detail coverage differs between bidders (`src/run_unequal_coverage.py`), the range of the coverage threshold over scaled supplier profiles (`src/run_threshold_range.py`), Tier 1 errors under other price patterns (`src/run_price_scenarios.py`), Tier 3 choices under noisier supplier data (`src/run_tier3_noise.py`), the social-weighting backfire without hourly billing or missing footprints (`src/run_backfire_check.py`), the margin needed above the coverage threshold when data are noisy (`src/run_threshold_margin.py`), an observed check of US coal deliveries (`src/run_coal_check.py`), and the standalone Frictionless Data Package (`datapackage.json`, regenerated on each run) + Zenodo Dataset and Software archives in `dist/` (`src/build_zenodo_dataset_package.py`)
   Neutral-score, margin and bidder-number runs for missing supplier data: `src/run_threshold_range.py`, `src/run_threshold_margin.py`, `src/run_split_coverage.py` (different coverage of emissions and social data), `src/run_backfire_check.py` and `src/run_coverage_guide.py`
   Profiles whose social changes come from pay: `src/run_pay_profiles.py`; comparisons on two scores: `src/run_two_score_check.py`; limits of the headline results: `src/run_claim_limits.py`; three ways of filling gaps in supplier data, orders of different products and silent bidders: `src/run_fill_comparison.py`; limits of scaling up a supplier's own lines, including bidders that choose silence, own operations as part of a product's impact, upstream differences, errors shared by a bidder's lines, choice of the largest lines, several problems at once and prices that fall with performance, with a worked example: `src/run_scale_up_limits.py`, `src/run_award_limits.py`; what it costs to wait for a clear lead (also by cost weight and with an error shared by a bidder's lines), separate own-operations shares for the two scores, upstream figures that follow suppliers' spending or that rise with their prices, unequal line sizes, the three fills with pay-linked profiles, and the main rates without freight: `src/run_decision_cost.py`; cost and pay of Brazilian contractors: `src/run_brazil_coverage_check.py` (needs hand-downloaded files, summary output only)
6. Accessible publication Figures 1–4 (`src/generate_figures.py`).

`src/run_txdot_check.py` is not part of `run_all.py`: it compares Texas highway bids (`data/txdot_bid_totals.csv`) with federal wage-violation and injury records that must be downloaded by hand (links in the script) and writes only aggregate results (`data/observed_txdot_check.csv`).

`src/run_coal_check.py` runs from a prepared table (`data/coal_mine_deliveries.csv`), built from public files of the US Energy Information Administration, Mine Safety and Health Administration and Environmental Protection Agency. To rebuild it, pass the folder of raw files (links in the script; needs `python-calamine`).

`src/run_brazil_pay_check.py` is not part of `run_all.py`: it compares pay and cost among suppliers of outsourced labour to Brazilian federal agencies. The raw files must be downloaded by hand (link in the script) and contain workers' names and tax numbers, which the script drops on reading; it writes only summary results (`data/observed_brazil_pay_check.csv`). `src/run_brazil_fill_check.py` uses the same files to test three ways of filling gaps when only some workers are documented, with the right choice taken from all workers or only from the others (`data/observed_brazil_fill_check.csv`, summary results only). Do not publish the raw files.

## Reusable UBL 2.1 / Peppol PINT Diagnostic CLI

Audit any UBL 2.1 XML invoice or directory of invoices for 3-pillar LCSA readiness:

```powershell
.\.venv\Scripts\python src/ubl_lcsa_cli.py data/sample_tier3_lcsa_ubl21_invoice.xml --json-out audit_report.json
```

`--pi`, `--alpha`, `--beta`, `--w-e` and `--w-s` set the premium, improvements and weights of the supplier being checked. Add one `--bid=ALPHA,BETA,PI` per rival bid to apply the several-supplier threshold of Proposition 3(b); without it, the result covers only the comparison with the sector-average reference supplier.

## Repository Layout
- `schemas/` — Official OASIS `UBL 2.1` XSDs, OpenPeppol Rec 20/21 codelist, and generated `peppol_lcsa_tier3_rules.sch` ISO Schematron profile
- `data/` — Empirical OCDS unit breakdown, simulation & sensitivity CSV/JSON outputs, and validation reports
- `src/` — Symbolic proofs, OCDS empirical audit, UBL parser, Schematron builder/tests, reusable `ubl_lcsa_cli.py` diagnostic CLI, 5-tier LCSA + SMAA engine, sensitivity suites, and figure builder
- `figures/` — Vector PDF and 600-DPI PNG figures (`fig1` is built locally; see below)
  File names and manuscript figures: `fig2` = Fig. 1; `fig3` = Fig. S1, `fig5` = Fig. S2, `fig4` = Fig. S3, `fig1` = Fig. S4 (Online Resource 1)
  Supplier labels: P1–P5 in the paper and figures are S1–S5 in the data files and code (same order)

## EXIOBASE data and licence

This work uses the 2023 tables of EXIOBASE 3.11.2 (Wood et al., 2026; `https://doi.org/10.5281/zenodo.23039074`), which has its own licence, a customized derivative of CC BY-NC-SA 4.0 (`data/EXIOBASE_v3_11_2_LICENSE.txt`). The MIT licence of this repository covers the code only and grants no rights to EXIOBASE. EXIOBASE coefficients, multipliers and data points are not redistributed here: `run_all.py` rebuilds `data/exiobase_2023_*` and `fig1` on your machine from your own download. Check that your use is permitted under the EXIOBASE terms before running it, and do not republish those local files.

This repository contains only what is needed to reproduce the results: code, inputs, official schemas, reference outputs to compare against, and licences. `src/build_zenodo_dataset_package.py` checks the software archive against that allowlist and stops if anything else is tracked.
