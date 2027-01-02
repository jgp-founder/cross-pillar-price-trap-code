<h1 align="center">Higher Price, Worse Score</h1>

<p align="center">
  <b>Code, data and outputs for a study of what goes wrong when suppliers are compared on emissions and social risk estimated from the money spent.</b>
</p>

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.24648167"><img alt="DOI" src="https://zenodo.org/badge/DOI/10.5281/zenodo.24648167.svg"></a>
  <a href="https://github.com/jgp-founder/ubl-lcsa-pricetrap/releases"><img alt="Latest release" src="https://img.shields.io/github/v/release/jgp-founder/ubl-lcsa-pricetrap"></a>
  <img alt="Python 3.15" src="https://img.shields.io/badge/python-3.15-blue">
  <a href="LICENSE"><img alt="Licence: MIT" src="https://img.shields.io/badge/licence-MIT-blue"></a>
</p>

<p align="center">
  <a href="#main-results">Results</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#check-your-own-invoices">Check invoices</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#find-a-table-or-figure">Find a table</a> ·
  <a href="#inputs-you-supply">Inputs you supply</a> ·
  <a href="#limits">Limits</a> ·
  <a href="#how-to-cite">Cite</a>
</p>

---

This repository accompanies the manuscript *Higher Price, Worse Score: A Price Trap in Spend-Based Sustainability Assessment of Suppliers*.

A common shortcut in life cycle sustainability assessment (LCSA) multiplies the money spent by a sector average of emissions or social risk. Suppose two suppliers in one sector sell the same product, one for EUR 100 and the other for EUR 120. The second has 30% lower emissions and 30% fewer working hours at risk of low pay. Both prices are multiplied by the same sector factors, so the better supplier looks 20% worse on both scores, as well as dearer. No choice of weights can rescue it. The study calls this the **price trap**, and asks when partial supplier data repair it.

## Main results

**Spending alone picks the wrong supplier whenever the cheapest is not truly the best.** With five assumed supplier profiles, that was 92% of the possible weightings of environment, cost and social risk. The rate falls in other settings:

| Setting | Wrong choice from spending alone |
|---|---:|
| Main profiles, where better suppliers charge more | 92% |
| Social changes and prices both follow pay | 83% |
| Price premiums unrelated to performance | 68% |
| Suppliers' own operations are 20% of the product's impact | 61% |
| Main profiles, cost weight of 0.7 to 0.8 | 34% |

**When only part of an order is documented, how the gaps are filled matters.** Wrong choices when every bidder documents half of its lines:

| Test | Gaps filled from spending | Neutral score | Bidder's own lines scaled up |
|---|---:|---:|---:|
| Main profiles, accurate data (4% noise) | 50.5% | 28.4% | **17.0%** |
| Profiles that follow pay, accurate data (4% noise) | 62.9% | 34.2% | **22.9%** |
| Main profiles, noisy data (20% noise) | 67.4% | 53.5% | 48.4% |

- **Real pay records point the same way.** Among Brazilian contractors with a random quarter of workers documented, scaling up was wrong in 10%–13% of weightings, a neutral score in 17%–25% and spending in 22%–35%. This test covers cost and pay only, not emissions.
- **Scaling up has limits.** It loses its lead when data are noisy, lines are few or hand-picked, or upstream impacts differ between bidders.
- **Emissions data alone can backfire.** If the social score still comes from spending, a higher social weight can count against the suppliers with fewer hours at risk of low pay:

![Share of simulated agri-food tenders won by the better suppliers as the social weight rises. With supplier emissions data but social scores from spending, their joint share falls from about 98% at a weight of 0.4 to 12% at 0.6.](figures/fig2_social_backfire.png)

*Figure 1 of the paper. P5 is the supplier that is better on both scores; P3 to P5 are the three improved suppliers. Tier 2 here means supplier footprints with social scores from spending.*

## Quick start

Tested with Python 3.15 on Windows.

```powershell
git clone https://github.com/jgp-founder/ubl-lcsa-pricetrap.git
cd ubl-lcsa-pricetrap
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

On macOS or Linux, use `.venv/bin/python` instead.

**Short check, no large download.** Each of these took under a minute on the test machine:

```powershell
.venv\Scripts\python src/prove_propositions.py      # symbolic proofs of the paper's propositions
.venv\Scripts\python src/run_coverage_guide.py      # coverage needed, and a worked three-bid example
.venv\Scripts\python src/run_coal_check.py          # observed US coal deliveries
```

**Full run.**

```powershell
.venv\Scripts\python run_all.py
```

The first full run downloads parts of the EXIOBASE 2023 tables from Zenodo and solves a 9,800 × 9,800 system, which needs several GB of memory. Read the [EXIOBASE terms](#data-and-licences) first. Random seeds are fixed, and the stored results in `data/` are there to compare with your run.

## Check your own invoices

`src/ubl_lcsa_cli.py` reads electronic invoices in the UBL 2.1 format and reports how much of the spending carries the quantities, supplier footprints and working hours that a comparison needs. Give it a file or a folder:

```powershell
.venv\Scripts\python src/ubl_lcsa_cli.py data/sample_tier3_lcsa_ubl21_invoice.xml --json-out audit_report.json
```

| Option | Meaning |
|---|---|
| `--alpha`, `--beta`, `--pi` | Emission cut, social-risk cut and price premium of the supplier being checked, relative to the sector average |
| `--w-e`, `--w-s` | Your weights on environment and social risk; cost gets the rest |
| `--bid=ALPHA,BETA,PI` | One rival bid (repeatable). Without it, the result covers only the comparison with a sector-average supplier |

## How it works

```mermaid
flowchart LR
    A["EXIOBASE 2023<br/>sector factors"] --> B["Simulated tenders<br/>five suppliers,<br/>true impacts known"]
    B --> C["Scores at five data levels<br/>gross total, classified total,<br/>item amounts, footprints,<br/>item details"]
    C --> D["Three gap fills<br/>spending, neutral,<br/>scaling up"]
    D --> E["Share of wrong choices<br/>and size of the loss"]
    P["Symbolic proofs"] --> E
    F["Observed records<br/>Brazil, Texas, US coal"] --> G["How price relates<br/>to pay and injuries"]
    G --> E
    H["Invoice and procurement<br/>standards"] --> I["Which data invoices<br/>can carry today"]
```

| Folder or file | Contents |
|---|---|
| `run_all.py` | Runs every step that needs no hand-downloaded file |
| `src/` | Proofs, simulations, observed-data checks, invoice validation and figures |
| `data/` | Inputs and all stored results, ready to compare with a rerun |
| `schemas/` | Official UBL 2.1 and Peppol files, and the validation rules written for this study |
| `figures/` | Figures as PDF and 600 dpi PNG |

Each script opens with a description of its method, inputs and outputs. Suppliers are **P1 to P5 in the paper and figures, and S1 to S5 in the data files and code**, in the same order.

## Find a table or figure

Tables S1 to S25 are in the supplement (Online Resource 1). Scripts are in `src/` and outputs in `data/`. Tables 1, S1, S2 and S4 were written by hand.

### Main paper

| Result | Script | Output |
|---|---|---|
| Propositions 1 to 4 | `prove_propositions.py` | `symbolic_proofs_verified.json` |
| **Table 2**, main columns | `run_lcsa_smaa_simulation.py` | `sim_tier_smaa_acceptability.csv` |
| Table 2, pay-linked column | `run_pay_profiles.py` | `sim_pay_profiles.csv` |
| **Table 3** | `run_fill_comparison.py`, `run_scale_up_limits.py`, `run_decision_cost.py`, `run_threshold_margin.py` | `sim_fill_comparison.csv`, `sim_scale_up_limits.csv`, `sim_decision_cost.csv`, `sim_threshold_margin.csv` |
| **Fig. 1** | `run_lcsa_smaa_simulation.py`, `generate_figures.py` | `sim_tier2_social_backfire_curve.csv`, `figures/fig2_social_backfire.*` |

<details>
<summary><b>Supplement: Tables S3 to S25 and Figs. S1 to S4</b></summary>

| Result | Script | Output |
|---|---|---|
| Table S3, worked example | `run_scale_up_limits.py` | `worked_example_scale_up.csv` |
| Table S5, parameters | `run_lcsa_smaa_simulation.py` | (set in the script) |
| Table S6 | `run_pay_profiles.py` | `sim_pay_profiles.csv` |
| Table S7 | `run_lcsa_smaa_simulation.py` | `sim_tier_smaa_acceptability.csv` |
| Table S8 | `run_backfire_check.py` | `sim_backfire_check.csv` |
| Table S9 | `run_scope_checks.py` | `sim_random_profiles.csv` |
| Table S10 | `run_award_limits.py`, `run_decision_cost.py` | `sim_award_limits.csv`, `sim_decision_cost.csv` |
| Table S11 | `run_normalisation_check.py` | `sim_normalisation.csv` |
| Table S12 | `run_brazil_pay_check.py` | `observed_brazil_pay_check.csv` |
| Table S13 | `run_brazil_coverage_check.py` | `observed_brazil_coverage_check.csv` |
| Table S14 | `run_txdot_check.py`, `run_coal_check.py` | `observed_txdot_check.csv`, `observed_coal_check.csv` |
| Table S15 | `run_fill_comparison.py` | `sim_fill_comparison.csv` |
| Table S16 | `run_fill_comparison.py`, `run_scale_up_limits.py` | `sim_fill_comparison.csv`, `sim_scale_up_limits.csv` |
| Table S17 | `run_scale_up_limits.py`, `run_award_limits.py` (halved improvements) | `sim_scale_up_limits.csv`, `sim_award_limits.csv` |
| Table S18 | `run_decision_cost.py` | `sim_decision_cost.csv` |
| Table S19 | `run_scale_up_limits.py` | `sim_scale_up_limits.csv` |
| Table S20 | `run_fill_comparison.py`, `run_scale_up_limits.py` | `sim_fill_comparison.csv`, `sim_scale_up_limits.csv` |
| Table S21 | `run_brazil_fill_check.py` | `observed_brazil_fill_check.csv` |
| Table S22 | `run_threshold_range.py`, `run_pay_profiles.py` | `sim_threshold_range.csv`, `sim_pay_profiles.csv` |
| Table S23 | `run_threshold_margin.py` | `sim_threshold_margin.csv` |
| Table S24 | `run_review_robustness.py`, `run_strengthening_upgrades.py` | `sim_tier3_misreporting_extended.csv`, `sim_tier3_misreporting_sweep.csv` |
| Table S25 | `run_published_empirical_cases.py` | `published_empirical_cases_table.csv` |
| Fig. S1 | `generate_figures.py` | `figures/fig3_ternary_smaa_simplex.*` |
| Fig. S2 | `generate_figures.py` | `figures/fig5_classifier_accuracy.*` |
| Fig. S3 | `generate_figures.py` | `figures/fig4_completeness_surface_and_regions.*` |
| Fig. S4 | `generate_figures.py` | `figures/fig1_*`, built on your machine only (EXIOBASE terms) |
| Units in invoices and tenders (Section S15) | `classify_rec20_units.py`, `audit_ocds_procurement_units.py` | `unece_rec20_summary.json`, `ocds_empirical_unit_summary.json` |
| Invoice validation (Section S16) | `validate_schematron.py`, `validate_peppol_bis.py` | `schematron_validation_report.json`, `peppol_bis_validation_report.json` |

Checks reported only in the supplement's text name their own data file there.

</details>

## Inputs you supply

`run_all.py` does not need these files. They are only for rebuilding the observed-data checks, whose stored results are already in `data/`. The exact file names and links are at the top of each script. The Brazilian checks and the coal rebuild also need `python-calamine` (`pip install python-calamine`). Run the commands with the Python environment set up above.

| Check | Files to download | Command |
|---|---|---|
| Brazilian contractors (Tables S12, S13, S21) | Outsourced-worker lists of the federal government, from [CGU](https://www.gov.br/cgu/pt-br/acesso-a-informacao/dados-abertos/arquivos/terceirizados) | `python src/run_brazil_pay_check.py <folder>`, and the same for `run_brazil_coverage_check.py` and `run_brazil_fill_check.py` |
| Texas highway bids (Table S14) | Federal injury and wage-violation files (OSHA and Department of Labor) | `python src/run_txdot_check.py <folder>` |
| US coal deliveries (Table S14) | Raw files of three US agencies (EIA, MSHA and EPA) | `python src/run_coal_check.py <folder>` |

> [!WARNING]
> The raw Brazilian files contain workers' names and tax numbers. The scripts drop both when reading and write only summary results. Do not publish the raw files or any extract of their rows.

## Limits

- **The supplier profiles are assumptions.** The simulations show what follows from them, not how often real buyers choose wrongly.
- **No real emissions data tested the results.** The observed checks cover cost, pay and injuries, and no invoice was matched to supplier records.
- **The social indicator is a risk proxy:** working hours at risk of low pay in suppliers' own operations. It mostly follows total hours.
- **The price trap applies when suppliers share one sector factor.**
- **Upstream impacts matter.** When suppliers' own operations are a small share of the impact, data on those operations alone mostly confirm the cheapest bidder.

## Data and licences

- **Code and the author's own outputs:** [MIT licence](LICENSE).
- **Dataset:** the results are also published as a separate dataset under CC BY 4.0, [10.5281/zenodo.24575849](https://doi.org/10.5281/zenodo.24575849).
- **EXIOBASE 3.11.2** ([Wood et al., 2026](https://doi.org/10.5281/zenodo.23039074)) has its own licence, based on CC BY-NC-SA 4.0 (`data/EXIOBASE_v3_11_2_LICENSE.txt`). The MIT licence gives no rights to it. Its coefficients and data points are not included here: `run_all.py` rebuilds `data/exiobase_2023_*` and `figures/fig1_*` on your machine from your own download. Check that your use is permitted, and do not republish those files.
- **Official schemas and public records** (OASIS, OpenPeppol, Texas Department of Transportation, US federal agencies, open contracting data) remain subject to their owners' terms.

## How to cite

Pardiñas, J. G. (2027). *ubl-lcsa-pricetrap: Code, schema validation, and EXIOBASE 3.11.2 simulation benchmark for "Higher Price, Worse Score: A Price Trap in Spend-Based Sustainability Assessment of Suppliers"* (Version 1.24.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24648167

This DOI covers all versions. Each version's own DOI is on its Zenodo page, and the changes are in the [release notes](https://github.com/jgp-founder/ubl-lcsa-pricetrap/releases). GitHub's "Cite this repository" button gives the citation in APA and BibTeX.

## Author

John Goyena Pardiñas, independent researcher, Philippines · ORCID [0009-0004-1092-671X](https://orcid.org/0009-0004-1092-671X)
