# Peppol / UN/ECE Rec 20–21 LCSA Unit Concordance, 30,323-Item OCDS Procurement Audit, and Validated UBL 2.1 Benchmark Dataset (`v1.2.2`)

**Author:** John Goyena Pardiñas (ORCID: https://orcid.org/0009-0004-1092-671X)  
**Affiliation:** Independent Researcher, Daraga, Albay, Philippines  
**License:** Creative Commons Attribution 4.0 International (`CC-BY-4.0`) for data tables and documentation; `MIT` for ISO Schematron rules and XML templates  
**Dataset DOI (all versions):** https://doi.org/10.5281/zenodo.24575849 · version 1.0.0: https://doi.org/10.5281/zenodo.24575850  
**Companion Software Repository & DOI:** https://github.com/jgp-founder/cross-pillar-price-trap-code · https://doi.org/10.5281/zenodo.24648167  
**Descriptor:** `datapackage.json` (Frictionless Data Package v1.0 with SHA-256 checksums, byte sizes, row counts, and column schemas)

## Overview

This standalone dataset accompanies the study *"Higher Price, Worse Score: A Price Trap in Spend-Based Sustainability Assessment of Suppliers"*. It provides reusable reference tables and validation artefacts for researchers, e-invoicing authorities, ERP developers, and sustainable-procurement practitioners implementing physical environmental LCA (E-LCA), Life Cycle Costing (LCC), and Social LCA (S-LCA) on OASIS UBL 2.1 / Peppol electronic-invoicing networks.

## Included Resources

1. **`data/unece_rec20_lcsa_concordance.csv` (`2,162` rows) & `data/unece_rec20_summary.json`**
   - Complete classification of all `2,162` unit-of-measure codes in OpenPeppol BIS Billing 3.0 / PINT (`UNECERec20-11e.xml`: `1,755` UN/ECE Recommendation 20 codes + `407` `X`-prefixed Recommendation 21 packaging codes) into eight mutually exclusive LCSA usability classes:
     - Extensive physical units usable for E-LCA (`199` codes, `9.20%`): `PHYSICAL_MASS` (`67`), `PHYSICAL_VOLUME` (`56`), `PHYSICAL_EXTENT_TRANSPORT` (`42`), and `PHYSICAL_ENERGY` (`34`).
     - Human working-time units usable for activity-based S-LCA (`6` codes, `0.28%`): `LABOR_TIME_DURATION` (`HUR`, `LH`, `OT`, `E49`, `E58`, `M36`).
     - Syntactically valid units unusable for physical E-LCA or working-time S-LCA (`1,957` codes, `90.52%`): `SYNTACTIC_COUNT_PACKAGING_TRAP` (`538`), `NON_LABOUR_TIME_DURATION` (`33`), and `INTENSIVE_RATE_OR_TECHNICAL` (`1,386`).
2. **`data/ocds_empirical_unit_breakdown.csv` (`96` jurisdiction × unit aggregates covering `30,323` line items) & `data/ocds_empirical_unit_summary.json`**
   - Empirical unit-of-measure audit across `30,323` 2025–2026 public-procurement line items from the Open Contracting Partnership Data Registry:
     - `DE_BMI_2026` — Germany Federal Ministry of the Interior eForms (`1,366` items; `77.01%` unusable by item count, `84.95%` by spend).
     - `TH_BMA_2026` — Bangkok Metropolitan Administration, Thailand (`6,248` items; `99.63%` unusable by item count, `99.97%` by spend).
     - `US_PDX_2025_2026` — City of Portland, Oregon, United States (`22,709` items; `100.00%` unusable by item count and spend).
   - Includes SHA-256 digests of the upstream `.jsonl.gz` registry archives.
3. **`data/published_empirical_cases_table.csv` (`32` rows), `data/published_empirical_cases_summary.json`, & `data/empirical_case_invoices/*.xml` (`6` OASIS UBL 2.1 XML invoices)**
   - Count-trap (`LO`) and Tier 3 (`AdditionalItemProperty` / `BG-32`) invoices and SMAA tables for one published three-pillar LCSA case: European electrolytic hydrogen (`1,000 kg H2` at `30 bar`; Germany, Austria, Spain; Wulf et al., 2022; Kuckshinrichs et al., 2017). Climate change per site is taken from Wulf et al. (2021, https://doi.org/10.3390/su13137009), because the 2022 chapter prints one value (29.8 kg CO2 eq) for all three sites.
   - The Tier 3 invoices carry the published, precomputed results; the three-criterion comparison does not reproduce the chapter's own rankings.
   - Version 1.2.2 updates the title of the accompanying study in the documentation; no data file changed. Version 1.2.1 adds ISO Schematron assertion `LCSA-R1b` checking `LCSA_PCF_KGCO2E` unit syntax when present. Version 1.2.0 applies the Wulf et al. (2021) climate-change correction to the Austrian and Spanish Tier 3 invoices and the result files; the summary JSON keeps the results for the values as printed. Version 1.1.0 removes the cocoa case of earlier versions, which used an eco-efficiency ratio as if it were a carbon footprint and placed other quantities in wage-ratio and working-hour fields. Do not use the earlier versions of those files.
4. **`schemas/peppol_lcsa_tier3_rules.sch`, `data/sample_tier3_lcsa_ubl21_invoice.xml`, & `data/peppol_bis_validation_report.json`**
   - Executable ISO Schematron validation profile (`LCSA-R0` to `LCSA-R4b`), two-line Peppol BIS Billing 3.0.22-compliant sample UBL 2.1 XML invoice (`0` fatal errors, `0` warnings under SchXslt2 v1.11.4 + Saxon-HE), and controlled validation report across `CEN-EN16931-UBL.sch` and `PEPPOL-EN16931-UBL.sch` (OpenPeppol RFC `PEPPOL-27145`; CEN EN 16931 Issue `#558`).

## Verification

Run `python src/build_zenodo_dataset_package.py` in the companion code repository (`cross-pillar-price-trap-code`) to regenerate `datapackage.json`, verify all SHA-256 checksums and row counts, and build the standalone upload archive `dist/peppol-lcsa-units-and-procurement-dataset-v1.2.2.zip`.
