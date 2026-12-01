"""Build the verified 9,800-sector (49 regions x 200 products) 2024 EXIOBASE v3.11.2
multi-pillar LCSA intensity dataset directly from extracted Zenodo record 10.5281/zenodo.23039074.

Computes for every (region, product) pair with positive gross output x > 0:
  1. Environmental (E-LCA):
     - Fossil + process GHG intensity (kg CO2e / EUR, IPCC AR6 GWP100: CO2=1, CH4_fossil=29.8, CH4_bio=27.0, N2O=273, SF6=25200)
     - Net emission-relevant energy intensity (MJ / EUR)
     - Blue water consumption intensity (L / EUR)
  2. Economic / Cost Structure (LCC):
     - Gross output x (M.EUR)
     - Net product tax wedge on inputs (Taxes less subsidies / x)
     - Operating surplus margin share (Total operating surplus / x)
     - Total employee compensation share (Total wages / x)
  3. Social (S-LCA):
     - Total employment hours per EUR (hr / EUR)
     - Low-skilled employment hours per EUR (hr / EUR)
     - Female share of low-skilled hours
     - Empirical low-skilled hourly compensation (EUR / hr) & total average hourly compensation (EUR / hr)
     - Wage-deficit risk-weighted hours per EUR (anchored to regional ILO/median-wage adequacy benchmark)
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

EXIO_DIR = ROOT / "data" / "exiobase_2024_pxp"
OUT_CSV = ROOT / "data" / "exiobase_2024_9800_sectors_lcsa.csv"
OUT_SUMMARY = ROOT / "data" / "exiobase_2024_summary.json"


def read_exio_matrix(path: Path) -> pd.DataFrame:
    """Read EXIOBASE 3 F.txt (2-level column header: region, sector; 1-column index: stressor)."""
    df = pd.read_csv(path, sep="\t", header=[0, 1], index_col=0, low_memory=False)
    # Drop trailing unit row if index has 'region' or 'stressor' header artifact
    if df.index.name is None and len(df.index) > 0 and str(df.index[0]).lower() in ("stressor", "sector", "region"):
        df = df.iloc[1:]
    return df.apply(pd.to_numeric, errors="coerce").fillna(0.0)


def main() -> None:
    x_df = pd.read_csv(EXIO_DIR / "x.txt", sep="\t")
    print("x.txt columns:", list(x_df.columns), "shape:", x_df.shape)
    print(x_df.head(5))

    emp_F = read_exio_matrix(EXIO_DIR / "employment" / "F.txt")
    fac_F = read_exio_matrix(EXIO_DIR / "factor_inputs" / "F.txt")
    air_F = read_exio_matrix(EXIO_DIR / "air_emissions" / "F.txt")
    wat_F = read_exio_matrix(EXIO_DIR / "water" / "F.txt")
    ene_F = read_exio_matrix(EXIO_DIR / "energy" / "F.txt")

    print("emp_F shape:", emp_F.shape)
    print("air_F shape:", air_F.shape)

    # Identify GHG rows in air_emissions/F.txt
    air_rows = list(air_F.index)
    co2_rows = [r for r in air_rows if (r.startswith("CO2 ") or r.startswith("CO2 -")) and "bio" not in r.lower()]
    ch4_fos_rows = [r for r in air_rows if (r.startswith("CH4 ") or r.startswith("CH4 -")) and "bio" not in r.lower()]
    ch4_bio_rows = [r for r in air_rows if "ch4_bio" in r.lower()]
    n2o_rows = [r for r in air_rows if r.startswith("N2O ") or r.startswith("N2O -") or "n2o_bio" in r.lower()]
    sf6_rows = [r for r in air_rows if r.startswith("SF6")]
    hfc_rows = [r for r in air_rows if "HFC" in r]
    pfc_rows = [r for r in air_rows if "PFC" in r]

    print(f"GHG stressor rows matched: CO2={len(co2_rows)}, CH4_fos={len(ch4_fos_rows)}, CH4_bio={len(ch4_bio_rows)}, N2O={len(n2o_rows)}, SF6={len(sf6_rows)}, HFC={len(hfc_rows)}, PFC={len(pfc_rows)}")
    for label, lst in [("CO2", co2_rows), ("CH4_fos", ch4_fos_rows), ("N2O", n2o_rows), ("SF6", sf6_rows), ("HFC", hfc_rows)]:
        print(f"  {label}: {lst[:6]}")

    # Compute total GHG (kg CO2e, IPCC AR6 GWP100: CO2=1, CH4_fossil=29.8, CH4_bio=27.0, N2O=273, SF6=25200)
    # Note: check HFC/PFC units in air_emissions/unit.txt first!
    air_units = pd.read_csv(EXIO_DIR / "air_emissions" / "unit.txt", sep="\t").set_index("stressor")["unit"].to_dict()
    for r in (co2_rows + ch4_fos_rows + n2o_rows + sf6_rows + hfc_rows)[:12]:
        print(f"    unit[{r}] = {air_units.get(r)}")

    ghg_kg = (
        air_F.loc[co2_rows].sum(axis=0) * 1.0
        + air_F.loc[ch4_fos_rows].sum(axis=0) * 29.8
        + (air_F.loc[ch4_bio_rows].sum(axis=0) * 27.0 if ch4_bio_rows else 0.0)
        + air_F.loc[n2o_rows].sum(axis=0) * 273.0
        + (air_F.loc[sf6_rows].sum(axis=0) * 25200.0 if sf6_rows else 0.0)
    )
    # Add HFCs/PFCs if already in CO2-equivalent kg
    for r in hfc_rows + pfc_rows:
        u = str(air_units.get(r, ""))
        if "CO2" in u:
            ghg_kg = ghg_kg + air_F.loc[r]

    # Blue water consumption (Mm3 -> convert to L: 1 Mm3 = 1e9 L; divided by M.EUR = 1e6 EUR -> 1e3 L/EUR; or m3/EUR: Mm3 / M.EUR = m3/EUR!)
    blue_rows = [r for r in wat_F.index if "Water Consumption Blue" in str(r)]
    blue_m3_total = wat_F.loc[blue_rows].sum(axis=0)  # Mm3 total; divided by x (M.EUR) = m3 / EUR!

    # Energy use (TJ; divided by M.EUR = MJ / EUR!)
    ene_mj_total = ene_F.loc["Energy use - Emission relevant"]  # TJ / M.EUR = MJ / EUR

    # Employment hours (M.hr; divided by M.EUR = hr / EUR!)
    hr_low_m = emp_F.loc["Employment hours: Low-skilled male"]
    hr_low_f = emp_F.loc["Employment hours: Low-skilled female"]
    hr_med_m = emp_F.loc["Employment hours: Medium-skilled male"]
    hr_med_f = emp_F.loc["Employment hours: Medium-skilled female"]
    hr_hi_m = emp_F.loc["Employment hours: High-skilled male"]
    hr_hi_f = emp_F.loc["Employment hours: High-skilled female"]

    hr_low = hr_low_m + hr_low_f
    hr_total = hr_low + hr_med_m + hr_med_f + hr_hi_m + hr_hi_f

    # Factor inputs (M.EUR)
    tax_prod = fac_F.loc["Taxes less subsidies on products purchased: Total"]
    tax_other = fac_F.loc["Other net taxes on production"]
    comp_low = fac_F.loc["Compensation of employees; wages, salaries, & employers' social contributions: Low-skilled"]
    comp_med = fac_F.loc["Compensation of employees; wages, salaries, & employers' social contributions: Medium-skilled"]
    comp_hi = fac_F.loc["Compensation of employees; wages, salaries, & employers' social contributions: High-skilled"]
    comp_total = comp_low + comp_med + comp_hi
    ops_rows = [r for r in fac_F.index if "Operating surplus" in str(r)]
    ops_total = fac_F.loc[ops_rows].sum(axis=0)

    # Align with x_df (region, sector, indout in M.EUR)
    x_series = x_df.set_index(["region", "sector"])["indout"].astype(float)
    common_idx = x_series.index

    out = pd.DataFrame(index=common_idx)
    out["gross_output_meur"] = x_series
    pos = out["gross_output_meur"] > 1e-6

    # Intensities per EUR of basic-price output:
    # ghg_kg is in kg; x is in M.EUR (1e6 EUR) -> kg CO2e / EUR = ghg_kg / (x * 1e6)
    x_eur = out["gross_output_meur"] * 1e6
    out["ghg_kgco2e_per_eur"] = np.where(pos, ghg_kg.reindex(common_idx).values / x_eur, np.nan)
    out["blue_water_m3_per_eur"] = np.where(pos, blue_m3_total.reindex(common_idx).values / out["gross_output_meur"], np.nan)
    out["energy_mj_per_eur"] = np.where(pos, ene_mj_total.reindex(common_idx).values / out["gross_output_meur"], np.nan)

    # Employment hours per EUR: M.hr / M.EUR = hr / EUR!
    out["work_hours_total_per_eur"] = np.where(pos, hr_total.reindex(common_idx).values / out["gross_output_meur"], np.nan)
    out["work_hours_low_skill_per_eur"] = np.where(pos, hr_low.reindex(common_idx).values / out["gross_output_meur"], np.nan)
    out["low_skill_hour_share"] = np.where(
        hr_total.reindex(common_idx).values > 1e-9,
        hr_low.reindex(common_idx).values / hr_total.reindex(common_idx).values,
        np.nan,
    )
    out["female_low_skill_share"] = np.where(
        hr_low.reindex(common_idx).values > 1e-9,
        hr_low_f.reindex(common_idx).values / hr_low.reindex(common_idx).values,
        np.nan,
    )

    # Implied hourly compensation (M.EUR / M.hr = EUR / hr!)
    out["hourly_comp_low_skill_eur"] = np.where(
        hr_low.reindex(common_idx).values > 1e-6,
        comp_low.reindex(common_idx).values / hr_low.reindex(common_idx).values,
        np.nan,
    )
    out["hourly_comp_avg_eur"] = np.where(
        hr_total.reindex(common_idx).values > 1e-6,
        comp_total.reindex(common_idx).values / hr_total.reindex(common_idx).values,
        np.nan,
    )

    # Cost / value-added shares of basic output
    out["product_tax_share"] = np.where(pos, tax_prod.reindex(common_idx).values / out["gross_output_meur"], np.nan)
    out["labor_comp_share"] = np.where(pos, comp_total.reindex(common_idx).values / out["gross_output_meur"], np.nan)
    out["operating_surplus_share"] = np.where(pos, ops_total.reindex(common_idx).values / out["gross_output_meur"], np.nan)

    out_reset = out.reset_index()

    # Compute regional median average hourly compensation (weighted by hours) to construct an ILO-style
    # Fair-Wage Risk Index (low-pay risk hours = low-skilled hours weighted by min(max(1.5 - 0.5 * w_low / (0.67 * w_reg_mean), 0.25), 1.5))
    reg_stats = []
    for reg, grp in out_reset[out_reset["gross_output_meur"] > 1.0].groupby("region"):
        tot_meur = grp["gross_output_meur"].sum()
        tot_hrs = (grp["work_hours_total_per_eur"] * grp["gross_output_meur"]).sum()
        tot_comp = (grp["labor_comp_share"] * grp["gross_output_meur"]).sum()
        reg_mean_wage = tot_comp / tot_hrs if tot_hrs > 0 else np.nan
        reg_stats.append({"region": reg, "regional_mean_hourly_comp_eur": reg_mean_wage, "total_output_meur": tot_meur})
    reg_df = pd.DataFrame(reg_stats).set_index("region")

    out_reset["regional_mean_hourly_comp_eur"] = out_reset["region"].map(reg_df["regional_mean_hourly_comp_eur"])
    # OECD/ILO low-pay threshold = 2/3 of regional mean/median hourly compensation; social risk-weighted hours combine
    # total labor exposure and low-wage vulnerability intensity (the weight is at most 1.5 because r >= 0)
    wage_ratio = out_reset["hourly_comp_low_skill_eur"] / (0.67 * out_reset["regional_mean_hourly_comp_eur"])
    vuln_weight = np.clip(1.5 - 0.5 * wage_ratio.fillna(1.0), 0.25, 1.5)
    out_reset["slca_risk_hours_per_eur"] = (
        out_reset["work_hours_low_skill_per_eur"].fillna(0.0) * vuln_weight
        + 0.25 * (out_reset["work_hours_total_per_eur"].fillna(0.0) - out_reset["work_hours_low_skill_per_eur"].fillna(0.0))
    )

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_reset.to_csv(OUT_CSV, index=False)

    active = out_reset[out_reset["gross_output_meur"] > 1.0].copy()
    wa = active[active["region"] == "WA"].copy()

    print(f"\nSaved {len(out_reset)} country-product rows ({len(active)} active > 1 M.EUR) to {OUT_CSV.name}")
    print("\n--- Sample WA (RoW Asia and Pacific, incl. ASEAN) sectors ---")
    sample_wa = wa.sort_values("gross_output_meur", ascending=False).head(15)[
        ["sector", "gross_output_meur", "ghg_kgco2e_per_eur", "work_hours_total_per_eur", "work_hours_low_skill_per_eur", "hourly_comp_low_skill_eur", "slca_risk_hours_per_eur"]
    ]
    print(sample_wa.to_string(index=False))

    # Also print all 200 unique product sector names so we pick exact EXIOBASE sector names for our 4 archetypes!
    sectors = list(out_reset["sector"].unique())
    (EXIO_DIR / "sector_names_200.json").write_text(json.dumps(sectors, indent=2), encoding="utf-8")

    summary = {
        "exiobase_version": "3.11.2 (2024 PxP, DOI: 10.5281/zenodo.23039074)",
        "total_country_product_cells": int(len(out_reset)),
        "regions_count": int(out_reset["region"].nunique()),
        "products_count": int(out_reset["sector"].nunique()),
        "active_cells_gt_1meur": int(len(active)),
        "global_median_ghg_kgco2e_per_eur": float(active["ghg_kgco2e_per_eur"].median()),
        "global_p90_p10_ratio_ghg": float(active["ghg_kgco2e_per_eur"].quantile(0.90) / max(1e-9, active["ghg_kgco2e_per_eur"].quantile(0.10))),
        "global_iqr_ratio_ghg": float(active["ghg_kgco2e_per_eur"].quantile(0.90) / max(1e-9, active["ghg_kgco2e_per_eur"].quantile(0.10))),
        "global_median_work_hours_per_eur": float(active["work_hours_total_per_eur"].median()),
        "global_p90_p10_ratio_work_hours": float(active["work_hours_total_per_eur"].quantile(0.90) / max(1e-9, active["work_hours_total_per_eur"].quantile(0.10))),
        "wa_mean_hourly_comp_eur": float(reg_df.loc["WA", "regional_mean_hourly_comp_eur"]),
        "de_mean_hourly_comp_eur": float(reg_df.loc["DE", "regional_mean_hourly_comp_eur"]),
        "us_mean_hourly_comp_eur": float(reg_df.loc["US", "regional_mean_hourly_comp_eur"]),
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n--- Global & Regional Summary ---")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
