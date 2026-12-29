"""Supplier profiles whose social changes come from pay (Section 3.3, Table 3; Online Resource 1, Section S20).

The main profiles cut hours at risk of low pay by up to 46%. Under the sector indicator (Section S4) pay acts on
low-skilled hours only, so pay alone cannot deliver that. Two further profile sets test whether the results need it:
  pay_capped  the social changes of S1, S4 and S5 are limited to what pay alone can do in each product group;
  pay_linked  social change and price both follow from pay. S2 pays 60% of the living wage, S1 pays 25% less than S2,
              S4 and S5 pay the full living wage. The social change is that of g(r) at equal hours; the price change is
              the pay change times the labour share of the sector (EXIOBASE), plus the S3 premium for S5's cleaner output.
Emission changes stay as in the main run. Tier errors repeat the call order and seed of the main run (5,000 tenders per
product group, region WA), so the "main" set reproduces Table 2. Thresholds use the weight draws of
run_threshold_range.py. Writes data/sim_pay_profiles.csv and data/sim_pay_limits.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_lcsa_smaa_simulation as sim  # noqa: E402
from prove_propositions import selection_thresholds  # noqa: E402
from run_scope_checks import g  # noqa: E402

REGIMES = ["Global_Simplex", "Cost_Focused_Buyer", "Climate_Regulator", "Worker_MSME_Advocate", "Balanced_ESG"]
REPORTED = ["Global_Simplex", "Worker_MSME_Advocate", "Balanced_ESG"]
N_TENDERS, N_WEIGHTS = 5_000, 50_000
START_PAY, S1_PAY_CUT, FULL_PAY = 0.60, 0.25, 1.00
TIERS = {"Tier0_GL_Gross": "tier0", "Tier05_AI_GL": "tier05", "Tier1_UBL_Monetary": "tier1", "Tier2_UBL_Quantity": "tier2", "Tier3_UBL_ItemProp": "tier3"}


def pay_limits(exio: pd.DataFrame) -> dict[str, dict[str, float]]:
    out = {}
    for arch, cfg in sim.ARCHETYPES.items():
        r = exio[(exio.region == "WA") & (exio.sector == cfg["exio_sector"])].iloc[0]
        low = float(r.low_skill_hour_share)
        ratio = float(r.hourly_comp_low_skill_eur / (r.regional_mean_hourly_comp_eur * 2.0 / 3.0))
        weight = float(np.clip(g(ratio), 0.25, 1.5))
        base = low * weight + 0.25 * (1.0 - low)
        out[arch] = {"low_skill_hour_share": low, "pay_to_low_pay_line": ratio, "labour_share": float(r.labor_comp_share),
                     "max_cut": low * (weight - 0.25) / base, "max_rise": low * (1.5 - weight) / base}
    return out


def profile_set(name: str, limit: dict[str, float]) -> list[tuple]:
    if name == "main":
        return list(BASE)
    if name == "pay_capped":
        return [(i, n, a, float(np.clip(b, -limit["max_rise"], limit["max_cut"])) if i in ("S1", "S4", "S5") else b, p)
                for i, n, a, b, p in BASE]
    social = lambda r: 1.0 - g(r) / g(START_PAY)  # noqa: E731
    rise = limit["labour_share"] * (FULL_PAY / START_PAY - 1.0)
    green = BASE[2][4]
    new = {"S1": (social(START_PAY * (1 - S1_PAY_CUT)), -limit["labour_share"] * S1_PAY_CUT),
           "S4": (social(FULL_PAY), rise), "S5": (social(FULL_PAY), rise + green)}
    return [(i, n, a, *(float(v) for v in new[i])) if i in new else (i, n, a, b, p) for i, n, a, b, p in BASE]


BASE = tuple(sim.SUPPLIERS)


def main() -> None:
    exio = pd.read_csv(sim.EXIO_CSV)
    limits = pay_limits(exio)
    # EXIOBASE coefficients (hour share, pay ratio, labour share) are used but not written: see the licence note
    pd.DataFrame([{"product_group": a, "max_cut": v["max_cut"], "max_rise": v["max_rise"]} for a, v in limits.items()]).round(2).to_csv(
        sim.DATA_DIR / "sim_pay_limits.csv", index=False)
    rows = []
    try:
        for name in ("main", "pay_capped", "pay_linked"):
            rng = np.random.default_rng(sim.SEED)
            for arch in sim.ARCHETYPES:
                sim.SUPPLIERS = profile_set(name, limits[arch])
                alpha, beta, pi = (np.array([s[i] for s in sim.SUPPLIERS]) for i in (2, 3, 4))
                mats = sim.simulate_archetype(rng, exio, "WA", arch, n_trials=N_TENDERS, tier05_acc=0.88)
                for regime in REGIMES:
                    w = sim.sample_stakeholder_weights(rng, N_TENDERS, regime)
                    if regime not in REPORTED:
                        continue  # drawn only to keep the random sequence of the main run
                    truth = sim.evaluate_smaa_winners(*mats["Truth"], w)
                    u_true = sum(w[:, [k]] * m / m[:, [1]] for k, m in enumerate(mats["Truth"]))
                    row = {"profile_set": name, "product_group": arch, "stakeholder_regime": regime,
                           **{f"S{j + 1}_truly_best_pct": 100 * np.mean(truth == j) for j in range(5)},
                           "S4_social_cut": round(float(beta[3]), 2)}
                    for tier, short in TIERS.items():
                        pick = sim.evaluate_smaa_winners(*mats[tier], w)
                        row[f"{short}_wrong_pct"] = 100 * np.mean(pick != truth)
                        row[f"{short}_mean_regret"] = np.mean(u_true[np.arange(N_TENDERS), pick] - u_true.min(axis=1))
                    draws = sim.sample_stakeholder_weights(np.random.default_rng(sim.SEED + 101), N_WEIGHTS, regime)
                    for fallback, short in (("spend", "eq9"), ("neutral", "neutral")):
                        t = selection_thresholds(draws, alpha, beta, pi, fallback)[1]
                        row[f"{short}_median"], row[f"{short}_p90"] = np.median(t), np.quantile(t, 0.9)
                    rows.append(row)
    finally:
        sim.SUPPLIERS = list(BASE)
    df = pd.DataFrame(rows)
    mean = df.groupby(["profile_set", "stakeholder_regime"], sort=False, as_index=False).mean(numeric_only=True)
    df = pd.concat([df, mean.assign(product_group="Average of four groups")], ignore_index=True)
    df = df.round({c: 4 if "regret" in c else 3 for c in df.select_dtypes("number")})
    df.to_csv(sim.DATA_DIR / "sim_pay_profiles.csv", index=False)
    print(pd.read_csv(sim.DATA_DIR / "sim_pay_limits.csv").to_string(index=False))
    print(df[df.stakeholder_regime != "Worker_MSME_Advocate"].T.to_string())


if __name__ == "__main__":
    main()
