"""Tier 3 choices when item-detail coverage differs between bidders (Online Resource 1, Section S13).

Same call order and seed as the main run of run_lcsa_smaa_simulation.py (5,000 tenders per product
group, region WA), so every scenario uses the same suppliers and weights and the first reproduces the
Tier 3 row of Table 2. Coverage is drawn from a separate generator. Writes data/sim_unequal_coverage.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import run_lcsa_smaa_simulation as sim

REGIMES = ["Global_Simplex", "Cost_Focused_Buyer", "Climate_Regulator", "Worker_MSME_Advocate", "Balanced_ESG"]
N = 5000
J = len(sim.SUPPLIERS)


def fixed(*values: float) -> np.ndarray:
    return np.tile(np.array(values), (N, 1))


def scenarios(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Coverage of each supplier's spend, shape (tenders, suppliers), same share on both pillars."""
    return {
        "equal_095": fixed(0.95, 0.95, 0.95, 0.95, 0.95),
        "shared_random_050_100": np.repeat(rng.uniform(0.5, 1.0, size=(N, 1)), J, axis=1),
        "own_random_050_100": rng.uniform(0.5, 1.0, size=(N, J)),
        "S1_withholds": fixed(0.0, 0.95, 0.95, 0.95, 0.95),
        "S5_half": fixed(0.95, 0.95, 0.95, 0.95, 0.5),
    }


def main() -> None:
    exio = pd.read_csv(sim.EXIO_CSV)
    names = list(scenarios(np.random.default_rng(0)))
    out: dict[tuple[str, str], list[tuple[float, float, float]]] = {}
    for name in names:
        rng = np.random.default_rng(sim.SEED)
        cov_rng = np.random.default_rng(sim.SEED + 31)
        for arch in sim.ARCHETYPES:
            p = scenarios(cov_rng)[name]
            mats = sim.simulate_archetype(rng, exio, "WA", arch, n_trials=N, tier05_acc=0.88,
                                          pQ_override=p, pL_override=p)
            for regime in REGIMES:
                w = sim.sample_stakeholder_weights(rng, N, regime)
                truth = sim.evaluate_smaa_winners(*mats["Truth"], w)
                chosen = sim.evaluate_smaa_winners(*mats["Tier3_UBL_ItemProp"], w)
                out.setdefault((name, regime), []).append(
                    (np.mean(chosen != truth), np.mean(chosen == 0), np.mean(chosen >= 2)))
    rows = []
    for (name, regime), v in out.items():
        wrong, s1, improved = 100.0 * np.mean(v, axis=0)
        rows.append({"scenario": name, "stakeholder_regime": regime, "wrong_choice_pct": round(float(wrong), 2),
                     "s1_chosen_pct": round(float(s1), 2), "improved_chosen_pct": round(float(improved), 2)})
    df = pd.DataFrame(rows)
    df.to_csv(sim.DATA_DIR / "sim_unequal_coverage.csv", index=False)
    print(df[df.stakeholder_regime.isin(["Global_Simplex", "Balanced_ESG", "Worker_MSME_Advocate"])].to_string(index=False))


if __name__ == "__main__":
    main()
