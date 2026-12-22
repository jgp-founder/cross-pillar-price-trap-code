"""Seed-to-seed spread of the main-run wrong-choice rates (Online Resource 1, Table S28).

Repeats the main simulation of run_lcsa_smaa_simulation.py (same call order, 5,000 tenders per
product group, region WA) under ten seeds. The first seed is the main one and reproduces Table 3.
Writes data/sim_seed_check.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import run_lcsa_smaa_simulation as sim

REGIMES = ["Global_Simplex", "Cost_Focused_Buyer", "Climate_Regulator", "Worker_MSME_Advocate", "Balanced_ESG"]
TIERS = ["Tier0_GL_Gross", "Tier05_AI_GL", "Tier1_UBL_Monetary", "Tier2_UBL_Quantity", "Tier3_UBL_ItemProp"]
SEEDS = [sim.SEED + 1000 * i for i in range(10)]
N = 5000


def run_seed(exio: pd.DataFrame, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    wrong: dict[tuple[str, str], list[float]] = {}
    for arch in sim.ARCHETYPES:
        mats = sim.simulate_archetype(rng, exio, "WA", arch, n_trials=N, tier05_acc=0.88)
        for regime in REGIMES:
            w = sim.sample_stakeholder_weights(rng, N, regime)
            truth = sim.evaluate_smaa_winners(*mats["Truth"], w)
            for tier in TIERS:
                chosen = sim.evaluate_smaa_winners(*mats[tier], w)
                wrong.setdefault((regime, tier), []).append(100.0 * float(np.mean(chosen != truth)))
    return [
        {"seed": seed, "stakeholder_regime": r, "tier": t, "wrong_choice_pct": round(float(np.mean(v)), 3)}
        for (r, t), v in wrong.items()
    ]


def main() -> None:
    exio = pd.read_csv(sim.EXIO_CSV)
    df = pd.DataFrame([row for seed in SEEDS for row in run_seed(exio, seed)])
    df.to_csv(sim.DATA_DIR / "sim_seed_check.csv", index=False)
    print(df.groupby(["stakeholder_regime", "tier"])["wrong_choice_pct"].agg(["min", "max"]).round(2))


if __name__ == "__main__":
    main()
