"""Social-weighting backfire without hourly billing or missing footprints (Section 3.2; Online Resource 1, Section S8.1).

Tier 2 in Table 1 mixes three things: supplier footprints, incomplete footprint coverage, and hourly billing, which
is social data. This run separates them. Seed and call order repeat the main run (5,000 tenders per product group,
region WA), so the first setting reproduces the Tier 2 rows of Table 1.
The last setting replaces the spend-based social score by the same value for every bidder (a neutral score).
Writes data/sim_backfire_check.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_lcsa_smaa_simulation as sim  # noqa: E402
from run_price_scenarios import N_TENDERS, REGIMES, REPORTED, true_scores  # noqa: E402

# (p_Q, p_L, neutral social score); None keeps the product group's main-run value
SETTINGS = {
    "main_run": (None, None, False),
    "no_hourly_lines": (None, 0.0, False),
    "complete_footprints_no_hourly_lines": (1.0, 0.0, False),
    "complete_footprints_neutral_social_score": (1.0, 0.0, True),
}


def main() -> None:
    exio = pd.read_csv(sim.EXIO_CSV)
    rows = []
    for name, (p_q, p_l, neutral) in SETTINGS.items():
        rng = np.random.default_rng(sim.SEED)
        for arch in sim.ARCHETYPES:
            mats = sim.simulate_archetype(rng, exio, "WA", arch, n_trials=N_TENDERS, tier05_acc=0.88,
                                          pQ_override=p_q, pL_override=p_l)
            env, cost, social = mats["Tier2_UBL_Quantity"]
            if neutral:
                social = np.ones_like(social)
            for regime in REGIMES:
                w = sim.sample_stakeholder_weights(rng, N_TENDERS, regime)
                best = sim.evaluate_smaa_winners(*mats["Truth"], w)
                pick = sim.evaluate_smaa_winners(env, cost, social, w)
                u, row = true_scores(mats["Truth"], w), np.arange(N_TENDERS)
                if regime in REPORTED:
                    rows.append({"setting": name, "product_group": arch, "stakeholder_regime": regime,
                                 **{f"{s[0]}_chosen_pct": 100 * np.mean(pick == j) for j, s in enumerate(sim.SUPPLIERS)},
                                 "improved_chosen_pct": 100 * np.mean(pick >= 2),
                                 "improved_truly_best_pct": 100 * np.mean(best >= 2),
                                 "wrong_choice_pct": 100 * np.mean(pick != best),
                                 "mean_regret": np.mean(u[row, pick] - u[row, best])})
    df = pd.DataFrame(rows)
    mean = df.groupby(["setting", "stakeholder_regime"], sort=False, as_index=False).mean(numeric_only=True)
    df = pd.concat([df, mean.assign(product_group="Average of four groups")], ignore_index=True)
    df = df.round({c: 2 for c in df if c.endswith("_pct")} | {"mean_regret": 4})
    df.to_csv(sim.DATA_DIR / "sim_backfire_check.csv", index=False)
    print(df[df.stakeholder_regime == "Worker_MSME_Advocate"].to_string(index=False))


if __name__ == "__main__":
    main()
