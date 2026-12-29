"""Table 2 of the main text under other ways of scaling scores (Online Resource 1, Section S21).

Truth and every data level are rescaled in the same way, then weighted and compared:
  ratio_to_conventional  divided by S2 (Table 2; reproduces its wrong-choice column)
  ratio_to_best_bidder   divided by the lowest value among the five bidders
  share_of_maximum       divided by the highest value among the five bidders
  min_max                (value - lowest) / (highest - lowest)
Draws follow run_lcsa_smaa_simulation.py (main profiles) and run_pay_profiles.py (pay-linked profiles).
All weights; average of four product groups. A random pick among five suppliers is wrong in 80%.
Writes data/sim_normalisation.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_lcsa_smaa_simulation as sim  # noqa: E402
from run_pay_profiles import BASE, N_TENDERS, REGIMES, TIERS, pay_limits, profile_set  # noqa: E402


def scale(x: np.ndarray, how: str) -> np.ndarray:
    if how == "ratio_to_conventional":
        return x / x[:, [1]]
    low, high = x.min(axis=1, keepdims=True), x.max(axis=1, keepdims=True)
    if how == "ratio_to_best_bidder":
        return x / low
    if how == "share_of_maximum":
        return x / high
    return np.divide(x - low, high - low, out=np.zeros_like(x), where=high > low)


def winner(matrices, w: np.ndarray, how: str) -> np.ndarray:
    return sum(w[:, [k]] * scale(m, how) for k, m in enumerate(matrices)).argmin(axis=1)


SCALINGS = ["ratio_to_conventional", "ratio_to_best_bidder", "share_of_maximum", "min_max"]


def main() -> None:
    exio = pd.read_csv(sim.EXIO_CSV)
    limits = pay_limits(exio)
    rows = []
    try:
        for name in ("main", "pay_linked"):
            rng = np.random.default_rng(sim.SEED)
            for arch in sim.ARCHETYPES:
                sim.SUPPLIERS = profile_set(name, limits[arch])
                mats = sim.simulate_archetype(rng, exio, "WA", arch, n_trials=N_TENDERS, tier05_acc=0.88)
                for regime in REGIMES:
                    w = sim.sample_stakeholder_weights(rng, N_TENDERS, regime)
                    if regime != "Global_Simplex":
                        continue  # drawn only to keep the random sequence of the main run
                    for how in SCALINGS:
                        truth = winner(mats["Truth"], w, how)
                        for tier, short in TIERS.items():
                            wrong = 100 * np.mean(winner(mats[tier], w, how) != truth)
                            rows.append({"profile_set": name, "product_group": arch, "scaling": how,
                                         "data_level": short, "wrong_choice_pct": wrong})
    finally:
        sim.SUPPLIERS = list(BASE)
    df = pd.DataFrame(rows)
    mean = df.groupby(["profile_set", "scaling", "data_level"], sort=False, as_index=False).wrong_choice_pct.mean()
    df = pd.concat([df, mean.assign(product_group="Average of four groups")], ignore_index=True)
    df = df.round({"wrong_choice_pct": 2})
    df.to_csv(sim.DATA_DIR / "sim_normalisation.csv", index=False)
    print(mean.pivot_table(index=["profile_set", "scaling"], columns="data_level", values="wrong_choice_pct").round(1).to_string())


if __name__ == "__main__":
    main()
