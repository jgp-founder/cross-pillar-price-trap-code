"""Tier 1 errors when the link between price and performance changes (Section 3.2; Online Resource 1, Section S9).

Tier 1 always picks the cheapest supplier, so Eq. (3) makes its error rate the share of choices in which the
cheapest supplier is not truly best. Each scenario changes supplier premiums only; improvements stay as in the
main run. Seed and call order repeat the main run (5,000 tenders per product group, region WA), so the first
scenario reproduces Table 1. "Cheapest price" picks the lowest invoiced amount and ignores all other data.
Writes data/sim_price_scenarios.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_lcsa_smaa_simulation as sim  # noqa: E402

REGIMES = ["Global_Simplex", "Cost_Focused_Buyer", "Climate_Regulator", "Worker_MSME_Advocate", "Balanced_ESG"]
REPORTED = ["Global_Simplex", "Worker_MSME_Advocate", "Balanced_ESG"]
TIERS = ["Tier1_UBL_Monetary", "Tier2_UBL_Quantity", "Tier3_UBL_ItemProp"]
N_TENDERS = 5_000
IMPROVED = [2, 3, 4]  # S3, S4, S5

# Premiums of S1-S5; None keeps the main-run value
SCENARIOS = {
    "main": (None, None, None, None, None),
    "no_premium_S3_S5": (None, None, 0.0, 0.0, 0.0),
    "S3_S5_5pct_cheaper_than_S2": (None, None, -0.05, -0.05, -0.05),
    "S1_not_cheaper": (0.0, None, None, None, None),
    "all_prices_equal": (0.0, 0.0, 0.0, 0.0, 0.0),
    "S5_cheapest": (None, None, None, None, -0.15),
}


def with_premiums(profiles: list[tuple], premiums: tuple) -> list[tuple]:
    return [s if p is None else (*s[:4], p, *s[5:]) for s, p in zip(profiles, premiums)]


def true_scores(truth: tuple, w: np.ndarray) -> np.ndarray:
    """True weighted score of every supplier (lower is better), as in the main run."""
    return sum(w[:, [k]] * m / m[:, [1]] for k, m in enumerate(truth))


def summarize(chosen: np.ndarray, best: np.ndarray, u: np.ndarray) -> tuple[float, float, float]:
    """Wrong-choice rate, share choosing S3-S5, and mean regret (S2 = 1 on every pillar)."""
    regret = u[np.arange(len(u)), chosen] - u.min(axis=1)
    return float(np.mean(chosen != best)), float(np.mean(np.isin(chosen, IMPROVED))), float(regret.mean())


def run(exio: pd.DataFrame, tiers: list[str], **kwargs) -> dict[tuple[str, str], np.ndarray]:
    """Mean over the four product groups of `summarize` for each weight regime and choice rule."""
    rng = np.random.default_rng(sim.SEED)
    out: dict[tuple[str, str], list] = {}
    for arch in sim.ARCHETYPES:
        mats = sim.simulate_archetype(rng, exio, "WA", arch, n_trials=N_TENDERS, tier05_acc=0.88, **kwargs)
        for regime in REGIMES:
            w = sim.sample_stakeholder_weights(rng, N_TENDERS, regime)
            best = sim.evaluate_smaa_winners(*mats["Truth"], w)
            u = true_scores(mats["Truth"], w)
            picks = {t: sim.evaluate_smaa_winners(*mats[t], w) for t in tiers}
            picks["True data"] = best
            picks["Cheapest price"] = mats["Tier1_UBL_Monetary"][1].argmin(axis=1)
            for rule, chosen in picks.items():
                out.setdefault((regime, rule), []).append(summarize(chosen, best, u))
            random_u = float(np.mean(u.mean(axis=1) - u.min(axis=1)))
            out.setdefault((regime, "Random choice"), []).append((0.8, 0.6, random_u))
    return {k: np.mean(v, axis=0) for k, v in out.items()}


def rows_for(label: dict, results: dict) -> list[dict]:
    return [{**label, "stakeholder_regime": regime, "choice_rule": rule, "wrong_choice_pct": round(100 * r[0], 2),
             "improved_chosen_pct": round(100 * r[1], 2), "mean_regret": round(r[2], 4)}
            for (regime, rule), r in results.items() if regime in REPORTED]


def main() -> None:
    exio = pd.read_csv(sim.EXIO_CSV)
    original = sim.SUPPLIERS
    rows = []
    try:
        for name, premiums in SCENARIOS.items():
            sim.SUPPLIERS = with_premiums(original, premiums)
            rows += rows_for({"scenario": name}, run(exio, TIERS))
    finally:
        sim.SUPPLIERS = original
    df = pd.DataFrame(rows)
    df.to_csv(sim.DATA_DIR / "sim_price_scenarios.csv", index=False)
    print(df[df.stakeholder_regime == "Global_Simplex"].to_string(index=False))


if __name__ == "__main__":
    main()
