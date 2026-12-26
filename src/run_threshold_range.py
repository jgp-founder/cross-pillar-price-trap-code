"""Range of the Eq. (9) coverage threshold and of Tier 3 errors over scaled supplier profiles (Table 2; Section S12).

Positive premiums (S3-S5) or improvements (S3-S5) are scaled by 0.5 or 1.5; S1 and S2 stay as in the main run.
Thresholds use 50,000 weight draws per regime. Tier 3 errors repeat the call order and seed of the main run
(5,000 tenders per product group, region WA), so the first row reproduces the Tier 3 row of Table 1.
Uncovered lines are scored from spending (Eq. 9) or, in the neutral_ columns, with the same value for every bidder.
Writes data/sim_threshold_range.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_lcsa_smaa_simulation as sim  # noqa: E402
from prove_propositions import selection_thresholds  # noqa: E402

# (label, premium scale, improvement scale)
SCENARIOS = [
    ("main", 1.0, 1.0),
    ("premiums_x0.5", 0.5, 1.0),
    ("premiums_x1.5", 1.5, 1.0),
    ("improvements_x0.5", 1.0, 0.5),
    ("improvements_x1.5", 1.0, 1.5),
    ("premiums_x1.5_improvements_x0.5", 1.5, 0.5),
]
REGIMES = ["Global_Simplex", "Cost_Focused_Buyer", "Climate_Regulator", "Worker_MSME_Advocate", "Balanced_ESG"]
REPORTED = ["Global_Simplex", "Balanced_ESG"]
N_WEIGHTS = 50_000
N_TENDERS = 5_000


def scaled(profiles: list[tuple], premium: float, improvement: float) -> list[tuple]:
    return [(i, n, a * improvement, b * improvement, p * premium) if p > 0 else (i, n, a, b, p)
            for i, n, a, b, p in profiles]


def thresholds(regime: str, fallback: str = "spend") -> np.ndarray:
    alpha, beta, pi = (np.array([s[i] for s in sim.SUPPLIERS]) for i in (2, 3, 4))
    weights = sim.sample_stakeholder_weights(np.random.default_rng(sim.SEED + 101), N_WEIGHTS, regime)
    return selection_thresholds(weights, alpha, beta, pi, fallback)[1]


def tier3_errors(exio: pd.DataFrame) -> dict[str, float]:
    rng = np.random.default_rng(sim.SEED)
    out: dict[str, list[float]] = {r: [] for r in REGIMES}
    for arch in sim.ARCHETYPES:
        mats = sim.simulate_archetype(rng, exio, "WA", arch, n_trials=N_TENDERS, tier05_acc=0.88)
        for regime in REGIMES:
            w = sim.sample_stakeholder_weights(rng, N_TENDERS, regime)
            truth = sim.evaluate_smaa_winners(*mats["Truth"], w)
            out[regime].append(np.mean(sim.evaluate_smaa_winners(*mats["Tier3_UBL_ItemProp"], w) != truth))
    return {r: 100.0 * float(np.mean(v)) for r, v in out.items()}


def main() -> None:
    exio = pd.read_csv(sim.EXIO_CSV)
    original = sim.SUPPLIERS
    rows = []
    try:
        for label, premium, improvement in SCENARIOS:
            sim.SUPPLIERS = scaled(original, premium, improvement)
            errors = tier3_errors(exio)
            for regime in REPORTED:
                t, neutral = thresholds(regime), thresholds(regime, "neutral")
                rows.append({"scenario": label, "premium_scale": premium, "improvement_scale": improvement,
                             "stakeholder_regime": regime, "eq9_median": round(float(np.median(t)), 3),
                             "eq9_p90": round(float(np.quantile(t, 0.9)), 3),
                             "neutral_median": round(float(np.median(neutral)), 3),
                             "neutral_p90": round(float(np.quantile(neutral, 0.9)), 3),
                             "share_zero_threshold_pct": round(100.0 * float(np.mean(t == 0)), 1),
                             "tier3_wrong_choice_pct": round(errors[regime], 2)})
    finally:
        sim.SUPPLIERS = original
    df = pd.DataFrame(rows)
    df.to_csv(sim.DATA_DIR / "sim_threshold_range.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
