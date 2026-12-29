"""Comparisons on two scores only: environment and cost, or hours and cost (Table 4; Online Resource 1, Section S20).

The five main profiles are compared without freight, tax or jitter. Weights are uniform over all splits between cost and
the other score. Covered values carry 4% log-normal noise; uncovered lines follow price. The hours comparison uses the
part of the social cut that hours alone reveal (55%, as in Tier 2), and takes that part as the truth, because this use
claims nothing about pay. "spend_error" columns add log-normal error to the spend-based score of uncovered lines. "margin": coverage 0.20 above Eq. (9), capped at 1, over the draws with a
positive threshold (as in run_threshold_margin.py), like the full-coverage column. Writes data/sim_two_score_check.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_lcsa_smaa_simulation as sim  # noqa: E402
from prove_propositions import selection_thresholds  # noqa: E402

N, NOISE, MARGIN = 50_000, 0.04, 0.20
SPEND_ERROR = [0.04, 0.10, 0.20, 0.30]


def main() -> None:
    alpha, beta, pi = (np.array([s[i] for s in sim.SUPPLIERS]) for i in (2, 3, 4))
    rng = np.random.default_rng(sim.SEED + 131)
    share, z = rng.random(N), rng.standard_normal((N, len(pi)))
    z_fill = np.random.default_rng(sim.SEED + 132).standard_normal((N, len(pi)))
    rows = []
    for name, cut, col in (("environment_and_cost", alpha, 0), ("hours_and_cost", sim.TIER2_HUR_BETA_CAPTURE * beta, 2)):
        w = np.zeros((N, 3))
        w[:, col], w[:, 1] = share, 1.0 - share
        best, t = selection_thresholds(w, cut if col == 0 else 0 * cut, cut if col == 2 else 0 * cut, pi)
        true = (1 - cut)[None, :]
        cost = w[:, [1]] * (1 + pi)

        u_true = share[:, None] * true + cost

        def choose(p, spend_error=0.0):
            seen = p * true * np.exp(NOISE * z) + (1 - p) * (1 + pi) * np.exp(spend_error * z_fill)
            return (share[:, None] * seen / seen[:, [1]] + cost).argmin(1)

        def wrong(p, spend_error=0.0):
            return choose(p, spend_error) != best

        def regret(p, spend_error=0.0):
            return (u_true[np.arange(N), choose(p, spend_error)] - u_true.min(1))[t > 0].mean()

        at_margin = np.minimum(t + MARGIN, 1.0)[:, None]
        rows.append({"comparison": name, "threshold_median": np.median(t), "threshold_p90": np.quantile(t, 0.9),
                     "zero_threshold_pct": 100 * np.mean(t == 0), "spend_only_wrong_pct": 100 * np.mean(wrong(np.zeros((N, 1)))),
                     "margin_wrong_pct": 100 * np.mean(wrong(at_margin)[t > 0]),
                     **{f"margin_wrong_spend_error_{s:.2f}_pct": 100 * np.mean(wrong(at_margin, s)[t > 0]) for s in SPEND_ERROR},
                     "full_coverage_wrong_pct": 100 * np.mean(wrong(np.ones((N, 1)))[t > 0]),
                     "margin_regret": regret(at_margin), "margin_regret_spend_error_0.10": regret(at_margin, 0.10),
                     "full_coverage_regret": regret(np.ones((N, 1)))})
    df = pd.DataFrame(rows)
    small = [c for c in df if "regret" in c]
    df = df.round({c: 4 if c in small else 3 for c in df.columns[1:]})
    df.to_csv(sim.DATA_DIR / "sim_two_score_check.csv", index=False)
    print(df.T.to_string())


if __name__ == "__main__":
    main()
