"""Wrong choices when coverage exceeds the Eq. (8) threshold by a margin and supplier data are noisy (Section 3.3; S12).

At the threshold the two best suppliers tie by construction, so small errors decide the choice. The five
profiles are compared without freight, tax or jitter, at the same coverage for every supplier. Covered emissions and
social values carry independent log-normal noise; uncovered shares follow price. Weight draws are those of
run_input_sensitivity.py and run_threshold_range.py; only draws with a positive threshold are used. Coverage is
capped at 1. The run covers the six profile sets of Table 3 and two ways of scoring uncovered lines: from spending
(Eq. 8), or with the same value for every bidder (neutral). A last set of rows adds log-normal error to the spend-based
scores of uncovered lines, either one error per supplier for both scores ("shared": bundled tax or freight) or one per score
("separate": wrong sector factors). A neutral score has no such error. Regret is the true score of the choice minus the best
true score (S2 = 1). Writes data/sim_threshold_margin.csv.
"""
from __future__ import annotations

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_lcsa_smaa_simulation as sim  # noqa: E402
from prove_propositions import selection_thresholds  # noqa: E402
from run_threshold_range import SCENARIOS, scaled  # noqa: E402

MARGINS = [0.01, 0.05, 0.10, 0.20, 0.30, None]  # None: full coverage
NOISE = [0.0, 0.04, 0.10]
SPEND_ERROR = [0.0, 0.04, 0.10, 0.20, 0.30]
REPORTED = ["Global_Simplex", "Balanced_ESG"]
N_WEIGHTS = 50_000


def main() -> None:
    rows = []
    for (label, premium, improvement), fallback, regime in product(SCENARIOS, ["spend", "neutral"], REPORTED):
        profiles = scaled(sim.SUPPLIERS, premium, improvement)
        alpha, beta, pi = (np.array([s[i] for s in profiles]) for i in (2, 3, 4))
        w = sim.sample_stakeholder_weights(np.random.default_rng(sim.SEED + 101), N_WEIGHTS, regime)
        best, threshold = selection_thresholds(w, alpha, beta, pi, fallback)
        keep = threshold > 0
        w, best, threshold = w[keep], best[keep], threshold[keep]
        true = w[:, [0]] * (1 - alpha) + w[:, [1]] * (1 + pi) + w[:, [2]] * (1 - beta)
        uncovered = 1 + pi if fallback == "spend" else np.ones_like(pi)
        z = np.random.default_rng(sim.SEED + 103).standard_normal((2, len(w), len(pi)))
        z_fill = np.random.default_rng(sim.SEED + 107).standard_normal((2, len(w), len(pi)))
        runs = [(sigma, 0.0, "none") for sigma in NOISE]
        if fallback == "spend":
            runs += [(NOISE[1], s, kind) for s in SPEND_ERROR[1:] for kind in ("shared", "separate")]
        for sigma, spend_error, kind in runs:
            fill_e = uncovered * np.exp(spend_error * z_fill[0])
            fill_s = uncovered * np.exp(spend_error * z_fill[1 if kind == "separate" else 0])
            env, soc = (1 - alpha) * np.exp(sigma * z[0]), (1 - beta) * np.exp(sigma * z[1])
            for margin in MARGINS:
                p = np.ones((len(w), 1)) if margin is None else np.minimum(threshold + margin, 1.0)[:, None]
                e, s = p * env + (1 - p) * fill_e, p * soc + (1 - p) * fill_s
                # Same ratio to the reference supplier (S2) as in the main run
                u = w[:, [0]] * e / e[:, [1]] + w[:, [1]] * (1 + pi) + w[:, [2]] * s / s[:, [1]]
                pick = u.argmin(axis=1)
                rows.append({"scenario": label, "uncovered_lines": fallback,
                             "stakeholder_regime": regime, "noise_sigma": sigma,
                             "spend_error_sigma": spend_error, "spend_error_type": kind,
                             "margin": "full coverage" if margin is None else margin, "weight_draws": len(w),
                             "mean_coverage": round(float(p.mean()), 3),
                             "wrong_choice_pct": round(100 * float(np.mean(pick != best)), 2),
                             "mean_regret": round(float(np.mean(true[np.arange(len(w)), pick] - true.min(axis=1))), 4),
                             "improved_chosen_pct": round(100 * float(np.mean(pick >= 2)), 2),
                             "improved_truly_best_pct": round(100 * float(np.mean(best >= 2)), 2)})
    df = pd.DataFrame(rows)
    df.to_csv(sim.DATA_DIR / "sim_threshold_margin.csv", index=False)
    print(df[df.margin.isin([0.20, "full coverage"]) & (df.noise_sigma > 0)].to_string(index=False))


if __name__ == "__main__":
    main()
