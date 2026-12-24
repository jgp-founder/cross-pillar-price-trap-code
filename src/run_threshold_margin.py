"""Wrong choices when coverage exceeds the Eq. (9) threshold by a margin and supplier data are noisy (Section 3.3; S12).

At the threshold the two best suppliers tie by construction, so small errors decide the choice. The five main
profiles are compared without freight, tax or jitter, at the same coverage for every supplier. Covered emissions and
social values carry independent log-normal noise; uncovered shares follow price. Weight draws are those of
run_input_sensitivity.py and run_threshold_range.py; only draws with a positive threshold are used. Coverage is
capped at 1. Writes data/sim_threshold_margin.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_lcsa_smaa_simulation as sim  # noqa: E402
from prove_propositions import selection_threshold  # noqa: E402

MARGINS = [0.01, 0.05, 0.10, 0.20, 0.30, None]  # None: full coverage
NOISE = [0.0, 0.04, 0.10]
REPORTED = ["Global_Simplex", "Balanced_ESG"]
N_WEIGHTS = 50_000


def main() -> None:
    alpha, beta, pi = (np.array([s[i] for s in sim.SUPPLIERS]) for i in (2, 3, 4))
    rows = []
    for regime in REPORTED:
        w = sim.sample_stakeholder_weights(np.random.default_rng(sim.SEED + 101), N_WEIGHTS, regime)
        best, threshold = map(np.array, zip(*(selection_threshold(x, alpha, beta, pi) for x in w)))
        keep = threshold > 0
        w, best, threshold = w[keep], best[keep], threshold[keep]
        z = np.random.default_rng(sim.SEED + 103).standard_normal((2, len(w), len(pi)))
        for sigma in NOISE:
            env, soc = (1 - alpha) * np.exp(sigma * z[0]), (1 - beta) * np.exp(sigma * z[1])
            for margin in MARGINS:
                p = np.ones((len(w), 1)) if margin is None else np.minimum(threshold + margin, 1.0)[:, None]
                e, s = p * env + (1 - p) * (1 + pi), p * soc + (1 - p) * (1 + pi)
                # Same ratio to the reference supplier (S2) as in the main run
                u = w[:, [0]] * e / e[:, [1]] + w[:, [1]] * (1 + pi) + w[:, [2]] * s / s[:, [1]]
                pick = u.argmin(axis=1)
                rows.append({"stakeholder_regime": regime, "noise_sigma": sigma,
                             "margin": "full coverage" if margin is None else margin, "weight_draws": len(w),
                             "mean_coverage": round(float(p.mean()), 3),
                             "wrong_choice_pct": round(100 * float(np.mean(pick != best)), 2),
                             "improved_chosen_pct": round(100 * float(np.mean(pick >= 2)), 2),
                             "improved_truly_best_pct": round(100 * float(np.mean(best >= 2)), 2)})
    df = pd.DataFrame(rows)
    df.to_csv(sim.DATA_DIR / "sim_threshold_margin.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
