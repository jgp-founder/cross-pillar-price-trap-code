"""Wrong choices when emissions and social data cover different shares of spend (Eq. 10; Section 3.3; S21).

Emissions data often arrive first. The five profiles are compared without freight, tax, jitter or measurement noise, with
the weight draws of run_threshold_margin.py that have a positive threshold.
1. lag: one kind of data covers the Eq. (9) threshold plus 0.20 (capped at 1), the other covers a fixed amount less.
2. random_shares: both shares uniform on 0-1, all weights; choices for which the average, or the smaller, of the two shares
   meets Eq. (9). "eq10_mismatch" counts draws where Eq. (10) and the actual choice disagree (always 0).
3. spend_error_size: standard deviation of the log error that bundled tax and freight put into spend-based scores, from the
   wedges of the main run. Writes data/sim_split_coverage.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_lcsa_smaa_simulation as sim  # noqa: E402
from prove_propositions import picks_best_split, selection_thresholds  # noqa: E402
from run_threshold_range import SCENARIOS, scaled  # noqa: E402

N, MARGIN, LAGS = 50_000, 0.20, [0.0, 0.10, 0.20, 0.30, 0.50]


def chosen(w, alpha, beta, pi, p_q, p_l, fallback):
    u = 1 + pi if fallback == "spend" else np.ones_like(pi)
    p_q, p_l = p_q[:, None], p_l[:, None]
    return (w[:, [0]] * (p_q * (1 - alpha) + (1 - p_q) * u) + w[:, [1]] * (1 + pi)
            + w[:, [2]] * (p_l * (1 - beta) + (1 - p_l) * u)).argmin(axis=1)


def main() -> None:
    rows = []
    for label, premium, improvement in SCENARIOS:
        profiles = scaled(sim.SUPPLIERS, premium, improvement)
        alpha, beta, pi = (np.array([s[i] for s in profiles]) for i in (2, 3, 4))
        for fallback in ("spend", "neutral"):
            for regime in ("Global_Simplex", "Balanced_ESG", "Worker_MSME_Advocate"):
                w_all = sim.sample_stakeholder_weights(np.random.default_rng(sim.SEED + 101), N, regime)
                best_all, t_all = selection_thresholds(w_all, alpha, beta, pi, fallback)
                k = t_all > 0
                w, best, high = w_all[k], best_all[k], np.minimum(t_all[k] + MARGIN, 1.0)
                for lag in LAGS:
                    low = np.maximum(high - lag, 0.0)
                    for behind, p_q, p_l in (("social", high, low), ("emissions", low, high)):
                        rows.append({"test": "lag", "scenario": label, "uncovered_lines": fallback, "stakeholder_regime": regime,
                                     "setting": f"{behind} data {lag:.2f} behind", "draws": len(w), "wrong_choice_pct":
                                     100 * np.mean(chosen(w, alpha, beta, pi, p_q, p_l, fallback) != best)})
            w = sim.sample_stakeholder_weights(np.random.default_rng(sim.SEED + 101), N, "Global_Simplex")
            q, l = np.random.default_rng(sim.SEED + 109).random((2, N))
            best, t = selection_thresholds(w, alpha, beta, pi, fallback)
            wrong = chosen(w, alpha, beta, pi, q, l, fallback) != best
            mismatch = int(np.sum(picks_best_split(w, alpha, beta, pi, q, l, fallback)[1] == wrong))
            for name, share in (("average", (q + l) / 2), ("smaller", np.minimum(q, l))):
                met = share > t
                rows.append({"test": "random_shares", "scenario": label, "uncovered_lines": fallback, "stakeholder_regime": "Global_Simplex",
                             "setting": f"{name} share meets Eq. (9)", "draws": int(met.sum()),
                             "wrong_choice_pct": 100 * np.mean(wrong[met]), "eq10_mismatch": mismatch})
    pi = np.array([s[4] for s in sim.SUPPLIERS])
    rng = np.random.default_rng(sim.SEED + 113)
    for arch, cfg in sim.ARCHETYPES.items():
        tax = rng.uniform(*cfg["tax_wedge_range"], size=(N, len(pi)))
        freight = rng.uniform(*cfg["freight_wedge_range"], size=(N, len(pi)))
        log_wedge = np.log((1 + freight / (1 + pi)) * (1 + tax))
        rows.append({"test": "spend_error_size", "setting": arch, "draws": N, "log_error_sd": float(log_wedge.std(axis=0).mean())})
    df = pd.DataFrame(rows).round(4)
    df.to_csv(sim.DATA_DIR / "sim_split_coverage.csv", index=False)
    show = df[(df.scenario.isin(["main"]) & (df.stakeholder_regime == "Global_Simplex")) | (df.test != "lag")]
    print(show.drop(columns=["stakeholder_regime"]).to_string(index=False))


if __name__ == "__main__":
    main()
