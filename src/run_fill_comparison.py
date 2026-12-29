"""Three ways of filling the gaps in partial supplier data (Section 3.3; Online Resource 1, Section S21).

Uncovered lines are scored (1) from spending (Eq. 9), (2) with the same neutral score for every bidder, or (3) by scaling up
the supplier's own covered lines (Section S1.6). The five profiles are compared without freight, tax or jitter.
  margin      coverage 0.20 above each fill's own threshold (scaling up has none and uses the Eq. 9 coverage), 4% noise,
              with and without a 10% log-normal error in the spend-based scores; draws, noise and ratio to S2 as in
              run_threshold_margin.py, whose results the first two fills reproduce; six profile sets.
  lines       covered lines differ from the rest, no noise; as in run_claim_limits.py (Table S48), which the first two
              fills reproduce.
  flat        the same share for every bidder; noise of 4%, or of 4% divided by the root of the covered share, which
              stands for a documented part that holds fewer lines.
  unequal     shares that differ between bidders, 4% noise, all weight draws; also with random line differences.
Regret is the true score of the choice minus that of the best supplier (S2 = 1). Writes data/sim_fill_comparison.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_lcsa_smaa_simulation as sim  # noqa: E402
from prove_propositions import selection_thresholds  # noqa: E402
from run_threshold_range import SCENARIOS, scaled  # noqa: E402

N, NOISE, MARGIN = 50_000, 0.04, 0.20
FILLS = ["spend", "neutral", "own_lines"]


def outcome(w, prof, p, fill, noise=(1.0, 1.0), gap=(0.0, 0.0), spend_error=1.0, ratio_to_s2=True) -> tuple[float, float]:
    """Wrong choices (%) and mean regret. gap: covered cut minus the cut on uncovered lines."""
    alpha, beta, pi = prof
    true = w[:, [0]] * (1 - alpha) + w[:, [1]] * (1 + pi) + w[:, [2]] * (1 - beta)
    seen = []
    for cut, z, d in zip((alpha, beta), noise, gap):
        covered = (1 - cut - (1 - p) * d) * z
        if fill == "own_lines":
            x = np.broadcast_to(covered, true.shape)
        else:
            x = p * covered + (1 - p) * ((1 + pi) * spend_error if fill == "spend" else 1.0)
        seen.append(x / x[:, [1]] if ratio_to_s2 else x)
    pick = (w[:, [0]] * seen[0] + w[:, [1]] * (1 + pi) + w[:, [2]] * seen[1]).argmin(axis=1)
    regret = true[np.arange(len(w)), pick] - true.min(axis=1)
    return 100 * float(np.mean(pick != true.argmin(axis=1))), float(regret.mean())


def main() -> None:
    rows = []

    def add(test, setting, fill, result, scenario="main", regime="Global_Simplex", **extra):
        rows.append({"test": test, "scenario": scenario, "stakeholder_regime": regime, "setting": setting, "uncovered_lines": fill,
                     "wrong_choice_pct": round(result[0], 2), "mean_regret": round(result[1], 4), **extra})

    for label, premium, improvement in SCENARIOS:
        prof = tuple(np.array([s[i] for s in scaled(sim.SUPPLIERS, premium, improvement)]) for i in (2, 3, 4))
        for regime in ("Global_Simplex", "Balanced_ESG"):
            w_all = sim.sample_stakeholder_weights(np.random.default_rng(sim.SEED + 101), N, regime)
            for fill in FILLS:
                t = selection_thresholds(w_all, *prof, "neutral" if fill == "neutral" else "spend")[1]
                w, p = w_all[t > 0], np.minimum(t[t > 0] + MARGIN, 1.0)[:, None]
                z = np.exp(NOISE * np.random.default_rng(sim.SEED + 103).standard_normal((2, len(w), 5)))
                err = np.exp(0.10 * np.random.default_rng(sim.SEED + 107).standard_normal((2, len(w), 5))[0])
                add("margin", "4% noise", fill, outcome(w, prof, p, fill, z), label, regime, mean_coverage=round(float(p.mean()), 3))
                add("margin", "4% noise, 10% spending error", fill, outcome(w, prof, p, fill, z, spend_error=err), label, regime,
                    mean_coverage=round(float(p.mean()), 3))
    prof = tuple(np.array([s[i] for s in sim.SUPPLIERS]) for i in (2, 3, 4))
    pi = prof[2]
    w_all = sim.sample_stakeholder_weights(np.random.default_rng(sim.SEED + 101), N, "Global_Simplex")
    for fill in FILLS:
        best, t = selection_thresholds(w_all, *prof, "neutral" if fill == "neutral" else "spend")
        k = t > 0
        w, p = w_all[k], np.minimum(t[k] + MARGIN, 1.0)[:, None]
        z = np.random.default_rng(sim.SEED + 153).standard_normal((2, k.sum(), 5))
        cheaper = np.broadcast_to(pi[None, :] < pi[best[k]][:, None], z.shape)
        for name, gap in (("random, SD 10 points", 0.10 * z), ("random, SD 20 points", 0.20 * z),
                          ("cheaper rivals look 20 points better", 0.20 * cheaper)):
            add("lines", name, fill, outcome(w, prof, p, fill, gap=gap, ratio_to_s2=False))
            half = np.full((len(w), 1), 0.5)
            add("lines, 50% coverage", name, fill, outcome(w, prof, half, fill, gap=gap, ratio_to_s2=False))
        z = np.random.default_rng(sim.SEED + 103).standard_normal((2, k.sum(), 5))
        for share in (0.05, 0.10, 0.25, 0.50, 0.75, 1.0):
            flat = np.full((len(w), 1), share)
            add("flat, exact data", f"{share:.2f}", fill, outcome(w, prof, flat, fill))
            add("flat, 4% noise", f"{share:.2f}", fill, outcome(w, prof, flat, fill, np.exp(NOISE * z)))
            add("flat, noise grows", f"{share:.2f}", fill, outcome(w, prof, flat, fill, np.exp(NOISE / np.sqrt(share) * z)))
        z = np.random.default_rng(sim.SEED + 161).standard_normal((4, N, 5))
        own = np.random.default_rng(sim.SEED + 162).uniform(0.5, 1.0, (N, 5))
        for name, share in (("95% for all", np.full((N, 5), 0.95)), ("own share, 50%-100%", own),
                            ("S5 at 50%, others 95%", np.tile([0.95, 0.95, 0.95, 0.95, 0.50], (N, 1)))):
            add("unequal", name, fill, outcome(w_all, prof, share, fill, np.exp(NOISE * z[:2])))
            add("unequal, noise grows", name, fill, outcome(w_all, prof, share, fill, np.exp(NOISE / np.sqrt(share) * z[:2])))
            add("unequal, lines differ (SD 10 points)", name, fill, outcome(w_all, prof, share, fill, np.exp(NOISE * z[:2]), 0.10 * z[2:]))
    df = pd.DataFrame(rows)
    df.to_csv(sim.DATA_DIR / "sim_fill_comparison.csv", index=False)
    exact = df[(df.test == "flat, exact data") & (df.uncovered_lines == "own_lines")]
    assert (exact.wrong_choice_pct == 0).all(), "scaling up exact, representative lines must return the true choice"
    print(df.assign(r=df.wrong_choice_pct.map("{:.1f}".format) + " (" + df.mean_regret.map("{:.4f}".format) + ")").pivot_table(
        index=["test", "scenario", "stakeholder_regime", "setting"], columns="uncovered_lines", values="r", aggfunc="first", sort=False)[FILLS].to_string())


if __name__ == "__main__":
    main()
