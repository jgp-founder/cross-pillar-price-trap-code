"""Three ways of filling the gaps in partial supplier data (Section 3.3; Online Resource 1, Section S10).

Every row uses all weight draws; where the cheapest supplier is truly best the Eq. (9) threshold is zero.
Uncovered lines are scored (1) from spending (Eq. 9), (2) with the same neutral score for every bidder, or (3) by scaling up
the supplier's own covered lines (Proposition 4, Section S2.6). The five profiles are compared without freight, tax or jitter.
  margin      coverage 0.20 above each fill's own threshold (scaling up has none and uses the Eq. 9 coverage), 4% noise,
              with and without a 10% log-normal error in the spend-based scores; noise and ratio to S2 as in
              run_threshold_margin.py; six profile sets.
  lines       covered lines differ from the rest, no noise; as in run_claim_limits.py (Table S42).
  flat        the same share for every bidder; noise of 4%, or of 4% divided by the root of the covered share, which
              stands for a documented part that holds fewer lines.
  unequal     shares that differ between bidders, 4% noise, all weight draws; also with random line differences.
  mix         an order of 20 lines with equal spend whose sector-average impacts differ (log-normal); every bidder documents
              half the lines, the same or its own; no noise. Every fill knows the sector averages of the lines: undocumented lines
              count as their sector average (neutral) or that times the bidder's price ratio (spending). Scaling up divides by the
              sector average of the documented lines
              ("own_lines", Eq. 11) or by the documented share of spend ("own_lines_spend_share").
  silent      one bidder sends no social data, all other data are exact and complete. The silent bidder's gap is filled
              with a neutral score for every bidder, with the worst documented score, or by leaving it out.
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


def judge(w, seen, true) -> tuple[float, float]:
    pick = seen.argmin(axis=1)
    return 100 * float(np.mean(pick != true.argmin(axis=1))), float((true[np.arange(len(w)), pick] - true.min(axis=1)).mean())


def mixed_order(w, prof, spread, line_sd, same_lines, rng, lines=20) -> dict[str, tuple[float, float]]:
    """Choices when an order's lines are different products and half of them are documented."""
    cuts, pi, n = prof[:2], prof[2], len(w)
    order = rng.random((n, 1 if same_lines else 5, lines)).argsort(axis=2).argsort(axis=2)
    documented = np.broadcast_to(order < lines // 2, (n, 5, lines))
    ratios, true = {k: [] for k in (*FILLS, "own_lines_spend_share")}, []
    for cut in cuts:
        base = np.exp(spread * rng.standard_normal((n, 1, lines)))
        base /= base.mean(axis=2, keepdims=True)
        impact = base * (1 - cut[None, :, None] - line_sd * rng.standard_normal((n, 5, lines)))
        own = (documented * impact).sum(axis=2)
        true.append(impact.mean(axis=2))
        rest = (~documented * base).sum(axis=2)  # every fill uses the sector averages of the lines it has to fill
        ratios["spend"].append((own + rest * (1 + pi)) / lines)
        ratios["neutral"].append((own + rest) / lines)
        ratios["own_lines"].append(own / (documented * base).sum(axis=2))
        ratios["own_lines_spend_share"].append(own / lines / 0.5)

    def score(x):
        return w[:, [0]] * x[0] + w[:, [1]] * (1 + pi) + w[:, [2]] * x[1]

    return {k: judge(w, score(x), score(true)) for k, x in ratios.items()}


def silent_bidder(w, prof, silent) -> dict[str, tuple[float, float]]:
    """Choices when one bidder sends no social data and everything else is exact."""
    alpha, beta, pi = prof
    known = w[:, [0]] * (1 - alpha) + w[:, [1]] * (1 + pi)
    true = known + w[:, [2]] * (1 - beta)
    worst = 1 - beta.copy()
    worst[silent] = np.delete(worst, silent).max()
    left_out = true.copy()
    left_out[:, silent] = np.inf
    return {"neutral for every bidder": judge(w, known + w[:, [2]], true),
            "worst documented score": judge(w, known + w[:, [2]] * worst, true), "left out": judge(w, left_out, true)}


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
                w, p = w_all, np.minimum(t + MARGIN, 1.0)[:, None]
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
        w, p = w_all, np.minimum(t + MARGIN, 1.0)[:, None]
        z = np.random.default_rng(sim.SEED + 153).standard_normal((2, N, 5))
        cheaper = np.broadcast_to(pi[None, :] < pi[best][:, None], z.shape)
        for name, gap in (("random, SD 10 points", 0.10 * z), ("random, SD 20 points", 0.20 * z),
                          ("cheaper rivals look 20 points better", 0.20 * cheaper)):
            add("lines", name, fill, outcome(w, prof, p, fill, gap=gap, ratio_to_s2=False))
            half = np.full((len(w), 1), 0.5)
            add("lines, 50% coverage", name, fill, outcome(w, prof, half, fill, gap=gap, ratio_to_s2=False))
        z = np.random.default_rng(sim.SEED + 103).standard_normal((2, N, 5))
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
    rng = np.random.default_rng(sim.SEED + 171)
    for same in (True, False):
        for spread in (0.0, 0.5, 1.0):
            for sd in (0.0, 0.10):
                setting = f"{'same lines' if same else 'own lines'} documented, intensity SD {spread:.1f}, cuts SD {sd:.2f}"
                for fill, result in mixed_order(w_all, prof, spread, sd, same, rng).items():
                    add("mix, 50% of lines", setting, fill, result)
                    assert fill != "own_lines" or sd > 0 or result[0] == 0, setting
    for i in range(5):
        for rule, result in silent_bidder(w_all, prof, i).items():
            add("silent", f"S{i + 1} sends no social data", rule, result)
    df = pd.DataFrame(rows)
    df.to_csv(sim.DATA_DIR / "sim_fill_comparison.csv", index=False)
    exact = df[(df.test == "flat, exact data") & (df.uncovered_lines == "own_lines")]
    assert (exact.wrong_choice_pct == 0).all(), "scaling up exact, representative lines must return the true choice"
    new = df.test.isin(["mix, 50% of lines", "silent"])
    print(df[new].pivot_table(index=["test", "setting"], columns="uncovered_lines", values=["wrong_choice_pct", "mean_regret"],
                              sort=False).to_string())
    df = df[~new]
    print(df.assign(r=df.wrong_choice_pct.map("{:.1f}".format) + " (" + df.mean_regret.map("{:.4f}".format) + ")").pivot_table(
        index=["test", "scenario", "stakeholder_regime", "setting"], columns="uncovered_lines", values="r", aggfunc="first", sort=False)[FILLS].to_string())


if __name__ == "__main__":
    main()
