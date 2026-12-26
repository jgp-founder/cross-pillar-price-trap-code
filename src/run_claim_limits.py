"""Limits of the headline results (main text Sections 3.2-3.3 and 4.1; Online Resource 1, Section S21).

Five checks on the five main profiles unless stated otherwise:
1. cost_weight: Tier 1 wrong choices by cost weight, full simulator (four product groups, all weights).
2. two_scores: cost and social score only, as on the Brazilian records, for five bidders, for the ten pairs of the main
   profiles and for random pairs (improvement -30% to +50%, premium -12% to +18%).
3. representative: covered lines that differ from the uncovered ones. Supplier j's cut is a_j over all lines and
   a_j + (1 - p) d_j on the covered share p, so the gap between covered and uncovered lines is d_j and complete data are
   exact. d_j is random for every supplier, or fixed for the suppliers cheaper than the best only. Coverage is the
   threshold plus 0.20, without measurement noise.
4. ranges: how often the range rule of Section 4.1 settles the choice, when improvements are known to within +/- h,
   and how often a buyer errs who instead trusts point guesses with standard deviation 0.10.
5. worker_focused: thresholds and Tier 3 errors of worker-focused buyers for the profile sets of Table 3.
Writes data/sim_claim_limits.csv (one row per result).
"""
from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_lcsa_smaa_simulation as sim  # noqa: E402
from prove_propositions import selection_thresholds  # noqa: E402
from run_threshold_range import SCENARIOS, scaled  # noqa: E402

N, MARGIN = 50_000, 0.20
WORKER = "Worker_MSME_Advocate"
ALPHA, BETA, PI = (np.array([s[i] for s in sim.SUPPLIERS], float) for i in (2, 3, 4))
BANDS = [(0.0, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.0)]


def score(w, a, b, p):
    return w[:, [0]] * (1 - a) + w[:, [1]] * (1 + p) + w[:, [2]] * (1 - b)


def cost_weight(add) -> None:
    exio = pd.read_csv(sim.EXIO_CSV)
    rng = np.random.default_rng(sim.SEED + 151)
    cost, wrong, regret = [], [], []
    for arch in sim.ARCHETYPES:
        mats = sim.simulate_archetype(rng, exio, "WA", arch, n_trials=N)
        w = sim.sample_stakeholder_weights(rng, N, "Global_Simplex")
        truth = sum(w[:, [k]] * m / m[:, [1]] for k, m in enumerate(mats["Truth"]))
        pick = sim.evaluate_smaa_winners(*mats["Tier1_UBL_Monetary"], w)
        cost.append(w[:, 1])
        wrong.append(pick != truth.argmin(1))
        regret.append(truth[np.arange(N), pick] - truth.min(1))
    cost, wrong, regret = map(np.concatenate, (cost, wrong, regret))
    for lo, hi in BANDS:
        k = (cost >= lo) & (cost < hi)
        add("cost_weight", f"{lo}-{hi}", draws_pct=100 * k.mean(), wrong_pct=100 * wrong[k].mean(), mean_regret=regret[k].mean())
    add("cost_weight", "all", draws_pct=100.0, wrong_pct=100 * wrong.mean(), mean_regret=regret.mean())


def two_scores(add) -> None:
    rng = np.random.default_rng(sim.SEED + 152)
    share = rng.random(N)
    w = np.column_stack([np.zeros(N), 1 - share, share])

    def cheapest_wrong(idx):
        i = np.array(idx)
        return 100 * np.mean(score(w, ALPHA[i], BETA[i], PI[i]).argmin(1) != PI[i].argmin())

    pairs = [cheapest_wrong(c) for c in combinations(range(5), 2)]
    add("two_scores", "main profiles, five bidders", wrong_pct=cheapest_wrong(range(5)))
    add("two_scores", "main profiles, mean of ten pairs", wrong_pct=np.mean(pairs))
    b, p = rng.uniform(-0.30, 0.50, (N, 2)), rng.uniform(-0.12, 0.18, (N, 2))
    add("two_scores", "random profiles, two bidders", wrong_pct=100 * np.mean(score(w, 0 * b, b, p).argmin(1) != p.argmin(1)))


def representative(add) -> None:
    w = np.random.default_rng(sim.SEED + 101).dirichlet([1.0, 1.0, 1.0], N)
    for fallback in ("spend", "neutral"):
        best, t = selection_thresholds(w, ALPHA, BETA, PI, fallback)
        keep = t > 0
        wk, bk, p = w[keep], best[keep], np.minimum(t[keep] + MARGIN, 1.0)[:, None]
        gap = 1 + PI if fallback == "spend" else np.ones(5)
        z = np.random.default_rng(sim.SEED + 153).standard_normal((2, keep.sum(), 5))
        cheaper = PI[None, :] < PI[bk][:, None]
        cases = [(f"random gap, sd {d:g}", d * z) for d in (0.05, 0.10, 0.20)]
        cases += [(f"cheaper rivals only, gap {d:g}", np.broadcast_to(d * cheaper, z.shape)) for d in (0.10, 0.20)]
        for label, d in cases:
            e, s = (p * (1 - cut - (1 - p) * dk) + (1 - p) * gap for cut, dk in zip((ALPHA, BETA), d))
            pick = (wk[:, [0]] * e + wk[:, [1]] * (1 + PI) + wk[:, [2]] * s).argmin(1)
            add("representative", label, uncovered_lines=fallback, wrong_pct=100 * np.mean(pick != bk))


def ranges(add) -> None:
    w = np.random.default_rng(sim.SEED + 101).dirichlet([1.0, 1.0, 1.0], N)
    groups = [(list(range(5)), "five bidders")] + [(list(c), "pairs") for c in combinations(range(5), 2)]
    for half in (0.02, 0.05, 0.10):
        settled: dict[str, list[float]] = {}
        for i, label in groups:
            best = score(w, ALPHA[i], BETA[i], PI[i]).argmin(1)
            hit = np.arange(len(i))[None, :] == best[:, None]
            a, b = (np.where(hit, v[i] - half, v[i] + half) for v in (ALPHA, BETA))
            settled.setdefault(label, []).append(100 * np.mean(score(w, a, b, PI[i]).argmin(1) == best))
        for label, v in settled.items():
            add("ranges", f"{label}, +/- {half:g}", settled_pct=np.mean(v))
    rng = np.random.default_rng(sim.SEED + 154)
    n, bad = 20_000, 0
    truth = score(w[:n], ALPHA, BETA, PI).argmin(1)
    for q in range(n):
        a, b = ALPHA + rng.normal(0, 0.10, 5), BETA + rng.normal(0, 0.10, 5)
        p = min(selection_thresholds(w[[q]], a, b, PI)[1][0] + MARGIN, 1.0)
        e, s = (p * (1 - v) + (1 - p) * (1 + PI) for v in (ALPHA, BETA))
        bad += int((w[q, 0] * e + w[q, 1] * (1 + PI) + w[q, 2] * s).argmin() != truth[q])
    add("ranges", "point guesses with sd 0.10, margin 0.20", wrong_pct=100 * bad / n)


def worker_focused(add) -> None:
    w = sim.sample_stakeholder_weights(np.random.default_rng(sim.SEED + 101), N, WORKER)
    tier3 = pd.read_csv(sim.DATA_DIR / "sim_threshold_range.csv")
    print("sim_threshold_range.csv columns:", list(tier3.columns))
    for label, premium, improvement in SCENARIOS:
        a, b, p = (np.array([s[i] for s in scaled(sim.SUPPLIERS, premium, improvement)], float) for i in (2, 3, 4))
        for fallback in ("spend", "neutral"):
            t = selection_thresholds(w, a, b, p, fallback)[1]
            add("worker_focused", label, uncovered_lines=fallback, threshold_median=np.median(t), threshold_p90=np.quantile(t, 0.9))


def main() -> None:
    rows: list[dict] = []

    def add(check, case, **values):
        rows.append({"check": check, "case": case, **values})

    for run in (cost_weight, two_scores, representative, ranges, worker_focused):
        run(add)
    df = pd.DataFrame(rows).round(3)
    df.to_csv(sim.DATA_DIR / "sim_claim_limits.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
