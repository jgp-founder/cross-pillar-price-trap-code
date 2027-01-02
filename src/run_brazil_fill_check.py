"""Do the three ways of filling gaps pick the right contractor when only some workers are documented? (Section S10)

Uses the comparisons of run_brazil_pay_check.py (same occupation, weekly hours and agency office) and the scores of
run_brazil_coverage_check.py: recorded cost and g(r), hours equal, no emissions, weights uniform over all splits between
cost and social score. The choice with all workers documented is the truth. Here only a share of each supplier's workers is
documented. The supplier's pay is the median over the documented workers, and the undocumented share is scored from
spending, with a neutral score, or by scaling up (the documented median stands for all workers). The reference value of
the social score is the mean over the suppliers compared, for every fill. Suppliers need at least MIN_WORKERS workers.

  random, 25% / 50%       the same share for every supplier, workers drawn at random
  random, 25%-100%        a separate share for each supplier, workers drawn at random
  best paid, all          every supplier documents its best-paid half
  best paid, cheapest     only the lowest-cost supplier does; the others document a random half

Rows marked "truth from the other workers" are the fairer test: the right choice comes only from each supplier's undocumented
workers, and scores are divided by the suppliers' mean documented score, so nothing the buyer cannot see enters the choice.

  python src/run_brazil_fill_check.py <folder>     needs python-calamine; same files as run_brazil_pay_check.py

PRIVACY: names and tax numbers are dropped on reading. Only summary results are written
(data/observed_brazil_fill_check.csv).
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_brazil_coverage_check import LINES, N_BOOT, TOL, W  # noqa: E402
from run_brazil_pay_check import CELL, PERIODS, load  # noqa: E402
from run_scope_checks import g  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "data" / "observed_brazil_fill_check.csv"
MIN_WORKERS, REPS, SEED = 4, 100, 20261231
TESTS = ["random, 25%", "random, 50%", "random, 25%-100%", "best paid 50%, all", "best paid 50%, cheapest"]
FILLS = ["spend", "neutral", "own_lines"]
HELD_OUT = ["random, 25%", "random, 50%", "random, 25%-75%", "best paid 50%, all"]


def documented(workers: list[np.ndarray], cost: np.ndarray, test: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Median hourly pay of the documented workers and the share documented, both (REPS, suppliers)."""
    pay, share = np.empty((REPS, len(workers))), np.empty((REPS, len(workers)))
    for j, x in enumerate(workers):
        want = rng.uniform(0.25, 1.0, REPS) if test == "random, 25%-100%" else np.full(REPS, 0.25 if test == "random, 25%" else 0.5)
        m = np.maximum(1, np.rint(want * len(x)).astype(int))
        share[:, j] = m / len(x)
        if test == "best paid 50%, all" or (test == "best paid 50%, cheapest" and j == cost.argmin()):
            pay[:, j] = np.median(np.sort(x)[-m[0]:])
        else:
            order = rng.permuted(np.tile(x, (REPS, 1)), axis=1)
            for k in np.unique(m):
                pay[m == k, j] = np.median(order[m == k, :k], axis=1)
    return pay, share


def held_out(x: np.ndarray, test: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Median hourly pay of the documented and of the other workers, and the share documented, each (REPS,)."""
    want = rng.uniform(0.25, 0.75, REPS) if test == "random, 25%-75%" else np.full(REPS, 0.25 if test == "random, 25%" else 0.5)
    m = np.clip(np.rint(want * len(x)).astype(int), 1, len(x) - 1)
    order = np.tile(np.sort(x)[::-1], (REPS, 1)) if test.startswith("best paid") else rng.permuted(np.tile(x, (REPS, 1)), axis=1)
    pay, rest = np.empty(REPS), np.empty(REPS)
    for k in np.unique(m):
        pay[m == k], rest[m == k] = np.median(order[m == k, :k], axis=1), np.median(order[m == k, k:], axis=1)
    return pay, rest, m / len(x)


def run_period(args: tuple[str, str]) -> list[dict]:
    folder, period = args
    x = load(Path(folder) / f"terceirizados{period}.xlsx")
    x["hourly"] = x.pay / x.hours
    median, cells = x.hourly.median(), []
    for key, d in x.groupby(CELL):
        s = [(v.hourly.to_numpy(), v.cost.median()) for _, v in d.groupby("supplier") if len(v) >= MIN_WORKERS]
        if len(s) < 2:
            continue
        workers, cost = [a for a, _ in s], np.array([b for _, b in s])
        full = np.array([np.median(a) for a in workers])
        if full.max() > full.min() * (1 + TOL):
            cells.append((key[0], workers, cost / cost.mean(), full, all(a.max() > a.min() * (1 + TOL) for a in workers),
                          min(map(len, workers)) >= 10))
    office = pd.factorize(np.array([c[0] for c in cells]))[0]
    groups = {"all": np.ones(len(cells), bool), "pay varies within every supplier": np.array([c[4] for c in cells]),
              "at least 10 workers each": np.array([c[5] for c in cells])}
    seen = {t: [documented(c[1], c[2], t, rng) for c in cells] for t, rng in
            zip(TESTS, np.random.default_rng(SEED).spawn(len(TESTS)))}
    boot, rows = np.random.default_rng(SEED + 1), []
    for name, line in LINES.items():
        res = {}
        for i, (_, _, cost, full, *_rest) in enumerate(cells):
            true = g(full / (line * median))
            ref = true.mean()
            u = W[:, None] * true / ref + (1 - W[:, None]) * cost
            best, idx = u.min(1), np.arange(len(W))[:, None]

            def judge(social):  # (reps, suppliers), relative to ref
                social, count = np.unique(social, axis=0, return_counts=True)  # many draws give the same medians
                pick = (W[:, None, None] * social + (1 - W[:, None, None]) * cost).argmin(2)
                loss = (u[idx, pick] - best[:, None]) @ (count / count.sum()), ((u[idx, pick] - best[:, None]) > TOL) @ (count / count.sum())
                return 100 * loss[1].mean(), loss[0].mean()

            res.setdefault(("none", "spend"), []).append(judge(cost[None, :]))
            res.setdefault(("random pick", "-"), []).append((100 * (u > best[:, None] + TOL).mean(), (u - best[:, None]).mean()))
            for t in TESTS:
                pay, share = seen[t][i]
                own = g(pay / (line * median)) / ref
                for f, s in zip(FILLS, (share * own + (1 - share) * cost, share * own + 1 - share, own)):
                    res.setdefault((t, f), []).append(judge(s))
                known = own / own.mean(1, keepdims=True)  # reference a buyer has: the mean documented score
                for f, s in zip(FILLS, (share * known + (1 - share) * cost, share * known + 1 - share, known)):
                    res.setdefault((t, f + ", mean documented score as reference"), []).append(judge(s))
        res = {k: np.array(v) for k, v in res.items()}
        for group, keep in groups.items():
            o = pd.factorize(office[keep])[0]
            n = np.bincount(o)
            draw = boot.multinomial(len(n), np.full(len(n), 1 / len(n)), N_BOOT)  # offices resampled with replacement

            def ci(v):
                return np.percentile(draw @ np.bincount(o, v) / (draw @ n), [2.5, 97.5])

            for (t, f), v in res.items():
                a = v[keep]
                low, high = ci(a[:, 0])
                row = {"period": PERIODS[period], "low_pay_line": name, "comparisons": group, "n": int(keep.sum()), "offices": len(n),
                       "documented": t, "fill": f, "wrong_pct": a[:, 0].mean(), "low_pct": low, "high_pct": high, "mean_regret": a[:, 1].mean()}
                if f in ("spend", "neutral") and t != "none":
                    gap = a[:, 0] - res[t, "own_lines"][keep][:, 0]
                    row |= dict(zip(("gap_to_own_lines", "gap_low", "gap_high"), (gap.mean(), *ci(gap))))
                rows.append(row)

    rng, boot = np.random.default_rng(SEED + 2), np.random.default_rng(SEED + 3)
    split = {t: [[np.array(v).T for v in zip(*(held_out(x, t, rng) for x in c[1]))] for c in cells] for t in HELD_OUT}
    wc = W[:, None, None]
    for name, line in LINES.items():
        res = {}
        for i, (_, _, cost, *_rest) in enumerate(cells):
            for t in HELD_OUT:
                pay, rest, share = split[t][i]
                true, own = g(rest / (line * median)), g(pay / (line * median))
                own = own / own.mean(1, keepdims=True)
                u = wc * true / true.mean(1, keepdims=True) + (1 - wc) * cost
                best = u.min(2, keepdims=True)
                res.setdefault((t, "random pick"), []).append((100 * (u > best + TOL).mean(), (u - best).mean()))
                for f, s in zip(FILLS, (share * own + (1 - share) * cost, share * own + 1 - share, own)):
                    loss = np.take_along_axis(u, (wc * s + (1 - wc) * cost).argmin(2)[..., None], 2) - best
                    res.setdefault((t, f), []).append((100 * (loss > TOL).mean(), loss.mean()))
        res = {k: np.array(v) for k, v in res.items()}
        for group, keep in groups.items():
            o = pd.factorize(office[keep])[0]
            n = np.bincount(o)
            draw = boot.multinomial(len(n), np.full(len(n), 1 / len(n)), N_BOOT)
            for (t, f), v in res.items():
                a = v[keep]
                low, high = np.percentile(draw @ np.bincount(o, a[:, 0]) / (draw @ n), [2.5, 97.5])
                row = {"period": PERIODS[period], "low_pay_line": name, "comparisons": group, "n": int(keep.sum()), "offices": len(n),
                       "documented": t + "; truth from the other workers", "fill": f, "wrong_pct": a[:, 0].mean(), "low_pct": low, "high_pct": high,
                       "mean_regret": a[:, 1].mean()}
                if f in ("spend", "neutral"):
                    gap = a[:, 0] - res[t, "own_lines"][keep][:, 0]
                    row |= dict(zip(("gap_to_own_lines", "gap_low", "gap_high"),
                                    (gap.mean(), *np.percentile(draw @ np.bincount(o, gap) / (draw @ n), [2.5, 97.5]))))
                rows.append(row)
    return rows


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    with ProcessPoolExecutor(3) as pool:
        df = pd.DataFrame([r for part in pool.map(run_period, [(sys.argv[1], p) for p in PERIODS]) for r in part])
    df = df.round({c: 1 for c in df if c.endswith("_pct") or c.startswith("gap")} | {"mean_regret": 4})
    df.to_csv(OUT, index=False)
    show = df[df.fill != "-"].assign(v=lambda d: d.wrong_pct.astype(str) + " [" + d.low_pct.astype(str) + "-" + d.high_pct.astype(str) + "] " + d.mean_regret.astype(str))
    print(show.pivot_table(index=["comparisons", "low_pay_line", "documented", "fill"], columns="period", values="v", aggfunc="first", sort=False).to_string())
    print(df[df.gap_to_own_lines.notna()].groupby(["comparisons", "fill"]).agg(least_gap=("gap_to_own_lines", "min"), least_low=("gap_low", "min")).to_string())
    print(df.groupby(["comparisons", "period"]).agg(n=("n", "first"), offices=("offices", "first")).to_string())
    print(df[df.fill == "-"][["period", "low_pay_line", "comparisons", "wrong_pct"]].to_string())


if __name__ == "__main__":
    main()
