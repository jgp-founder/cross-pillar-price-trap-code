"""Does the lowest recorded cost pick the right contractor once hours and pay are known? (Online Resource 1, Section S20)

Applies the cost and social scores of Section 2 to the contractors of run_brazil_pay_check.py: same occupation, weekly
hours and agency office, supplier medians. The service is one worker-month, so hours are equal by construction and the
social score is g(r), with r the hourly pay divided by a low-pay line. The line is set at 2/3 of median pay, median pay and
1.5 times median pay in the file, because it is an assumption. There is no emissions measure (w_E = 0), and weights are
uniform over all splits between cost and social score. Both scores are divided by their mean over the suppliers compared.
Ties for the lowest cost go to the better payer, which favours the spend-based score. Spending-based coverage follows Eq. (9).

  python src/run_brazil_coverage_check.py <folder>     needs python-calamine; same files as run_brazil_pay_check.py

PRIVACY: names and tax numbers are dropped on reading. Only summary results are written
(data/observed_brazil_coverage_check.csv).
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_brazil_pay_check import CELL, PERIODS, load  # noqa: E402
from run_scope_checks import g  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "data" / "observed_brazil_coverage_check.csv"
LINES = {"2/3 of median pay": 2 / 3, "median pay": 1.0, "1.5 x median pay": 1.5}
W = (np.arange(200) + 0.5) / 200  # social weight; cost weight is 1 - W
TOL, NOISE, MARGIN, N_BOOT, SEED = 1e-9, 0.04, 0.20, 3_000, 20261226


def compare(cells: list[tuple], line: float, rng: np.random.Generator) -> dict:
    per, thr, noisy = [], [], []
    for office, hourly, cost in cells:
        s, c = g(hourly / line), cost / cost.mean()
        cheap = np.where(c <= c.min() * (1 + TOL), s, np.inf).argmin()
        not_best_social = s[cheap] > s.min() + TOL
        s = s / s.mean()
        u = W[:, None] * s + (1 - W[:, None]) * c
        best, row = u.argmin(1), np.arange(len(W))
        loss = u[row, cheap] - u[row, best]
        wrong = loss > TOL
        random_wrong = (u > u.min(1)[:, None] + TOL).mean()
        per.append((office, not_best_social, wrong.mean(), wrong[W >= 0.5].mean(), loss.mean(), random_wrong,
                    len(np.unique(np.round(s, 9))) > 1))
        d = c - s
        for q in np.flatnonzero(wrong):
            t = best[q]
            j = c < c[t] - TOL
            p = ((c[t] - c[j]) / (W[q] * (d[t] - d[j]))).max()
            thr.append(p)
            z = min(p + MARGIN, 1.0)
            seen = z * s * np.exp(NOISE * rng.standard_normal(len(s))) + (1 - z) * c
            pick = ((1 - W[q]) * c + W[q] * seen).argmin()
            noisy.append(u[q, pick] > u[q, t] + TOL)
    a = np.array([x[1:6] for x in per], float)
    office = pd.factorize(np.array([x[0] for x in per]))[0]
    n = np.bincount(office)
    draw = rng.integers(0, len(n), (N_BOOT, len(n)))
    total = np.bincount(office, a[:, 1])
    low, high = np.percentile(100 * total[draw].sum(1) / n[draw].sum(1), [2.5, 97.5])
    m = a.mean(0)
    return {"comparisons": len(a), "cheapest_not_best_social_pct": 100 * m[0], "cheapest_wrong_pct": 100 * m[1],
            "wrong_low_pct": low, "wrong_high_pct": high, "cheapest_wrong_social_half_pct": 100 * m[2],
            "random_wrong_pct": 100 * m[4], "mean_regret": m[3], "eq9_median_when_wrong": np.median(thr),
            "eq9_p90_when_wrong": np.quantile(thr, 0.9), "margin_wrong_when_needed_pct": 100 * np.mean(noisy)}


def run_period(args: tuple[str, str]) -> list[dict]:
    folder, period = args
    x = load(Path(folder) / f"terceirizados{period}.xlsx")
    x["hourly"] = x.pay / x.hours
    median = x.hourly.median()
    y = x.groupby([*CELL, "supplier"], as_index=False).agg(hourly=("hourly", "median"), cost=("cost", "median"))
    cells = [(k[0], d.hourly.to_numpy(), d.cost.to_numpy()) for k, d in y.groupby(CELL)
             if len(d) > 1 and d.hourly.max() > d.hourly.min() * (1 + TOL)]
    return [{"period": PERIODS[period], "low_pay_line": name,
             "median_suppliers": float(np.median([len(c[1]) for c in cells])),
             **compare(cells, share * median, np.random.default_rng(SEED))} for name, share in LINES.items()]


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    with ProcessPoolExecutor(3) as pool:
        rows = [r for part in pool.map(run_period, [(sys.argv[1], p) for p in PERIODS]) for r in part]
    df = pd.DataFrame(rows)
    df = df.round({c: 1 for c in df if c.endswith("_pct")} | {"mean_regret": 4, "eq9_median_when_wrong": 3, "eq9_p90_when_wrong": 3})
    df.to_csv(OUT, index=False)
    print(df.T.to_string())


if __name__ == "__main__":
    main()
