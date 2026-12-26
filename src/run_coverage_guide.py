"""Coverage threshold by number of bidders, and the worked three-bid example (Section 4.1; Online Resource 1, S12).

Bidder number: independent random profiles (improvements -30% to +50%, premiums -12% to +18%, all weights).
Worked example: improvements are known only as ranges. For a candidate t, the largest threshold over the ranges occurs
with t at the low end and every rival at the high end, because each ratio falls with t's improvements and rises with
the rival's. If t is no longer best there, the ranges cannot settle the ranking at any coverage.
Writes data/sim_bidder_number.csv and data/worked_example_coverage.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_lcsa_smaa_simulation as sim  # noqa: E402
from prove_propositions import selection_thresholds  # noqa: E402

BIDDERS = [2, 3, 5, 8, 12]
N_SETS = 20_000
WEIGHTS = np.array([[0.3, 0.4, 0.3]])  # w_E, w_C, w_S
# bid: premium, (low, high) emission cut, (low, high) cut in hours at risk of low pay
BIDS = {"A": (0.00, (-0.10, 0.10), (-0.10, 0.10)),
        "B": (0.10, (0.25, 0.35), (0.20, 0.40)),
        "C": (0.04, (0.00, 0.10), (0.00, 0.10))}


def bidder_number() -> pd.DataFrame:
    rng = np.random.default_rng(sim.SEED + 107)
    rows = []
    for j in BIDDERS:
        t = {"spend": [], "neutral": []}
        for _ in range(N_SETS):
            alpha, beta, pi = rng.uniform(-0.30, 0.50, j), rng.uniform(-0.30, 0.50, j), rng.uniform(-0.12, 0.18, j)
            w = rng.dirichlet([1.0, 1.0, 1.0])[None, :]
            for key in t:
                t[key].append(selection_thresholds(w, alpha, beta, pi, key)[1][0])
        rows.append({"bidders": j, "random_sets": N_SETS,
                     **{f"{k}_{n}": round(float(np.quantile(v, q)), 3) for k, v in t.items()
                        for n, q in (("median", 0.5), ("p90", 0.9))}})
    return pd.DataFrame(rows)


def worked_example(bids: dict, label: str) -> list[dict]:
    names, pi = list(bids), np.array([b[0] for b in bids.values()])
    low, high = (np.array([[b[k][e] for b in bids.values()] for k in (1, 2)]) for e in (0, 1))
    mid = (low + high) / 2
    t = int(selection_thresholds(WEIGHTS, *mid, pi)[0][0])
    worst = high.copy()
    worst[:, t] = low[:, t]
    rows = []
    for fallback in ("spend", "neutral"):
        best, p = selection_thresholds(WEIGHTS, *worst, pi, fallback)
        settled = int(best[0]) == t
        rows.append({"case": label, "uncovered_lines": fallback, "candidate": names[t],
                     "threshold_midpoints": round(float(selection_thresholds(WEIGHTS, *mid, pi, fallback)[1][0]), 3),
                     "settled_by_ranges": settled, "largest_threshold": round(float(p[0]), 3) if settled else None})
    return rows


def main() -> None:
    df = bidder_number()
    df.to_csv(sim.DATA_DIR / "sim_bidder_number.csv", index=False)
    print(df.to_string(index=False))
    wide = {**BIDS, "B": (0.10, (0.25, 0.35), (0.05, 0.40))}
    ex = pd.DataFrame(worked_example(BIDS, "ranges as stated") + worked_example(wide, "B social cut 5% to 40%"))
    ex.to_csv(sim.DATA_DIR / "worked_example_coverage.csv", index=False)
    print(ex.to_string(index=False))


if __name__ == "__main__":
    main()
