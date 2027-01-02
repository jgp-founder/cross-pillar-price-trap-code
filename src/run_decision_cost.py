"""What it costs a buyer to wait for a clear lead, two own-operations shares, and freight (Online Resource 1, Sections S2.6, S8, S10.4, S10.5).

  decide      always choosing the first-ranked bidder on scaled-up data, the two-standard-error rule with a fallback to the cheapest
              bidder when no lead is clear, and always choosing the cheapest: errors and regret over all cases
  two_shares  one own-operations share used for both scores, or each score's own share (pairs from EXIOBASE, exact data)
  freight     spending alone (Tier 1) by cost weight and own share, in the full simulation with and without freight
  weight      the three choices of "decide" by cost weight, also with improvements halved, and how often the first-ranked bidder is the cheapest
  shared      the three choices when one unknown error is shared by all of a bidder's lines in a score
  supplier_upstream  cradle-to-gate data in which the supplier's upstream impacts carry a share of its price premium (own operations exact,
              true upstream impacts equal)
  upstream_rises  the three choices when true upstream impacts rise with a bidder's price, which the buyer does not know
  line_spread  the three choices by how unequal the lines are (SD of log line impact), and the share of clear leads that are wrong
  pay_linked_fills  the three fills at 50% coverage with the pay-linked profiles (mean of the four product groups), by noise and own share
  no_social   no bidder has social data and emissions are exact: a neutral social score or one from spending, by how price relates to performance
Draws, scores and functions are those of run_scale_up_limits.py. Writes data/sim_decision_cost.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_lcsa_smaa_simulation as sim  # noqa: E402
from run_award_limits import BANDS, RULE  # noqa: E402
from run_fill_comparison import judge  # noqa: E402
from run_pay_profiles import pay_limits, profile_set  # noqa: E402
from run_scale_up_limits import MAIN, N, correlated_profiles, direct_share_simulated, noisy, precision, random_profiles, score  # noqa: E402


def main() -> None:
    rows, new = [], lambda k: np.random.default_rng(sim.SEED + k)

    def add(test, profiles, setting, method, wrong, regret, **more):
        rows.append({"test": test, "profiles": profiles, "setting": setting, "method": method, "wrong_choice_pct": round(float(wrong), 2),
                     "mean_regret": round(float(regret), 4), **{k: round(float(v), 1) for k, v in more.items()}})

    w = sim.sample_stakeholder_weights(new(101), N, "Global_Simplex")
    row = np.arange(N)
    sets = {"main": MAIN, "random": random_profiles(new(213))}
    half = {f"{k}, improvements halved": (p[0] / 2, p[1] / 2, p[2]) for k, p in sets.items()}
    linked = {f"correlation {rho:+.1f}": correlated_profiles(new(221), rho) for rho in (-0.9, -0.5, 0.5)}

    def decide(name, prof, setting, documented=10, line_sd=0.10, theta=1.0, sd=0.0, bands=False, test="decide", shared=0.0, **other):
        who = {}
        precision(w, prof, documented, 40, line_sd, new(214), theta=theta, upstream_sd=sd, rng_more=new(219), shared=shared, rng_shared=new(223), who=who, **other)
        p = who["picks"]
        first, cheap, truth, clear = p["first"], p["cheapest"], p["truth"], p[RULE if sd else "2 standard errors"]
        best, dear = truth.argmin(1), first != cheap
        every = np.ones(N, bool)
        for lo, hi in BANDS if test == "weight" else ((0.0, 1.0), *(((0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.0)) if bands else ())):
            m = (w[:, 1] >= lo) & (w[:, 1] <= hi) if bands or test == "weight" else every
            label = setting + (f", cost weight {lo:.1f}-{hi:.1f}" if (lo, hi) != (0.0, 1.0) else "")
            for method, pick in (("always rank", first), ("2 standard errors, else the cheapest", np.where(clear, first, cheap)), ("always the cheapest", cheap)):
                more = {"awards_made_pct": 100 * clear[m].mean()} if method.startswith("2") else {}
                if method == "always rank":
                    d = dear & m
                    more = {"dearer_pick_not_best_pct": 100 * (first != best)[d].mean(), "dearer_pick_worse_than_cheapest_pct": 100 * (truth[row, first] > truth[row, cheap])[d].mean()}
                if test != "decide" and method == "always rank":
                    more = {"first_is_cheapest_pct": 100 * (first == cheap)[m].mean()}
                if test == "line_spread" and method.startswith("2"):
                    more |= {"clear_leads_wrong_pct": 100 * (first != best)[m & clear].mean()}
                add(test, name, label, method, 100 * (pick != best)[m].mean(), (truth[row, pick] - truth.min(1))[m].mean(), **more)

    for name, prof in sets.items():
        for m in (3, 5, 10, 20):
            for line_sd in (0.10, 0.20):
                decide(name, prof, f"{m} of 40 lines, cuts SD {100 * line_sd:.0f} points", m, line_sd, bands=m == 10 and line_sd == 0.10)
        for theta, sd in ((0.2, 0.02), (0.2, 0.05), (0.2, 0.10), (0.5, 0.02), (0.5, 0.05), (0.5, 0.10)):
            decide(name, prof, f"10 of 40 lines, own share {theta:.0%}, upstream SD {sd:.0%}", theta=theta, sd=sd, bands=(theta, sd) == (0.2, 0.05))
        for theta in ((0.15, 0.48), (0.48, 0.15)):  # packaging in the main region, and the reverse
            decide(name, prof, f"10 of 40 lines, own share {theta[0]:.0%} of emissions and {theta[1]:.0%} of hours, upstream SD 5%", theta=theta, sd=0.05)
    for name, prof in {**half, **linked}.items():
        decide(name, prof, "10 of 40 lines, cuts SD 10 points")
        decide(name, prof, "3 of 40 lines, cuts SD 20 points", 3, 0.20)
        decide(name, prof, "10 of 40 lines, own share 20%, upstream SD 5%", theta=0.2, sd=0.05)

    pairs = pd.read_csv(sim.DATA_DIR / "exiobase_2023_leontief_theta1.csv")[["theta1_ghg", "theta1_slca"]].dropna()
    gap = (pairs.theta1_ghg - pairs.theta1_slca).abs()
    print(f"{len(pairs)} sectors: median shares {pairs.median().round(3).tolist()}, median difference {gap.median():.3f}, above 0.10 in {100 * (gap > 0.1).mean():.1f}%, "
          f"rank correlation {pairs.rank().corr().iloc[0, 1]:.2f}")
    t = pairs[((pairs >= 0) & (pairs <= 1)).all(axis=1)].to_numpy()
    t = t[new(222).integers(0, len(t), N)]
    for name, (a, b, pi) in sets.items():
        true = score(w, 1 - t[:, :1] * a, 1 - t[:, 1:] * b, pi)
        for method, (x, y) in {"mean of the two shares": (t.mean(1, keepdims=True),) * 2, "emissions share for both": (t[:, :1],) * 2, "each score's own share": (t[:, :1], t[:, 1:])}.items():
            add("two_shares", name, "pairs of shares from EXIOBASE sectors, exact data", method, *judge(w, score(w, 1 - x * a, 1 - y * b, pi), true))

    exio = pd.read_csv(sim.EXIO_CSV)
    limits, keep = pay_limits(exio), {k: v["freight_wedge_range"] for k, v in sim.ARCHETYPES.items()}
    try:
        for method, size in (("with freight", 1.0), ("without freight", 0.0)):
            for k, v in sim.ARCHETYPES.items():
                v["freight_wedge_range"] = tuple(size * x for x in keep[k])
            for name in ("main", "pay_linked"):
                draws = {}
                direct_share_simulated(name, exio, limits, (0.2, 0.5, 1.0), draws=draws)
                for theta, parts in draws.items():
                    cost, wrong, regret = (np.concatenate(x) for x in zip(*parts))
                    for lo, hi in (*BANDS, (0.0, 1.0)):
                        m = (cost >= lo) & (cost <= hi)
                        add("freight", name, f"own share {theta:.0%}, cost weight {lo:.1f}-{hi:.1f}", method, 100 * wrong[m].mean(), regret[m].mean())
    finally:
        for k, v in sim.ARCHETYPES.items():
            v["freight_wedge_range"] = keep[k]

    for name, (a, b, pi) in {**sets, **linked}.items():
        a, b, pi = (np.broadcast_to(x, (N, 5)) for x in (a, b, pi))
        true = score(w, 1 - a, 1 - b, pi)
        for method, social in (("social score from spending", 1 + pi), ("neutral social score", np.ones((N, 5)))):
            add("no_social", name, "emissions exact, no social data", method, *judge(w, score(w, 1 - a, social, pi), true))

    for name, prof in {**sets, **half}.items():
        decide(name, prof, "10 of 40 lines", test="weight")
        decide(name, prof, "10 of 40 lines, own share 20%, upstream SD 5%", theta=0.2, sd=0.05, test="weight")
    for name, prof in {**sets, **linked}.items():
        for size in (0.05, 0.10, 0.15, 0.20, 0.30):
            decide(name, prof, f"10 of 40 lines, shared error {size:.0%}", test="shared", shared=size)
    for name, (a, b, pi) in {**sets, **linked}.items():
        for theta in (0.2, 0.5):
            true = score(w, 1 - theta * a, 1 - theta * b, pi)
            for k in (0.0, 0.25, 0.5, 1.0):
                up = (1 - theta) * k * pi
                add("supplier_upstream", name, f"own share {theta:.0%}, upstream impacts carry {k:.0%} of the premium", "rank on cradle-to-gate data",
                    *judge(w, score(w, 1 - theta * a + up, 1 - theta * b + up, pi), true))

    for name, prof in sets.items():
        for theta in (0.2, 0.5):
            for k in (0.25, 0.5, 1.0):
                decide(name, prof, f"10 of 40 lines, own share {theta:.0%}, upstream SD 5%, true upstream rises by {k:.0%} of the premium", theta=theta, sd=0.05,
                       test="upstream_rises", link=-k)
        for m in (10, 20):
            for spread in (0.5, 1.0, 1.5, 2.0):
                decide(name, prof, f"{m} of 40 lines, SD of log line impact {spread}", m, test="line_spread", spread=spread)
    z = new(224).standard_normal((2, N, 5))
    for theta in (1.0, 0.2):
        for sd in (0.04, 0.10, 0.15, 0.20):
            parts = []
            for a in sim.ARCHETYPES:
                own = profile_set("pay_linked", limits[a])
                parts.append(noisy(w, tuple(np.array([[s[i] for s in own]]) for i in (2, 3, 4)), 0.5, sd, z, theta))
            for f in parts[0]:
                add("pay_linked_fills", "pay_linked", f"50% coverage, own share {theta:.0%}, noise {sd:.0%} at full coverage", f, *np.mean([p[f] for p in parts], axis=0))

    df = pd.DataFrame(rows)
    df.to_csv(sim.DATA_DIR / "sim_decision_cost.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 90, "display.max_rows", 500)
    for test, d in df.groupby("test", sort=False):
        d = d.assign(v=d.wrong_choice_pct.map("{:.1f}".format) + " (" + d.mean_regret.map("{:.4f}".format) + ")")
        print(test, d.pivot_table(index=["profiles", "setting"], columns="method", values="v", aggfunc="first", sort=False).to_string(), sep="\n")


if __name__ == "__main__":
    main()
