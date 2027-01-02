"""Who wins under the award rule, and how the main rates move with cost weight and the size of the improvements
(Online Resource 1, Sections S8 and S10).

  lines        who wins under the two-standard-error rule, by the number of documented lines (settings of test "precision")
  who          the two-standard-error rule with the upstream variance: awards to the cheapest bidder, and how often a dearer bidder
               that is truly best receives the award; also with all lines documented
  linked       the same rule when dearer bidders also have lower upstream impacts, or when both scores share one upstream difference
  order_size   ten documented lines in orders of 20 to 400 lines
  cost_share   spending alone (Tier 1) in the full simulation, by cost weight and by the share of own operations in the impact
  improvement  spending alone (Tier 1) in the full simulation when all improvements are smaller
  fill_weight  the three fills by cost weight
  fill_improvement  the three fills when all improvements are half as large
Draws, scores and functions are those of run_scale_up_limits.py. Writes data/sim_award_limits.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_lcsa_smaa_simulation as sim  # noqa: E402
from run_fill_comparison import FILLS  # noqa: E402
from run_pay_profiles import pay_limits  # noqa: E402
from run_scale_up_limits import MAIN, N, direct_share_simulated, noisy, precision, random_profiles, together  # noqa: E402

BANDS = ((0.0, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.0))
RULE = "2 standard errors with the upstream variance"


def main() -> None:
    rows = []

    def add(test, profiles, setting, method, wrong, regret=np.nan, decided=np.nan, who=(np.nan,) * 3, draws=N):
        rows.append({"test": test, "profiles": profiles, "setting": setting, "method": method, "draws": draws,
                     "wrong_choice_pct": round(float(wrong), 2), "mean_regret": round(float(regret), 4), "awards_made_pct": round(float(decided), 1),
                     "awards_to_cheapest_pct": round(float(who[0]), 1), "dearer_truly_best_pct": round(float(who[1]), 1),
                     "dearer_best_awarded_pct": round(float(who[2]), 1)})

    new = lambda k: np.random.default_rng(sim.SEED + k)  # noqa: E731
    w = sim.sample_stakeholder_weights(new(101), N, "Global_Simplex")
    sets = (("main", MAIN), ("random", random_profiles(new(213))))

    def rule(test, name, prof, setting, lines=40, documented=10, sd=0.0, label=None, line_sd=0.10, **kw):
        who = {}
        out = precision(w, prof, documented, lines, line_sd, new(214), upstream_sd=sd, rng_more=new(219), who=who, **kw)
        label = label or (RULE if sd else "2 standard errors")
        add(test, name, setting, label, *(out[label][0], np.nan, out[label][1]), who=who[label])

    for name, prof in sets:
        for m in (3, 5, 10, 20):
            for line_sd in (0.10, 0.20):
                rule("lines", name, prof, f"{m} of 40 lines, cuts SD {100 * line_sd:.0f} points", documented=m, line_sd=line_sd)
        for theta, sd in ((1.0, 0.0), (0.8, 0.05), (0.5, 0.02), (0.5, 0.05), (0.2, 0.0), (0.2, 0.02), (0.2, 0.05)):
            rule("who", name, prof, f"direct share {theta:.0%}, upstream SD {sd:.0%}", theta=theta, sd=sd)
        rule("who", name, prof, "direct share 20%, upstream SD 5%", theta=0.2, sd=0.05, label="2 standard errors")
        rule("who", name, prof, "direct share 20%, upstream SD 5%, all lines documented", theta=0.2, sd=0.05, documented=40)
        for theta in (0.2, 0.5):
            for link in (0.25, 0.5):
                rule("linked", name, prof, f"direct share {theta:.0%}, upstream SD 5%, upstream lower by {link:.2f} of the premium",
                     theta=theta, sd=0.05, link=link)
            rule("linked", name, prof, f"direct share {theta:.0%}, upstream SD 5%, same upstream difference in both scores", theta=theta, sd=0.05, joint=True)
        for lines in (20, 40, 100, 400):
            rule("order_size", name, prof, f"10 of {lines} lines", lines=lines)

    exio = pd.read_csv(sim.EXIO_CSV)
    limits = pay_limits(exio)
    for name in ("main", "pay_linked"):
        draws = {}
        direct_share_simulated(name, exio, limits, (0.2, 0.5, 1.0), draws=draws)
        for theta, parts in draws.items():
            cost, wrong, regret = (np.concatenate(x) for x in zip(*parts))
            for lo, hi in (*BANDS, (0.0, 1.0)):
                m = (cost >= lo) & (cost <= hi)
                add("cost_share", name, f"direct share {theta:.0%}, cost weight {lo:.1f}-{hi:.1f}", "itemized amounts", 100 * wrong[m].mean(), regret[m].mean(), draws=int(m.sum()))
        for size in (0.75, 0.5, 0.25):
            for theta, r in direct_share_simulated(name, exio, limits, (0.2, 1.0), cut_scale=size).items():
                add("improvement", name, f"improvements x {size}, direct share {theta:.0%}", "itemized amounts", *r, draws=20_000)

    z = new(212).standard_normal((2, N, 5))
    for name, prof in sets:
        for theta in (1.0, 0.5, 0.2):
            for lo, hi in BANDS:
                m = (w[:, 1] >= lo) & (w[:, 1] <= hi)
                part = tuple(np.broadcast_to(x, (N, 5))[m] for x in prof)
                for k, r in noisy(w[m], part, 0.50, 0.04, z[:, m], theta).items():
                    add("fill_weight", name, f"50% coverage, 4% noise, direct share {theta:.0%}, cost weight {lo:.1f}-{hi:.1f}", k, *r, draws=int(m.sum()))
        half = (prof[0] / 2, prof[1] / 2, prof[2])
        for sd in (0.04, 0.10, 0.20):
            for k, r in noisy(w, half, 0.50, sd, z).items():
                add("fill_improvement", name, f"improvements halved, 50% coverage, noise {sd:.0%}", k, *r)
        for k, r in together(w, half, 0.50, 0.2, 0.05, 0.10, new(220)).items():
            if k in FILLS:
                add("fill_improvement", name, "improvements halved, 50% coverage, direct share 20%, upstream SD 5%, noise 10%", k, *r)

    df = pd.DataFrame(rows)
    df.to_csv(sim.DATA_DIR / "sim_award_limits.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 90)
    for t, d in df.groupby("test", sort=False):
        print(t, d.drop(columns="test").dropna(axis=1, how="all").to_string(index=False), sep="\n")


if __name__ == "__main__":
    main()
