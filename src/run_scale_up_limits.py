"""Limits of scaling up a supplier's own documented lines (Eq. 10; Online Resource 1, Section S10).

  averages   errors in the sector averages of the lines, which the buyer uses for every fill; also the mean of the bidders'
             own documented impacts in place of a sector average
  noise      coverage by measurement noise, for the five main profiles and for random profiles
  precision  a rule that ranks bidders only if the first beats every rival by a multiple of the standard error of the score gap
  boundary   exact data on suppliers' own operations read as data on the whole product, by direct share
  direct     suppliers' cuts apply to their own operations only, a share of the product's impact, and the rest is at the sector
             average: wrong choices from spending alone in the full simulation of Table 2, and the three fills at low coverage
  premium    noisy data for random profiles whose prices rise or fall with performance (copula of run_scope_checks.py)
  silent     one bidder sends no social data, for random profiles
  choice     bidders with the worst social scores choose silence and receive the worst documented score
  backfire   complete footprints and spend-based social scores (as in run_backfire_check.py) for the pay-linked profiles
  upstream   the own-operations rule theta * (1 - cut) + 1 - theta when upstream impacts differ between suppliers
  outsourced the same rule when an unrecorded part of each supplier's own work is done by others at the sector average
  shared     the precision rule when all lines of a bidder carry one common error, with and without that error in the standard error
  award      the precision rule when data cover own operations only and upstream impacts differ, with and without the upstream variance
  line_size  the precision rule with the largest lines in place of random ones, when a bidder's cuts may follow line size
  together   the three fills when own operations are a share of the impact, upstream impacts differ and data are noisy, all at once
  scale      supplier social measure equal to kappa times the sector scale, exact data, divided by the sector average or the bidders' mean
  example    a worked example with two bids and five documented lines of ten (illustrative inputs)
Truth and choices use the scores of run_fill_comparison.py: S2 = 1, no freight, tax or jitter, except "backfire", which uses the
full simulation, and the "itemized amounts" rows of "direct". Writes data/sim_scale_up_limits.csv and data/worked_example_scale_up.csv.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_lcsa_smaa_simulation as sim  # noqa: E402
from run_fill_comparison import FILLS, judge  # noqa: E402
from run_pay_profiles import REGIMES, pay_limits, profile_set  # noqa: E402

N, LINES, SPREAD = 50_000, 20, 0.5
MAIN = tuple(np.array([s[i] for s in sim.SUPPLIERS])[None, :] for i in (2, 3, 4))


def random_profiles(rng, n=N):
    """Improvements from -30% to +50% and premiums from -12% to +18%, all independent (as in run_claim_limits.py)."""
    return rng.uniform(-0.3, 0.5, (n, 5)), rng.uniform(-0.3, 0.5, (n, 5)), rng.uniform(-0.12, 0.18, (n, 5))


def correlated_profiles(rng, rho, n=N):
    """Random profiles whose premium has a latent correlation rho with the mean of the two improvements (as in run_scope_checks.py)."""
    za, zb, ze = rng.standard_normal((3, n, 5))
    cdf = np.vectorize(NormalDist().cdf, otypes=[float])
    return (-0.3 + 0.8 * cdf(za), -0.3 + 0.8 * cdf(zb),
            -0.12 + 0.30 * cdf(rho * (za + zb) / np.sqrt(2) + np.sqrt(1 - rho**2) * ze))


def score(w, e, s, pi):
    return w[:, [0]] * e + w[:, [1]] * (1 + pi) + w[:, [2]] * s


def average_errors(w, sd, same, line_sd, rng, common=0.0):
    """Half of the lines documented exactly; the buyer's sector averages carry log-normal errors."""
    n, pi = len(w), MAIN[2]
    d = np.broadcast_to(rng.random((n, 1 if same else 5, LINES)).argsort(2).argsort(2) < LINES // 2, (n, 5, LINES))
    true, seen = [], {k: [] for k in (*FILLS, "bidders_mean")}
    for cut in MAIN[:2]:
        base = np.exp(SPREAD * rng.standard_normal((n, 1, LINES)))
        base /= base.mean(2, keepdims=True)
        used = base * np.exp(sd * rng.standard_normal((n, 1, LINES))) * (1 + common)
        impact = base * (1 - cut[:, :, None] - line_sd * rng.standard_normal((n, 5, LINES)))
        own, rest = (d * impact).sum(2), (~d * used).sum(2)
        true.append(impact.mean(2))
        # all fills are put on the buyer's scale: the sector average of the whole order, as the buyer sees it
        whole = used.sum(2)
        seen["spend"].append((own + rest * (1 + pi)) / whole)
        seen["neutral"].append((own + rest) / whole)
        seen["own_lines"].append(own / (d * used).sum(2))
        seen["bidders_mean"].append(own / own.mean(1, keepdims=True))
    return {k: judge(w, score(w, *v, pi), score(w, *true, pi)) for k, v in seen.items() if same or k != "bidders_mean"}


def noisy(w, prof, p, sd, z, theta=1.0):
    alpha, beta, pi = prof
    e, s = (theta * (1 - c) * np.exp(sd / np.sqrt(p) * x) + 1 - theta for c, x in zip((alpha, beta), z))
    true = score(w, 1 - theta * alpha, 1 - theta * beta, pi)
    fill = {"spend": 1 + pi, "neutral": 1.0}
    return {k: judge(w, score(w, e, s, pi) if k == "own_lines" else score(w, p * e + (1 - p) * fill[k], p * s + (1 - p) * fill[k], pi), true)
            for k in FILLS}


def precision(w, prof, documented, lines, line_sd, rng, average_sd=0.0, shared=0.0, rng_shared=None,
              theta=1.0, upstream_sd=0.0, assumed_sd=None, slope=0.0, largest=False, rng_more=None,
              link=0.0, joint=False, who=None, spread=SPREAD):
    """Wrong choices with no rule and among the awards made when the first must beat every rival by k standard errors.

    The buyer chooses the lines. The standard error is the usual linearised one for a ratio, applied to the difference of two
    bidders' scores, with the finite-population correction 1 - documented/lines. `shared` is the log-normal SD of one error per
    bidder and score, common to all its lines; the last rule adds its variance, taken as known, to the sampling variance.
    With `theta` below 1 the lines describe own operations only and the buyer sets upstream impacts at the sector average; they
    truly differ by `upstream_sd`, and the last rule adds the variance for `assumed_sd` (by default the true SD). `slope` is the
    SD between bidders of the change in the cut per SD of log line impact; `largest` documents the largest lines.
    `link` lowers a bidder's true upstream impact by that share of its price premium, which the buyer does not know; `joint` gives both
    scores the same upstream difference and adds its variance as such. A dict passed as `who` is filled, per rule, with the share of
    awards that go to the cheapest bidder, of cases in which a dearer bidder is truly best, and of these that it is awarded; under
    "picks" it receives the first-ranked and the cheapest bidder, the true scores and, per rule, whether an award is made.
    `theta` may be a pair: own operations' share of emissions and of the social burden. `spread` is the SD of log line impact.
    """
    n, pi = len(w), prof[2]
    ratio, resid, true, extra = [], 0.0, [], 0.0
    assumed = upstream_sd if assumed_sd is None else assumed_sd
    common = rng_more.standard_normal((n, 5)) if joint else None
    shares = theta if isinstance(theta, tuple) else (theta, theta)
    for cut, weight, theta in zip(prof[:2], (w[:, [0], None], w[:, [2], None]), shares):
        base = np.exp(spread * rng.standard_normal((n, 1, lines)))
        impact = base * (1 - cut[:, :, None] - line_sd * rng.standard_normal((n, 5, lines)))
        if slope:
            impact = impact - base * slope * rng_more.standard_normal((n, 5, 1)) * np.log(base) / spread
        whole = impact.sum(2) / base.sum(2)
        if upstream_sd:
            whole = theta * whole + (1 - theta) * (1 + upstream_sd * (common if joint else rng_more.standard_normal((n, 5))) - link * pi)
        elif theta < 1:
            whole = theta * whole + 1 - theta
        true.append(whole)
        if largest:
            order = np.argsort(-base, axis=2)
            base, impact = np.take_along_axis(base, order, 2), np.take_along_axis(impact, order, 2)
        if shared:
            impact = impact * np.exp(shared * rng_shared.standard_normal((n, 5, 1)))
        b, x = (base * np.exp(average_sd * rng.standard_normal(base.shape)))[..., :documented], impact[..., :documented]  # lines are exchangeable
        r = x.sum(2) / b.sum(2)
        ratio.append(r if theta == 1 else theta * r + 1 - theta)
        extra = extra + (weight[:, :, 0] * shared * r) ** 2 + (weight[:, :, 0] * (1 - theta) * assumed) ** 2
        resid = resid + theta * weight * (x - r[:, :, None] * b) / b.sum(2, keepdims=True)
    seen, truth, row = score(w, *ratio, pi), score(w, *true, pi), np.arange(n)
    pick = seen.argmin(1)
    gap = seen - seen[row, pick][:, None]
    diff = resid - resid[row, pick][:, None, :]
    se = np.sqrt(documented * (1 - documented / lines) * diff.var(2, ddof=1))
    wrong = pick != truth.argmin(1)
    out = {"no rule": (100 * wrong.mean(), 100.0)}
    rules = [(1, se, "1 standard error"), (2, se, "2 standard errors")]
    if shared:
        rules.append((2, np.sqrt(se**2 + extra + extra[row, pick][:, None]), "2 standard errors with the shared error"))
    if assumed:
        both = np.broadcast_to(((w[:, [0]] * (1 - shares[0]) + w[:, [2]] * (1 - shares[1])) * assumed) ** 2 if joint else extra, gap.shape)
        rules.append((2, np.sqrt(se**2 + both + both[row, pick][:, None]), "2 standard errors with the upstream variance"))
    for k, size, label in rules:
        rival = np.ones_like(gap, bool)
        rival[row, pick] = False
        clear = ((gap > k * size) | ~rival).all(1)
        out[label] = (100 * wrong[clear].mean(), 100 * clear.mean())
        if who is not None:
            cheapest, best = np.broadcast_to(pi, gap.shape).argmin(1), truth.argmin(1)
            dearer = best != cheapest
            who.setdefault("picks", {"first": pick, "cheapest": cheapest, "truth": truth})[label] = clear
            who[label] = (100 * (pick == cheapest)[clear].mean(), 100 * dearer.mean(), 100 * (clear & ~wrong)[dearer].mean())
    return out


def own_operations_rule(w, prof, theta, upstream_sd, outsourced, rng):
    """Exact data on own operations, upstream taken at the sector average. Returns spending alone and the rule."""
    alpha, beta, pi = prof
    up = 1 + upstream_sd * rng.standard_normal((2, len(w), 5))
    q = outsourced * rng.random((len(w), 5))
    true, seen = zip(*((theta * ((1 - q) * (1 - c) + q) + (1 - theta) * u, theta * (1 - q) * (1 - c) + 1 - theta) for c, u in zip((alpha, beta), up)))
    truth, price = score(w, *true, pi), np.broadcast_to(1 + pi, up[0].shape)
    return {"spend": judge(w, price, truth), "rule": judge(w, score(w, *seen, pi), truth)}


def together(w, prof, p, theta, upstream_sd, sd, rng):
    """Own operations are a share theta of the impact, true upstream impacts differ, and the noise of own data grows as coverage falls."""
    pi = prof[2]
    fill, true, seen = {"spend": 1 + pi, "neutral": 1.0}, [], {k: [] for k in ("spending alone", *FILLS)}
    for c in prof[:2]:
        true.append(theta * (1 - c) + (1 - theta) * (1 + upstream_sd * rng.standard_normal((len(w), 5))))
        own = theta * (1 - c) * np.exp(sd / np.sqrt(p) * rng.standard_normal((len(w), 5))) + 1 - theta
        for k in FILLS:
            seen[k].append(own if k == "own_lines" else p * own + (1 - p) * fill[k])
        seen["spending alone"].append(np.broadcast_to(1 + pi, own.shape))
    return {k: judge(w, score(w, *v, pi), score(w, *true, pi)) for k, v in seen.items()}


def scale_mismatch(w, prof, kappa):
    alpha, beta, pi = prof
    true = score(w, 1 - alpha, 1 - beta, pi)
    e, s = 1 - alpha, kappa * (1 - beta)
    return {"own_lines": judge(w, score(w, e, s, pi), true),
            "bidders_mean_social": judge(w, score(w, e, s / s.mean(1, keepdims=True), pi), true)}


def silent(w, prof, rng):
    alpha, beta, pi = prof
    row, i = np.arange(len(w)), rng.integers(0, 5, len(w))
    true, known = score(w, 1 - alpha, 1 - beta, pi), w[:, [0]] * (1 - alpha) + w[:, [1]] * (1 + pi)
    others = 1 - beta.copy()
    others[row, i] = -np.inf
    worst = 1 - beta.copy()
    worst[row, i] = others.max(1)
    out = true.copy()
    out[row, i] = np.inf
    return {"neutral for every bidder": judge(w, known + w[:, [2]], true),
            "worst documented score": judge(w, known + w[:, [2]] * worst, true), "left out": judge(w, out, true)}


def silent_by_choice(w, prof, movers):
    """The `movers` bidders with the worst social scores stay silent and get the worst score that is still documented.

    The worst documented bidder never scores worse by falling silent, because it then gets the next-worst score. With four of five
    bidders silent, all five carry the best bidder's score, which is a neutral score.
    """
    alpha, beta, pi = (np.broadcast_to(x, (len(w), 5)) for x in prof)
    social = 1 - beta
    worst_documented = -np.sort(-social, axis=1)[:, [movers]]
    return judge(w, score(w, 1 - alpha, np.minimum(social, worst_documented), pi), score(w, 1 - alpha, social, pi))


def backfire():
    exio, keep, rows = pd.read_csv(sim.EXIO_CSV), sim.SUPPLIERS, []
    limits = pay_limits(exio)
    try:
        for name in ("main", "pay_linked"):
            rng = np.random.default_rng(sim.SEED)
            for arch in sim.ARCHETYPES:
                sim.SUPPLIERS = profile_set(name, limits[arch])
                mats = sim.simulate_archetype(rng, exio, "WA", arch, n_trials=5_000, tier05_acc=0.88, pQ_override=1.0, pL_override=0.0)
                w = sim.sample_stakeholder_weights(rng, 5_000, "Worker_MSME_Advocate")
                env, cost, social = mats["Tier2_UBL_Quantity"]
                best = sim.evaluate_smaa_winners(*mats["Truth"], w)
                for k, s in (("spend", social), ("neutral", np.ones_like(social))):
                    pick = sim.evaluate_smaa_winners(env, cost, s, w)
                    rows.append((name, arch, k, 100 * np.mean(pick >= 2), 100 * np.mean(best >= 2), 100 * np.mean(pick != best)))
    finally:
        sim.SUPPLIERS = keep
    return pd.DataFrame(rows, columns=["profiles", "group", "fill", "improved", "improved_true", "wrong"])


def direct_share_simulated(name, exio, limits, shares, cut_scale=1.0, draws=None):
    """Itemized amounts (Tier 1) in the full simulation when a supplier's own operations are only a share of the product's impact.

    Cuts and random supplier variation apply to the own-operations share; the rest is at the sector average, and freight is unchanged.
    The random sequence is that of the main run, so a share of 1 gives the all-weights rates of Table 2.
    `cut_scale` multiplies all cuts; a dict passed as `draws` receives the cost weight, error and regret of every draw, by share.
    """
    keep, rng, out = sim.SUPPLIERS, np.random.default_rng(sim.SEED), {t: [] for t in shares}
    try:
        for arch, cfg in sim.ARCHETYPES.items():
            sim.SUPPLIERS, twin = [(i, n, cut_scale * a, cut_scale * b, p) for i, n, a, b, p in profile_set(name, limits[arch])], copy.deepcopy(rng)
            mats = sim.simulate_archetype(rng, exio, "WA", arch, n_trials=5_000, tier05_acc=0.88)
            sim.SUPPLIERS = [(i, n, 1.0, 1.0, p) for i, n, _, _, p in sim.SUPPLIERS]  # no own impact: only freight is left
            freight = sim.simulate_archetype(twin, exio, "WA", arch, n_trials=5_000, tier05_acc=0.88)["Truth"]
            sector = sim.get_sector_params(exio, "WA", cfg["exio_sector"])
            e, c, h = mats["Truth"]
            for regime in REGIMES:
                w = sim.sample_stakeholder_weights(rng, 5_000, regime)
                if regime != "Global_Simplex":
                    continue  # drawn only to keep the random sequence of the main run
                pick = sim.evaluate_smaa_winners(*mats["Tier1_UBL_Monetary"], w)
                for t in shares:
                    whole = (t * e + (1 - t) * (10_000 * sector["ghg"] + freight[0]), c, t * h + (1 - t) * (10_000 * sector["slca"] + freight[2]))
                    true = sum(w[:, [k]] * m / m[:, [1]] for k, m in enumerate(whole))
                    out[t].append(judge_pick(pick, true))
                    if draws is not None:
                        draws.setdefault(t, []).append((w[:, 1], pick != true.argmin(1), true[np.arange(len(true)), pick] - true.min(1)))
    finally:
        sim.SUPPLIERS = keep
    return {t: np.mean(v, axis=0) for t, v in out.items()}


def judge_pick(pick, true):
    return 100 * np.mean(pick != true.argmin(1)), np.mean(true[np.arange(len(true)), pick] - true.min(1))


def worked_example() -> pd.DataFrame:
    """Two bids for ten lines; the buyer asks for data on lines 1-5. Sector averages are quantity times a factor per unit."""
    avg = {"E": np.array([4000.0, 2500, 1500, 1200, 800]), "H": np.array([120.0, 200, 80, 60, 40])}
    bids = {"A": (100.0, [4300.0, 2400, 1700, 1150, 850], [125.0, 190, 95, 60, 40]),
            "B": (110.0, [3000.0, 1600, 1150, 750, 600], [80.0, 150, 50, 45, 30])}
    w, rows, z = {"E": 0.3, "C": 0.4, "H": 0.3}, [], {}
    mean_h = {k: np.mean([np.sum(bids[b][i]) for b in bids]) for i, k in ((1, "E"), (2, "H"))}
    for name, (price, e, h) in bids.items():
        ratio, z[name] = {}, 0.0
        for key, x in (("E", np.array(e)), ("H", np.array(h))):
            b = avg[key]
            ratio[key] = x.sum() / b.sum()
            z[name] = z[name] + w[key] * (x - ratio[key] * b) / b.sum()
        rows.append({"bid": name, "price_eur": price, "emissions_kg": sum(e), "hours": sum(h),
                     "emissions_ratio": ratio["E"], "hours_ratio": ratio["H"],
                     "score": w["E"] * ratio["E"] + w["C"] * price / 100 + w["H"] * ratio["H"],
                     "score_with_bidders_mean": w["E"] * sum(e) / mean_h["E"] + w["C"] * price / 100 + w["H"] * sum(h) / mean_h["H"]})
    d = z["A"] - z["B"]
    df = pd.DataFrame(rows)
    df["gap"] = df.score.max() - df.score.min()
    df["standard_error_of_gap"] = float(np.sqrt(5 * (1 - 5 / 10) * d.var(ddof=1)))
    return df.round(4)


def main() -> None:
    rows = []

    def add(test, profiles, setting, method, wrong, regret=np.nan, decided=np.nan):
        rows.append({"test": test, "profiles": profiles, "setting": setting, "method": method, "wrong_choice_pct": round(wrong, 2),
                     "mean_regret": round(regret, 4), "awards_made_pct": round(decided, 1)})

    w = sim.sample_stakeholder_weights(np.random.default_rng(sim.SEED + 101), N, "Global_Simplex")
    for line_sd in (0.0, 0.10):
        for same in (True, False):
            for sd, common in ((0.0, 0.0), (0.1, 0.0), (0.2, 0.0), (0.3, 0.0), (0.5, 0.0), (0.0, 0.5)):
                label = f"{'same' if same else 'different'} lines, cuts SD {line_sd:.2f}, " + ("all averages 50% too high" if common else f"error {sd:.0%}")
                for k, r in average_errors(w, sd, same, line_sd, np.random.default_rng(sim.SEED + 211), common).items():
                    add("averages", "main", label, k, *r)
    z = np.random.default_rng(sim.SEED + 212).standard_normal((2, N, 5))
    rand = random_profiles(np.random.default_rng(sim.SEED + 213))
    for name, prof in (("main", MAIN), ("random", rand)):
        for p in (0.05, 0.10, 0.25, 0.50, 0.75):
            for sd in (0.04, 0.10, 0.20):
                for k, r in noisy(w, prof, p, sd, z).items():
                    add("noise", name, f"{p:.0%} coverage, {sd:.0%} noise", k, *r)
        for m in (3, 5, 10, 20):
            for label, sd, avg in (("cuts SD 10 points", 0.10, 0.0), ("cuts SD 20 points", 0.20, 0.0), ("cuts SD 20 points, averages 20% wrong", 0.20, 0.2)):
                for k, (wrong, decided) in precision(w, prof, m, 40, sd, np.random.default_rng(sim.SEED + 214), avg).items():
                    add("precision", name, f"{m} of 40 lines, {label}", k, wrong, decided=decided)
        alpha, beta, pi = prof
        for theta in (0.1, 0.2, 0.5, 0.8, 1.0):
            true = score(w, 1 - theta * alpha, 1 - theta * beta, pi)
            add("boundary", name, f"direct share {theta:.0%}", "own operations read as the whole product", *judge(w, score(w, 1 - alpha, 1 - beta, pi), true))
    exio = pd.read_csv(sim.EXIO_CSV)
    limits = pay_limits(exio)
    for name in ("main", "pay_linked"):
        for theta, r in direct_share_simulated(name, exio, limits, (0.1, 0.2, 0.5, 0.8, 1.0)).items():
            add("direct", name, f"direct share {theta:.0%}", "itemized amounts", *r)
    for theta in (0.2, 0.5, 1.0):
        for p in (0.25, 0.50):
            for k, r in noisy(w, MAIN, p, 0.04, z, theta).items():
                add("direct", "main", f"direct share {theta:.0%}, {p:.0%} coverage, 4% noise", k, *r)
    for rho in (-0.9, -0.5, 0.0, 0.5):
        prof = correlated_profiles(np.random.default_rng(sim.SEED + 216), rho)
        for p in (0.25, 0.50):
            for sd in (0.04, 0.10, 0.20):
                for k, r in noisy(w, prof, p, sd, z).items():
                    add("premium", f"random, correlation {rho:+.1f}", f"{p:.0%} coverage, {sd:.0%} noise", k, *r)
    for k, r in silent(w, rand, np.random.default_rng(sim.SEED + 215)).items():
        add("silent", "random", "one bidder sends no social data", k, *r)
    for name, prof in (("main", MAIN), ("random", rand)):
        for movers in range(5):
            add("choice", name, f"{movers} worst bidders silent", "worst documented score", *silent_by_choice(w, prof, movers))
    for name, prof in (("main", MAIN), ("random", rand)):
        for theta in (0.2, 0.5, 0.8):
            for sd in (0.05, 0.10, 0.20):
                for k, r in own_operations_rule(w, prof, theta, sd, 0.0, np.random.default_rng(sim.SEED + 217)).items():
                    add("upstream", name, f"direct share {theta:.0%}, upstream SD {sd:.0%}", k, *r)
            for most in (0.25, 0.50):
                for k, r in own_operations_rule(w, prof, theta, 0.0, most, np.random.default_rng(sim.SEED + 217)).items():
                    add("outsourced", name, f"direct share {theta:.0%}, up to {most:.0%} of own work outsourced", k, *r)
        for m in (10, 20):
            for sd in (0.10, 0.20):
                for shared in (0.05, 0.10):
                    for k, (wrong, decided) in precision(w, prof, m, 40, sd, np.random.default_rng(sim.SEED + 214), 0.0, shared,
                                                         np.random.default_rng(sim.SEED + 218)).items():
                        add("shared", name, f"{m} of 40 lines, cuts SD {100 * sd:.0f} points, shared error {shared:.0%}", k, wrong, decided=decided)
        for kappa in (0.5, 0.8, 1.0, 1.2, 1.5, 2.0):
            for k, r in scale_mismatch(w, prof, kappa).items():
                add("scale", name, f"kappa {kappa}", k, *r)
    for name, prof in (("main", MAIN), ("random", rand)):
        new = lambda k: np.random.default_rng(sim.SEED + k)  # noqa: E731
        for theta in (0.2, 0.5, 0.8):
            for true_sd, assumed in ((0.0, None), (0.02, None), (0.05, None), (0.10, None), (0.10, 0.05)):
                label = f"direct share {theta:.0%}, upstream SD {true_sd:.0%}" + (f", assumed {assumed:.0%}" if assumed else "")
                for k, (wrong, decided) in precision(w, prof, 10, 40, 0.10, new(214), theta=theta, upstream_sd=true_sd,
                                                     assumed_sd=assumed, rng_more=new(219)).items():
                    add("award", name, label, k, wrong, decided=decided)
        for slope in (0.0, 0.10):
            for largest in (False, True):
                for k, (wrong, decided) in precision(w, prof, 10, 40, 0.10, new(214), slope=slope, largest=largest, rng_more=new(219)).items():
                    add("line_size", name, f"slope {100 * slope:.0f} points, {'largest' if largest else 'random'} lines", k, wrong, decided=decided)
        for theta, up, sd in ((0.2, 0.0, 0.04), (0.2, 0.05, 0.04), (0.2, 0.05, 0.10), (0.2, 0.10, 0.10), (0.5, 0.05, 0.10)):
            for k, r in together(w, prof, 0.50, theta, up, sd, new(220)).items():
                add("together", name, f"50% coverage, direct share {theta:.0%}, upstream SD {up:.0%}, noise {sd:.0%}", k, *r)
    b = backfire()
    for (name, fill), d in b.groupby(["profiles", "fill"], sort=False):
        add("backfire", name, f"worker-focused weights; improved supplier chosen in {d.improved.mean():.1f}%, truly best in {d.improved_true.mean():.1f}%",
            fill, d.wrong.mean())
    df = pd.DataFrame(rows)
    exact = df[(df.test == "averages") & df.setting.str.endswith("cuts SD 0.00, error 0%") & (df.method == "own_lines")]
    assert len(exact) == 2 and (exact.wrong_choice_pct == 0).all(), "exact averages and equal cuts must return the true choice"
    df.to_csv(sim.DATA_DIR / "sim_scale_up_limits.csv", index=False)
    ex = worked_example()
    ex.to_csv(sim.DATA_DIR / "worked_example_scale_up.csv", index=False)
    print(ex.to_string(index=False))
    df["v"] = df.wrong_choice_pct.map("{:.1f}".format) + np.where(df.awards_made_pct.notna(), " of " + df.awards_made_pct.astype(str), "")
    for t, d in df.groupby("test", sort=False):
        print(t, d.pivot_table(index=["profiles", "setting"], columns="method", values="v", aggfunc="first", sort=False).to_string(), sep="\n")


if __name__ == "__main__":
    main()
