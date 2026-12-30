"""Symbolic proofs of Propositions 1 to 4 using SymPy.

Writes machine-verified algebraic identities and threshold formulas to:
  data/symbolic_proofs_verified.json
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]

OUT_PATH = ROOT / "data" / "symbolic_proofs_verified.json"


def selection_threshold(w: np.ndarray, alpha: np.ndarray, beta: np.ndarray, pi: np.ndarray) -> tuple[int, float]:
    """Truly best supplier t and the coverage above which the blended estimate also picks it.
    w = (w_E, w_C, w_S); arrays hold one entry per supplier (baseline-relative alpha, beta, pi)."""
    B = w[0] * (alpha + pi) + w[2] * (beta + pi)
    t = int(np.argmin(1.0 + pi - B))
    cheaper = pi < pi[t]
    if not cheaper.any():
        return t, 0.0
    return t, float(np.max((pi[t] - pi[cheaper]) / (B[t] - B[cheaper])))


def selection_thresholds(w: np.ndarray, alpha: np.ndarray, beta: np.ndarray, pi: np.ndarray,
                         fallback: str = "spend") -> tuple[np.ndarray, np.ndarray]:
    """Vectorized over weight draws w (n, 3): truly best supplier and coverage threshold for two ways of scoring
    uncovered lines. "spend": price times a sector factor, Eq. (9). "neutral": the same sector-average value for
    every bidder, blended ratio p(1 - x_j) + (1 - p), so U_j(p) = const + w_C*pi_j - p*(w_E*alpha_j + w_S*beta_j)."""
    gain = w[:, [0]] * alpha + w[:, [2]] * beta
    cost = w[:, [1]] * pi
    best = (cost - gain).argmin(axis=1)
    row = np.arange(len(w))
    if fallback == "spend":
        level, slope = np.broadcast_to(pi, gain.shape), gain + (w[:, [0]] + w[:, [2]]) * pi
    elif fallback == "neutral":
        level, slope = cost, gain
    else:
        raise ValueError(fallback)
    cheaper = pi[None, :] < pi[best][:, None]
    num = level[row, best][:, None] - level
    den = slope[row, best][:, None] - slope
    ratio = np.divide(num, den, out=np.zeros_like(gain), where=cheaper & (num > 0))
    return best, ratio.max(axis=1)


def verify_neutral_threshold(n: int = 20_000, seed: int = 20261126 + 7) -> dict[str, int]:
    """Brute-force check of the neutral-score threshold, and of agreement with Eq. (9) for the spend fallback."""
    rng = np.random.default_rng(seed)
    checked = failures = 0
    for _ in range(n):
        J = int(rng.integers(2, 9))
        alpha, beta = rng.uniform(-0.6, 0.9, J), rng.uniform(-0.6, 0.9, J)
        pi = rng.uniform(-0.4, 0.6, J)
        w = rng.dirichlet([1.0, 1.0, 1.0])
        t, p_sel = (x[0] for x in selection_thresholds(w[None, :], alpha, beta, pi, "neutral"))
        t9, p9 = (x[0] for x in selection_thresholds(w[None, :], alpha, beta, pi, "spend"))
        assert (t9, round(float(p9), 9)) == (lambda r: (r[0], round(r[1], 9)))(selection_threshold(w, alpha, beta, pi))
        for p_try in (float(rng.uniform()), min(1.0, p_sel + 1e-6), max(0.0, p_sel - 1e-6), 1.0):
            if abs(p_try - p_sel) < 1e-9 or p_try == 0.0:
                continue
            U = (w[0] * (p_try * (1 - alpha) + 1 - p_try) + w[1] * (1 + pi) + w[2] * (p_try * (1 - beta) + 1 - p_try))
            checked += 1
            failures += (int(np.argmin(U)) == t) != (p_try > p_sel)
    assert failures == 0, failures
    return {"random_supplier_sets": n, "coverage_checks": checked, "failures": int(failures)}


def verify_selection_threshold(n: int = 20_000, seed: int = 20261126) -> dict[str, int]:
    """Brute-force check of the iff on random supplier sets: the estimate picks t at coverage p
    exactly when p exceeds the threshold (draws within 1e-9 of the threshold are skipped)."""
    rng = np.random.default_rng(seed)
    checked = failures = 0
    for _ in range(n):
        J = int(rng.integers(2, 9))
        alpha, beta = rng.uniform(-0.6, 0.9, J), rng.uniform(-0.6, 0.9, J)
        pi = rng.uniform(-0.4, 0.6, J)
        w = rng.dirichlet([1.0, 1.0, 1.0])
        t, p_sel = selection_threshold(w, alpha, beta, pi)
        for p_try in (float(rng.uniform()), min(1.0, p_sel + 1e-6), max(0.0, p_sel - 1e-6), 1.0):
            if abs(p_try - p_sel) < 1e-9:
                continue
            U = 1.0 + pi - p_try * (w[0] * (alpha + pi) + w[2] * (beta + pi))
            picks_t = int(np.argmin(U)) == t
            checked += 1
            failures += picks_t != (p_try > p_sel)
    assert failures == 0, failures
    return {"random_supplier_sets": n, "coverage_checks": checked, "failures": int(failures)}


def picks_best_split(w: np.ndarray, alpha: np.ndarray, beta: np.ndarray, pi: np.ndarray, p_q: np.ndarray,
                     p_l: np.ndarray, fallback: str = "spend") -> tuple[np.ndarray, np.ndarray]:
    """Eq. (10), coverage p_q of emissions and p_l of social data (n,): truly best supplier t, and whether the estimate
    picks it, i.e. whether p_q*w_E*(dE) + p_l*w_S*(dS) exceeds the cost gap to t against every rival, cheaper or dearer."""
    best = (w[:, [1]] * pi - w[:, [0]] * alpha - w[:, [2]] * beta).argmin(axis=1)
    spend = fallback == "spend"
    gain = p_q[:, None] * w[:, [0]] * (alpha + spend * pi) + p_l[:, None] * w[:, [2]] * (beta + spend * pi)
    level = np.broadcast_to(pi, gain.shape) if spend else w[:, [1]] * pi
    row = np.arange(len(w))
    margin = (gain[row, best][:, None] - gain) - (level[row, best][:, None] - level)
    margin[row, best] = np.inf
    return best, (margin > 0).all(axis=1)


def verify_split_condition(n: int = 20_000, seed: int = 20261126 + 9) -> dict[str, int]:
    """Brute-force check of Eq. (10) on random supplier sets with different emissions and social coverage, for both
    ways of scoring uncovered lines; of its agreement with Eq. (9) at equal coverage; and of two tempting shortcuts."""
    rng = np.random.default_rng(seed)
    failures = equal_failures = cheaper_only = smaller_met = smaller_wrong = 0
    for _ in range(n):
        J = int(rng.integers(2, 9))
        alpha, beta = rng.uniform(-0.6, 0.9, J), rng.uniform(-0.6, 0.9, J)
        pi, w, (q, l) = rng.uniform(-0.4, 0.6, J), rng.dirichlet([1.0, 1.0, 1.0])[None, :], rng.uniform(size=2)
        for fallback in ("spend", "neutral"):
            u = 1 + pi if fallback == "spend" else np.ones(J)
            U = (w[0, 0] * (q * (1 - alpha) + (1 - q) * u) + w[0, 1] * (1 + pi) + w[0, 2] * (l * (1 - beta) + (1 - l) * u))
            t, ok = (x[0] for x in picks_best_split(w, alpha, beta, pi, np.array([q]), np.array([l]), fallback))
            failures += bool(ok) != (int(np.argmin(U)) == t)
            threshold = selection_thresholds(w, alpha, beta, pi, fallback)[1][0]
            same = picks_best_split(w, alpha, beta, pi, np.array([q]), np.array([q]), fallback)[1][0]
            equal_failures += bool(same) != (q > threshold)
            if fallback == "spend":
                keep = (pi < pi[t]) | (np.arange(J) == t)
                sub = picks_best_split(w, alpha[keep], beta[keep], pi[keep], np.array([q]), np.array([l]))[1][0]
                cheaper_only += bool(sub) != bool(ok)
                if min(q, l) > threshold:
                    smaller_met += 1
                    smaller_wrong += not ok
    assert failures == equal_failures == 0, (failures, equal_failures)
    return {"random_supplier_sets": n, "failures": int(failures), "equal_coverage_disagreements_with_eq9": int(equal_failures),
            "wrong_if_only_cheaper_rivals_checked": int(cheaper_only),
            "sets_where_smaller_share_meets_eq9": int(smaller_met), "of_which_wrong_choice": int(smaller_wrong)}


def verify_own_lines(n: int = 20_000, seed: int = 20261230) -> dict[str, int]:
    """Proposition 4 on random orders: products differ in sector-average impact, every bidder documents its own random
    lines, and each bidder shows the same cut on all its lines. Dividing documented impact by the sector-average impact
    of the same lines must pick the truly best supplier; dividing by the documented share of spend need not."""
    rng = np.random.default_rng(seed)
    failures = share_failures = 0
    for _ in range(n):
        J, L = int(rng.integers(2, 9)), int(rng.integers(2, 21))
        cuts, pi = rng.uniform(-0.6, 0.9, (2, J)), rng.uniform(-0.4, 0.6, J)
        w = rng.dirichlet([1.0, 1.0, 1.0])
        spend = rng.dirichlet(np.ones(L))  # line shares of the order at sector-average prices
        base = spend * np.exp(rng.standard_normal((2, L)))  # sector-average emissions and social burden of each line
        documented = rng.random((2, J, L)) < rng.uniform(0.1, 1.0, (2, J, 1))
        documented[..., 0] |= ~documented.any(axis=2)
        own = (documented * base[:, None, :]).sum(axis=2) * (1 - cuts)
        same_lines = own / (documented * base[:, None, :]).sum(axis=2)
        by_share = own / base.sum(axis=1)[:, None] / (documented * spend).sum(axis=2)
        best = int(np.argmin(w[0] * (1 - cuts[0]) + w[1] * (1 + pi) + w[2] * (1 - cuts[1])))
        pick, pick_share = (int(np.argmin(w[0] * x[0] + w[1] * (1 + pi) + w[2] * x[1])) for x in (same_lines, by_share))
        failures += pick != best
        share_failures += pick_share != best
    assert failures == 0, failures
    return {"random_supplier_sets": n, "failures": int(failures), "wrong_if_divided_by_share_of_spend": int(share_failures)}


def main() -> None:
    # Fundamental positive parameters
    Q, P0 = sp.symbols("Q P_0", positive=True)
    e_k, s_k = sp.symbols("e_k s_k", positive=True)  # True physical intensity per unit Q in sector k
    pi = sp.Symbol("pi", positive=True)              # Ethical / low-carbon unit-price premium (> 0)
    tau_b, tau_f = sp.symbols("tau_b tau_f", nonnegative=True)  # Bundled tax/freight/margin wedges
    alpha = sp.Symbol("alpha", positive=True)        # Physical environmental abatement fraction in (0, 1)
    beta = sp.Symbol("beta", positive=True)          # Social risk-hour reduction fraction in (0, 1)

    # Weights on the 3-pillar simplex (cost/impact minimization convention: lower score = better)
    w_E, w_C, w_S = sp.symbols("w_E w_C w_S", nonnegative=True)

    # Sector-average MRIO intensity per basic-price monetary unit:
    # If average basic price in sector k is P0, then MRIO multiplier per currency unit is e_mrio = e_k / P0, s_mrio = s_k / P0
    e_mrio = e_k / P0
    s_mrio = s_k / P0

    # Ground-truth 3-pillar impacts for Q physical units (net basic acquisition cost in LCC for clean comparison, or incl. wedges)
    E_true_base = Q * e_k
    E_true_fair = Q * (1 - alpha) * e_k

    S_true_base = Q * s_k
    S_true_fair = Q * (1 - beta) * s_k

    C_true_base = Q * P0
    C_true_fair = Q * (1 + pi) * P0

    # -------------------------------------------------------------------------
    # PROPOSITION 1: Cross-Pillar Dominance Inversion under Spend-Based LCSA
    # -------------------------------------------------------------------------
    # Under Tier 0 (gross spend G_j = Q * P0 * (1 + pi_j) * (1 + tau_j)) or Tier 1 (basic-price spend S_basic = Q * P0 * (1 + pi_j)):
    # Let us prove Tier 1 first (even AFTER perfect tax/freight unbundling tau_f = tau_b = 0!):
    S_basic_base = Q * P0
    S_basic_fair = Q * P0 * (1 + pi)

    E_hat_t1_base = sp.simplify(S_basic_base * e_mrio)
    E_hat_t1_fair = sp.simplify(S_basic_fair * e_mrio)

    S_hat_t1_base = sp.simplify(S_basic_base * s_mrio)
    S_hat_t1_fair = sp.simplify(S_basic_fair * s_mrio)

    C_hat_t1_base = S_basic_base
    C_hat_t1_fair = S_basic_fair

    ratio_E_t1 = sp.simplify(E_hat_t1_fair / E_hat_t1_base)
    ratio_S_t1 = sp.simplify(S_hat_t1_fair / S_hat_t1_base)
    ratio_C_t1 = sp.simplify(C_hat_t1_fair / C_hat_t1_base)

    assert ratio_E_t1 == 1 + pi
    assert ratio_S_t1 == 1 + pi
    assert ratio_C_t1 == 1 + pi

    # Multiplicative distortion ratios relative to ground truth:
    bias_factor_E = sp.simplify((E_hat_t1_fair / E_hat_t1_base) / (E_true_fair / E_true_base))
    bias_factor_S = sp.simplify((S_hat_t1_fair / S_hat_t1_base) / (S_true_fair / S_true_base))

    # Weighted-sum disutility difference (Fair minus Base; positive => Fair looks worse => Base wins)
    # Using scale-invariant normalized scores u_i = X_i / X_base (or min-max on pair {base, fair}):
    # On any strictly increasing per-pillar normalization g_m(.), since X_hat_fair > X_hat_base in ALL 3 pillars:
    delta_disutility_t1 = sp.simplify(
        w_E * (E_hat_t1_fair / E_hat_t1_base - 1)
        + w_C * (C_hat_t1_fair / C_hat_t1_base - 1)
        + w_S * (S_hat_t1_fair / S_hat_t1_base - 1)
    )
    # On simplex w_E + w_C + w_S = 1:
    delta_disutility_t1_simplex = sp.simplify(delta_disutility_t1.subs(w_E + w_C + w_S, 1))
    # Even simpler: factor pi out:
    delta_disutility_t1_factored = sp.factor(delta_disutility_t1)

    # Also check general Tier 0 with unequal multiplicative tax/freight wedges tau_f, tau_b:
    ratio_all_t0 = sp.simplify((1 + pi) * (1 + tau_f) / (1 + tau_b))

    # Ground-truth weighted disutility difference (Fair minus Base, normalized to Base = 1):
    # Fair beats Base in truth iff delta_true < 0:
    delta_true = sp.simplify(
        w_E * (E_true_fair / E_true_base - 1)
        + w_C * (C_true_fair / C_true_base - 1)
        + w_S * (S_true_fair / S_true_base - 1)
    )
    # i.e., -w_E*alpha + w_C*pi - w_S*beta < 0  <=>  pi < (w_E*alpha + w_S*beta)/w_C
    pi_star_true = sp.solve(sp.Eq(delta_true, 0), pi)[0]

    # -------------------------------------------------------------------------
    # PROPOSITION 2: Asymmetric Partial Remediation (Tier 2: Physical Quantity Q
    # present for E-LCA, but S-LCA remains spend-based)
    # -------------------------------------------------------------------------
    # Under Tier 2 with supplier/product-class physical E-LCA factor (1 - alpha_hat)*e_k (or exact alpha):
    E_hat_t2_base = Q * e_k
    E_hat_t2_fair = Q * (1 - alpha) * e_k
    S_hat_t2_base = S_hat_t1_base
    S_hat_t2_fair = S_hat_t1_fair  # Still (1 + pi) * Q * s_k!

    delta_t2 = sp.simplify(
        w_E * (E_hat_t2_fair / E_hat_t2_base - 1)
        + w_C * (C_hat_t1_fair / C_hat_t1_base - 1)
        + w_S * (S_hat_t2_fair / S_hat_t2_base - 1)
    )
    # Fair wins under Tier 2 iff -w_E*alpha + (w_C + w_S)*pi < 0:
    pi_star_t2 = sp.solve(sp.Eq(delta_t2, 0), pi)[0]

    # Notice the shrinkage of maximum tolerable price premium!
    # True tolerable premium: pi < (w_E*alpha + w_S*beta) / w_C
    # Tier 2 tolerable premium: pi < (w_E*alpha) / (w_C + w_S)
    # Wedge of FALSE rejection (where Fair is truly optimal but Tier 2 rejects Fair):
    false_rejection_width = sp.simplify(pi_star_true - pi_star_t2)
    # Corollary 1 (Social-Weighting Backfire under Tier 2):
    # Differentiate pi_star_t2 = alpha*w_E / (1 - w_E) on simplex w_C + w_S = 1 - w_E?
    # Even stronger: holding w_E/w_C ratio fixed (say w_E = k * w_C, with w_E + w_C + w_S = 1 => w_C = (1 - w_S)/(1 + k)):
    k_ec = sp.Symbol("k_ec", positive=True)
    pi_star_t2_of_wS = sp.simplify(pi_star_t2.subs({w_E: k_ec * (1 - w_S) / (1 + k_ec), w_C: (1 - w_S) / (1 + k_ec)}))
    dpi_t2_dwS = sp.simplify(sp.diff(pi_star_t2_of_wS, w_S))
    assert sp.simplify(dpi_t2_dwS + alpha * k_ec * (1 + k_ec) / (1 + k_ec * w_S) ** 2) == 0

    # -------------------------------------------------------------------------
    # PROPOSITION 3: Partial Schema Completeness (p_Q, p_L) in Multi-Line Procurement
    # -------------------------------------------------------------------------
    p_Q, p_L = sp.symbols("p_Q p_L", nonnegative=True)  # Share of spend with valid physical unitCode & labor/wage field
    # Expected relative estimated impacts for Fair relative to Base when fraction p_Q has physical E-LCA
    # and (1 - p_Q) falls back to spend-based E-LCA; fraction p_L has activity S-LCA and (1 - p_L) falls back to spend-based S-LCA:
    rel_E_partial = sp.simplify(p_Q * (1 - alpha) + (1 - p_Q) * (1 + pi))
    rel_S_partial = sp.simplify(p_L * (1 - beta) + (1 - p_L) * (1 + pi))
    rel_C_partial = 1 + pi

    delta_partial = sp.expand(
        w_E * (rel_E_partial - 1) + w_C * (rel_C_partial - 1) + w_S * (rel_S_partial - 1)
    )
    # Condition for Fair to beat Base (delta_partial < 0):
    # Solve for minimum symmetric completeness p* when p_Q = p_L = p (using w_E + w_C + w_S = 1):
    p = sp.Symbol("p", nonnegative=True)
    delta_sym = sp.simplify(delta_partial.subs({p_Q: p, p_L: p, w_C: 1 - w_E - w_S}))
    p_star_sym = sp.simplify(sp.solve(sp.Eq(delta_sym, 0), p)[0])

    # Also solve minimum p_L* given p_Q = 1 (full physical quantity UBL, partial social attestation):
    delta_given_pQ1 = sp.simplify(delta_partial.subs({p_Q: 1}))
    p_L_star_given_pQ1 = sp.simplify(sp.solve(sp.Eq(delta_given_pQ1, 0), p_L)[0])

    # Also solve minimum p_Q* needed just to make estimated E_fair < E_base (environmental directionality flip):
    p_Q_flip_E = sp.simplify(sp.solve(sp.Eq(rel_E_partial, 1), p_Q)[0])
    p_L_flip_S = sp.simplify(sp.solve(sp.Eq(rel_S_partial, 1), p_L)[0])

    # -------------------------------------------------------------------------
    # PROPOSITION 3(b): several suppliers (common coverage p, accurate covered data)
    # U_j(p) = (1 + pi_j) - p * B_j, with B_j = w_E (alpha_j + pi_j) + w_S (beta_j + pi_j)
    # -------------------------------------------------------------------------
    w_C3 = 1 - w_E - w_S
    pi_j, al_j, be_j = sp.symbols("pi_j alpha_j beta_j", real=True)
    pi_t, al_t, be_t = sp.symbols("pi_t alpha_t beta_t", real=True)

    def _blended(pi_x, al_x, be_x):
        return (
            w_E * (p * (1 - al_x) + (1 - p) * (1 + pi_x))
            + w_C3 * (1 + pi_x)
            + w_S * (p * (1 - be_x) + (1 - p) * (1 + pi_x))
        )

    B_j = w_E * (al_j + pi_j) + w_S * (be_j + pi_j)
    B_t = w_E * (al_t + pi_t) + w_S * (be_t + pi_t)
    assert sp.expand(_blended(pi_j, al_j, be_j) - ((1 + pi_j) - p * B_j)) == 0
    gap = sp.expand(_blended(pi_j, al_j, be_j) - _blended(pi_t, al_t, be_t))
    assert sp.expand(gap - (p * (B_t - B_j) - (pi_t - pi_j))) == 0
    selection_checks = verify_selection_threshold()

    # Different coverage of emissions (p_Q) and social data (p_L): Eq. (10)
    def _split(pi_x, al_x, be_x):
        return (w_E * (p_Q * (1 - al_x) + (1 - p_Q) * (1 + pi_x)) + w_C3 * (1 + pi_x)
                + w_S * (p_L * (1 - be_x) + (1 - p_L) * (1 + pi_x)))

    split_gap = _split(pi_j, al_j, be_j) - _split(pi_t, al_t, be_t)
    dE, dS = (al_t + pi_t) - (al_j + pi_j), (be_t + pi_t) - (be_j + pi_j)
    assert sp.expand(split_gap - (p_Q * w_E * dE + p_L * w_S * dS - (pi_t - pi_j))) == 0
    split_checks = verify_split_condition()

    # -------------------------------------------------------------------------
    # PROPOSITION 4: scaling up each supplier's own documented lines (Eq. 11), and the product-mix condition
    # -------------------------------------------------------------------------
    # Documented and undocumented lines have sector-average impacts b_D and b_U and hold shares p and 1 - p of spend.
    b_D, b_U = sp.symbols("b_D b_U", positive=True)
    own_lines_ratio = sp.simplify(b_D * (1 - alpha) / b_D)
    assert sp.simplify(own_lines_ratio - (1 - alpha)) == 0
    # Dividing by the share of spend instead leaves the ratio x of the documented lines' impact per euro to the order's.
    mix = (b_D / p) / (b_D + b_U)
    share_ratio = sp.simplify(b_D * (1 - alpha) / (b_D + b_U) / p)
    assert sp.simplify(share_ratio - mix * (1 - alpha)) == 0
    # Filling undocumented lines from spending with each line's own factor gives Eq. (8)'s blend with p read as the
    # documented share of the order's sector-average impact.
    share_of_impact = b_D / (b_D + b_U)
    line_fill = (b_D * (1 - alpha) + b_U * (1 + pi)) / (b_D + b_U)
    assert sp.simplify(line_fill - (share_of_impact * (1 - alpha) + (1 - share_of_impact) * (1 + pi))) == 0
    # One factor per euro for the undocumented lines and the same documented lines for all: Eq. (8) with x*alpha and y*beta.
    x_E, y_S = sp.symbols("x y", positive=True)
    mixed_gap = (w_E * p * x_E * ((1 - alpha) - 1) + w_S * p * y_S * ((1 - beta) - 1)
                 + (w_E + w_S) * (1 - p) * pi + w_C3 * pi)
    assert sp.expand(mixed_gap - (pi - p * (w_E * (x_E * alpha + pi) + w_S * (y_S * beta + pi)))) == 0
    own_lines_checks = verify_own_lines()

    # -------------------------------------------------------------------------
    # EXTENSIONS: Rank-1 Matrix Collapse, SMAA Inversion Identity,
    # Tier 0/0.5 Masking Threshold & Precision-Inversion Paradox, Cross-Sector Boundary
    # -------------------------------------------------------------------------
    # A. Rank-1 collinearity of the 3 x J Tier 1 normalized decision matrix
    pi_1, pi_2, pi_3 = sp.symbols("pi_1 pi_2 pi_3", real=True)
    # 3 suppliers with positive price factors f_j = 1 + pi_j > 0
    f1, f2, f3 = sp.symbols("f_1 f_2 f_3", positive=True)
    E_row = sp.Matrix([[Q * P0 * f1 * e_mrio, Q * P0 * f2 * e_mrio, Q * P0 * f3 * e_mrio]])
    C_row = sp.Matrix([[Q * P0 * f1, Q * P0 * f2, Q * P0 * f3]])
    S_row = sp.Matrix([[Q * P0 * f1 * s_mrio, Q * P0 * f2 * s_mrio, Q * P0 * f3 * s_mrio]])

    # 1) Baseline-ratio normalization (relative to supplier 2)
    U_ratio = sp.Matrix.vstack(
        E_row / E_row[0, 1],
        C_row / C_row[0, 1],
        S_row / S_row[0, 1],
    )
    assert U_ratio.rank() == 1

    # 2) Min-max normalization (f_1 < f_2 < f_3, normalizing each row to [0, 1])
    def _minmax(row: sp.Matrix) -> sp.Matrix:
        return sp.Matrix([[sp.simplify((row[0, j] - row[0, 0]) / (row[0, 2] - row[0, 0])) for j in range(3)]])

    U_minmax = sp.Matrix.vstack(_minmax(E_row), _minmax(C_row), _minmax(S_row))
    assert U_minmax.rank() == 1

    # 3) Euclidean vector normalization (TOPSIS normalization)
    def _vecnorm(row: sp.Matrix) -> sp.Matrix:
        denom = sp.sqrt(sum(row[0, j] ** 2 for j in range(3)))
        return sp.Matrix([[sp.simplify(row[0, j] / denom) for j in range(3)]])

    U_vec = sp.Matrix.vstack(_vecnorm(E_row), _vecnorm(C_row), _vecnorm(S_row))
    assert U_vec.rank() == 1

    # B. Exact SMAA inversion identity:
    # Since Tier 1 selects S_cheapest with probability 1 across the entire weight simplex,
    # Inv_Tier1 = Pr(j*_true != S_cheapest) = 1 - b1_true(S_cheapest)
    b1_true_cheapest = sp.Symbol("b1_true_cheapest", nonnegative=True)
    inv_tier1_identity = sp.simplify(1 - b1_true_cheapest)

    # C. Exact Tier 0 / Tier 0.5 masking threshold & Precision-Inversion Paradox
    rho_base, rho_fair = sp.symbols("rho_base rho_fair", positive=True)
    tau_base_m, tau_fair_m = sp.symbols("tau_base tau_fair", nonnegative=True)
    # Multiplicative tax/freight wedge formulation: G_j = Q * P0 * (1 + pi_j) * (1 + tau_j)
    M_t0_base = Q * P0 * (1 + tau_base_m) * rho_base * e_mrio
    M_t0_fair = Q * P0 * (1 + pi) * (1 + tau_fair_m) * rho_fair * e_mrio
    mask_ratio_lhs = sp.simplify((rho_base / rho_fair) * ((1 + tau_base_m) / (1 + tau_fair_m)))
    # Verify M_t0_fair / M_t0_base < 1 iff mask_ratio_lhs > 1 + pi
    ratio_t0_m = sp.simplify(M_t0_fair / M_t0_base)
    assert sp.simplify(ratio_t0_m - (1 + pi) / mask_ratio_lhs) == 0

    # AI classifier accuracy a in [0, 1]: probability both suppliers are mapped to true sector is a^2,
    # so discordant sector assignment probability is bounded by P_discord <= 1 - a^2
    a_acc = sp.Symbol("a", nonnegative=True)
    p_discord_upper = 1 - a_acc ** 2
    dp_discord_da = sp.diff(p_discord_upper, a_acc)
    lim_p_discord_a1 = sp.limit(p_discord_upper, a_acc, 1)
    assert lim_p_discord_a1 == 0
    assert sp.simplify(dp_discord_da + 2 * a_acc) == 0

    # D. Cross-sector substitution boundary conditions (supplier switches to cleaner sector k' with e_kp):
    e_k_prime = sp.Symbol("e_kp", positive=True)
    # Directional sign flip (E_hat_fair < E_hat_base): (1 + pi) * e_kp < e_k  <=> e_kp / e_k < 1 / (1 + pi)
    # No understatement of abatement ((1 + pi) * e_kp < (1 - alpha) * e_k) <=> e_kp / e_k < (1 - alpha) / (1 + pi)
    cross_sector_sign_bound = sp.simplify(1 / (1 + pi))
    cross_sector_true_bound = sp.simplify((1 - alpha) / (1 + pi))
    assert sp.simplify((1 + pi) * cross_sector_true_bound - (1 - alpha)) == 0

    # E. Arbitrary K-indicator generalization (e.g., K = 6: GHG, Blue Water, Energy, Material, LCC, S-LCA):
    # Expanding spend-driven LCSA from 3 pillars to K >= 3 environmental/economic/social indicators
    # still collapses the K x J normalized decision matrix to exact rank 1!
    m_wat, m_ene, m_mat = sp.symbols("m_wat m_ene m_mat", positive=True)
    K_rows_raw = sp.Matrix([
        [Q * P0 * f1 * e_mrio, Q * P0 * f2 * e_mrio, Q * P0 * f3 * e_mrio],
        [Q * P0 * f1 * m_wat,  Q * P0 * f2 * m_wat,  Q * P0 * f3 * m_wat],
        [Q * P0 * f1 * m_ene,  Q * P0 * f2 * m_ene,  Q * P0 * f3 * m_ene],
        [Q * P0 * f1 * m_mat,  Q * P0 * f2 * m_mat,  Q * P0 * f3 * m_mat],
        [Q * P0 * f1,          Q * P0 * f2,          Q * P0 * f3],
        [Q * P0 * f1 * s_mrio, Q * P0 * f2 * s_mrio, Q * P0 * f3 * s_mrio],
    ])
    U_K_ratio = sp.Matrix([
        [sp.simplify(K_rows_raw[r, j] / K_rows_raw[r, 1]) for j in range(3)]
        for r in range(K_rows_raw.rows)
    ])
    U_K_minmax = sp.Matrix.vstack(*[_minmax(K_rows_raw.row(r)) for r in range(K_rows_raw.rows)])
    U_K_vec = sp.Matrix.vstack(*[_vecnorm(K_rows_raw.row(r)) for r in range(K_rows_raw.rows)])
    assert U_K_ratio.rank() == 1
    assert U_K_minmax.rank() == 1
    assert U_K_vec.rank() == 1

    # F. Cradle-to-gate Leontief multiplier M = d^T (I - A)^{-1} invariance & upstream hybrid cut-off:
    a11, a12, a21, a22 = sp.symbols("a11 a12 a21 a22", positive=True)
    d_e1, d_e2, d_s1, d_s2 = sp.symbols("d_e1 d_e2 d_s1 d_s2", positive=True)
    I2 = sp.eye(2)
    A_mat = sp.Matrix([[a11, a12], [a21, a22]])
    L_inv = (I2 - A_mat).inv()
    m_leontief_E1 = sp.simplify((sp.Matrix([[d_e1, d_e2]]) * L_inv)[0, 0])
    m_leontief_S1 = sp.simplify((sp.Matrix([[d_s1, d_s2]]) * L_inv)[0, 0])
    # Under cradle-to-gate spend-based LCSA in sector 1, E_hat_j = V_j * m_leontief_E1, S_hat_j = V_j * m_leontief_S1:
    leontief_ratio_E = sp.simplify((S_basic_fair * m_leontief_E1) / (S_basic_base * m_leontief_E1))
    leontief_ratio_S = sp.simplify((S_basic_fair * m_leontief_S1) / (S_basic_base * m_leontief_S1))
    assert leontief_ratio_E == 1 + pi
    assert leontief_ratio_S == 1 + pi
    # When Tier 3 invoice decouples tier-1 foreground share theta_1 in (0, 1] while tier-2+ upstream share (1 - theta_1)
    # remains spend-scaled without upstream Digital Product Passports, effective completeness is theta_1 * p_Q:
    theta_1 = sp.Symbol("theta_1", positive=True)
    rel_E_hybrid_upstream = sp.simplify(theta_1 * p_Q * (1 - alpha) + (1 - theta_1 * p_Q) * (1 + pi))
    min_theta1_pQ_flip = sp.simplify(sp.solve(sp.Eq(rel_E_hybrid_upstream, 1), theta_1 * p_Q)[0])
    assert min_theta1_pQ_flip == p_Q_flip_E

    # Contrast with Physical-Anchor Hybrid LCA under Tier 3 (LCSA_NET_MASS_KGM supplies physical Q):
    # True cradle-to-gate impact when supplier abates direct share theta_1 by alpha_dir and shares sector upstream (1 - theta_1):
    alpha_dir = sp.Symbol("alpha_dir", positive=True)
    E_true_ctg_base = Q * e_k
    E_true_ctg_fair = Q * (theta_1 * (1 - alpha_dir) + (1 - theta_1)) * e_k
    true_ctg_ratio = sp.simplify(E_true_ctg_fair / E_true_ctg_base)
    # Naive spend-fallback upstream (upstream multiplied by supplier invoice spend Q*(1+pi)*P0 * (1-theta_1)*e_mrio):
    E_naive_hybrid_fair = Q * theta_1 * (1 - alpha_dir) * e_k + (Q * (1 + pi) * P0) * (1 - theta_1) * e_mrio
    naive_hybrid_ratio = sp.simplify(E_naive_hybrid_fair / E_true_ctg_base)
    min_theta1_naive_no_flip = sp.simplify(sp.solve(sp.Eq(naive_hybrid_ratio, 1), theta_1)[0])
    # Physical-anchor hybrid (upstream anchored to physical Q * (1 - theta_1) * e_k rather than invoice spend):
    E_phys_hybrid_fair = Q * theta_1 * (1 - alpha_dir) * e_k + Q * (1 - theta_1) * e_k
    phys_hybrid_ratio = sp.simplify(E_phys_hybrid_fair / E_true_ctg_base)
    assert sp.simplify(phys_hybrid_ratio - true_ctg_ratio) == 0
    assert sp.diff(phys_hybrid_ratio, pi) == 0  # Zero price contamination for ALL theta_1 in (0, 1]!

    # G. Non-compensatory outranking (PROMETHEE II) invariance under Tier 1:
    # For any non-decreasing preference function P_m(d) >= 0 with P_m(d) = 0 for d <= 0:
    # Since x_m(cheapest) < x_m(j) on every pillar m under Tier 1, d_m(j, cheapest) = x_m(cheapest) - x_m(j) < 0,
    # hence entering outranking flow into cheapest is identically zero: phi^-(S_cheapest) = 0,
    # while leaving flow phi^+(S_cheapest) >= 0 (and > 0 whenever kappa_m*(pi_j - pi_cheapest) > q_m).
    q_indiff = sp.Symbol("q_m", nonnegative=True)
    d_cheap_over_fair = sp.simplify(E_hat_t1_fair - E_hat_t1_base)  # Q*e_k*pi > 0
    d_fair_over_cheap = sp.simplify(E_hat_t1_base - E_hat_t1_fair)  # -Q*e_k*pi < 0
    assert d_cheap_over_fair.is_positive is True
    assert d_fair_over_cheap.is_negative is True

    # H. Neutral social score (Section 2.2; S1.5): emissions from supplier data, the same social score for every bidder.
    delta_neutral = w_E * (1 - alpha) + w_C * (1 + pi) + w_S * 1 - (w_E + w_C + w_S)
    pi_star_neutral = sp.simplify(sp.solve(sp.Eq(delta_neutral, 0), pi)[0])
    assert sp.simplify(pi_star_neutral - alpha * w_E / w_C) == 0
    # Never below the spend-based acceptance premium, never above the true one:
    assert sp.simplify(pi_star_neutral - alpha * w_E / (w_C + w_S) - alpha * w_E * w_S / (w_C * (w_C + w_S))) == 0
    assert sp.simplify((alpha * w_E + beta * w_S) / w_C - pi_star_neutral - beta * w_S / w_C) == 0
    neutral_checks = verify_neutral_threshold()

    results = {
        "proposition_1": {
            "tier1_ratios_fair_over_base": {
                "E_hat_ratio": str(ratio_E_t1),
                "C_hat_ratio": str(ratio_C_t1),
                "S_hat_ratio": str(ratio_S_t1),
            },
            "tier0_ratio_with_tax_freight_wedges": str(ratio_all_t0),
            "relative_bias_multiplier_E": str(bias_factor_E),
            "relative_bias_multiplier_S": str(bias_factor_S),
            "weighted_disutility_gap_tier1": str(delta_disutility_t1_factored),
            "true_max_premium_pi_star": str(pi_star_true),
            "latex_true_pi_star": sp.latex(pi_star_true),
        },
        "proposition_2": {
            "tier2_weighted_disutility_gap": str(delta_t2),
            "tier2_max_premium_pi_star": str(pi_star_t2),
            "false_rejection_premium_band_width": str(false_rejection_width),
            "corollary_1_dpi_t2_dwS": str(dpi_t2_dwS),
            "latex_tier2_pi_star": sp.latex(pi_star_t2),
            "latex_false_rejection_width": sp.latex(false_rejection_width),
            "latex_corollary_1_dpi_dwS": sp.latex(dpi_t2_dwS),
        },
        "proposition_3": {
            "partial_E_ratio": str(rel_E_partial),
            "partial_S_ratio": str(rel_S_partial),
            "min_pQ_for_E_sign_flip": str(p_Q_flip_E),
            "min_pL_for_S_sign_flip": str(p_L_flip_S),
            "min_symmetric_completeness_p_star": str(p_star_sym),
            "min_pL_given_full_pQ": str(p_L_star_given_pQ1),
            "latex_p_star_sym": sp.latex(p_star_sym),
            "latex_pQ_flip_E": sp.latex(p_Q_flip_E),
        },
        "proposition_3b_selection": {
            "blended_score": "(1 + pi_j) - p * (w_E*(alpha_j + pi_j) + w_S*(beta_j + pi_j))",
            "threshold": "max(0, max over suppliers j cheaper than t of (pi_t - pi_j)/(B_t - B_j))",
            **selection_checks,
        },
        "proposition_3b_split_coverage": {
            "condition": "p_Q*w_E*[(alpha_t+pi_t)-(alpha_j+pi_j)] + p_L*w_S*[(beta_t+pi_t)-(beta_j+pi_j)] > pi_t - pi_j for every rival j",
            **split_checks,
        },
        "proposition_4_own_lines": {
            "ratio_divided_by_same_lines": str(own_lines_ratio),
            "ratio_divided_by_share_of_spend": "x*(1 - alpha), x = documented lines' sector-average impact per euro over the order's",
            "spend_fill_with_line_factors": "q*(1 - alpha) + (1 - q)*(1 + pi), q = documented share of the order's sector-average impact",
            **own_lines_checks,
        },
        "neutral_score": {
            "max_premium_pi_star": str(pi_star_neutral),
            "blended_score": "const + w_C*pi_j - p * (w_E*alpha_j + w_S*beta_j)",
            "threshold": "max(0, max over j cheaper than t of w_C*(pi_t - pi_j)/(A_t - A_j)), A = w_E*alpha + w_S*beta",
            **neutral_checks,
        },
        "analytical_extensions": {
            "tier1_rank_ratio_norm": int(U_ratio.rank()),
            "tier1_rank_minmax_norm": int(U_minmax.rank()),
            "tier1_rank_vector_norm": int(U_vec.rank()),
            "tier1_K6_multi_indicator_rank_ratio": int(U_K_ratio.rank()),
            "tier1_K6_multi_indicator_rank_minmax": int(U_K_minmax.rank()),
            "tier1_K6_multi_indicator_rank_vector": int(U_K_vec.rank()),
            "leontief_cradle_to_gate_E_ratio": str(leontief_ratio_E),
            "leontief_cradle_to_gate_S_ratio": str(leontief_ratio_S),
            "hybrid_upstream_cutoff_min_theta1_pQ": str(min_theta1_pQ_flip),
            "true_cradle_to_gate_ratio": str(true_ctg_ratio),
            "naive_spend_upstream_hybrid_ratio": str(naive_hybrid_ratio),
            "min_theta1_under_naive_spend_upstream": str(min_theta1_naive_no_flip),
            "physical_anchor_hybrid_ratio": str(phys_hybrid_ratio),
            "physical_anchor_price_derivative": int(sp.diff(phys_hybrid_ratio, pi)),
            "promethee_cheapest_entering_flow_tier1": 0,
            "tier1_exact_smaa_inversion_identity": str(inv_tier1_identity),
            "tier0_masking_threshold_lhs": str(mask_ratio_lhs),
            "tier0_masking_condition": f"{mask_ratio_lhs} > 1 + pi",
            "ai_discordant_upper_bound": str(p_discord_upper),
            "ai_discordant_derivative_wrt_a": str(dp_discord_da),
            "ai_discordant_limit_a_to_1": int(lim_p_discord_a1),
            "cross_sector_sign_reversal_bound": str(cross_sector_sign_bound),
            "cross_sector_no_distortion_bound": str(cross_sector_true_bound),
        },
    }

    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Symbolic verification PASSED. Summary:")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
