"""Two checks behind Online Resource 1, Sections S11 and S12.

1. Choosing among several suppliers (Proposition 3(b), Eq. 9). Noise-free, freight-free comparison of the
   five supplier profiles when covered data are accurate and all suppliers share one coverage p. Four
   coverage rules are compared on the same weight draws, over the draws in which the truly best supplier
   charges a premium. Output: data/sim_selection_threshold_check.csv

2. Assumed simulation inputs that the main design does not vary: the sector pool used for classification
   errors, the tax and freight wedges, and the supplier-level jitter. Each variant re-uses the same seed.
   Output: data/sim_input_sensitivity.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_lcsa_smaa_simulation as sim  # noqa: E402
from prove_propositions import selection_threshold  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_SELECTION = ROOT / "data" / "sim_selection_threshold_check.csv"
OUT_INPUTS = ROOT / "data" / "sim_input_sensitivity.csv"

REGIMES = ["Global_Simplex", "Balanced_ESG"]
TIERS = ["Tier0_GL_Gross", "Tier05_AI_GL", "Tier1_UBL_Monetary", "Tier2_UBL_Quantity", "Tier3_UBL_ItemProp"]
MARGIN = 0.01
N_WEIGHTS = 50_000
N_TENDERS = 2_500
N_CONFUSER_SETS = 20


def run_selection_check() -> pd.DataFrame:
    alpha, beta, pi = (np.array([s[i] for s in sim.SUPPLIERS]) for i in (2, 3, 4))
    base = 1  # S2, the sector-average supplier
    rows = []
    for regime in REGIMES:
        weights = sim.sample_stakeholder_weights(np.random.default_rng(sim.SEED + 101), N_WEIGHTS, regime)
        wrong = {k: 0 for k in ("pairwise", "max_pairwise", "default_075", "selection")}
        thresholds = []
        n = 0
        for w in weights:
            B = w[0] * (alpha + pi) + w[2] * (beta + pi)
            true_best, p_sel = selection_threshold(w, alpha, beta, pi)
            thresholds.append(p_sel)
            if pi[true_best] <= 0 or true_best == base:
                continue
            n += 1
            pairwise = np.array([pi[j] / B[j] if B[j] > pi[j] > 0 else np.nan for j in (2, 3, 4)])
            coverage = {
                "pairwise": pi[true_best] / B[true_best] + MARGIN,  # Eq. 8 for the truly best supplier
                "max_pairwise": np.nanmax(pairwise) + MARGIN,       # largest Eq. 8 value among S3-S5
                "default_075": 0.75,
                "selection": p_sel + MARGIN,                        # Eq. 9
            }
            for rule, p in coverage.items():
                wrong[rule] += int(np.argmin(1.0 + pi - min(1.0, p) * B)) != true_best
        t = np.array(thresholds)
        for rule, count in wrong.items():
            rows.append({
                "stakeholder_regime": regime,
                "coverage_rule": rule,
                "weight_draws_evaluated": n,
                "wrong_choice_pct": round(100.0 * count / n, 2),
                "eq9_threshold_median": round(float(np.median(t)), 3),
                "eq9_threshold_p90": round(float(np.quantile(t, 0.9)), 3),
            })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_SELECTION, index=False)
    return df


def _evaluate(exio: pd.DataFrame, cfg_by_arch: dict[str, dict], **kwargs) -> dict[tuple[str, str], float]:
    """Wrong-choice rate (%) by weight regime and tier, averaged over the four product groups."""
    acc: dict[tuple[str, str], list[float]] = {}
    for k, arch in enumerate(sim.ARCHETYPES):
        rng = np.random.default_rng(sim.SEED + 111 + k)
        mats = sim.simulate_archetype(
            rng, exio, "WA", arch, n_trials=N_TENDERS, cfg_override=cfg_by_arch.get(arch), **kwargs
        )
        for r, regime in enumerate(REGIMES):
            weights = sim.sample_stakeholder_weights(
                np.random.default_rng(sim.SEED + 131 + 10 * k + r), N_TENDERS, regime
            )
            truth = sim.evaluate_smaa_winners(*mats["Truth"], weights)
            for tier in TIERS:
                chosen = sim.evaluate_smaa_winners(*mats[tier], weights)
                acc.setdefault((regime, tier), []).append(100.0 * float(np.mean(chosen != truth)))
    return {key: float(np.mean(v)) for key, v in acc.items()}


def run_input_sensitivity(exio: pd.DataFrame) -> pd.DataFrame:
    def per_arch(fn) -> dict[str, dict]:
        return {a: fn(a, c) for a, c in sim.ARCHETYPES.items()}

    variants: list[tuple[str, dict, dict]] = [
        ("Main assumptions", {}, {}),
        ("One tax rate per tender", {}, {"common_tax": True}),
        ("No tax or freight wedges",
         per_arch(lambda a, c: {"tax_wedge_range": (0.0, 0.0), "freight_wedge_range": (0.0, 0.0)}), {}),
        ("Wedge upper bounds doubled",
         per_arch(lambda a, c: {
             "tax_wedge_range": (c["tax_wedge_range"][0], 2 * c["tax_wedge_range"][1]),
             "freight_wedge_range": (c["freight_wedge_range"][0], 2 * c["freight_wedge_range"][1]),
         }), {}),
        ("No supplier jitter", {}, {"jitter_scale": 0.0}),
        ("Supplier jitter tripled", {}, {"jitter_scale": 3.0}),
    ]
    rows = []
    for name, cfg, kwargs in variants:
        for (regime, tier), value in _evaluate(exio, cfg, **kwargs).items():
            rows.append({"variant": name, "stakeholder_regime": regime, "tier": tier,
                         "wrong_choice_wsm_pct": round(value, 2), "min_pct": "", "max_pct": ""})

    # Random classification-error pools: four other sectors with output in the region, redrawn 20 times
    active = exio[(exio["region"] == "WA") & (exio["gross_output_meur"] > 1.0)]["sector"].tolist()
    pick = np.random.default_rng(sim.SEED + 151)
    runs = []
    for _ in range(N_CONFUSER_SETS):
        cfg = per_arch(lambda a, c: {"confuser_sectors": list(
            pick.choice([s for s in active if s != c["exio_sector"]], size=4, replace=False))})
        runs.append(_evaluate(exio, cfg))
    for regime, tier in runs[0]:
        values = [r[(regime, tier)] for r in runs]
        rows.append({"variant": f"Random error sectors (mean of {N_CONFUSER_SETS} sets)",
                     "stakeholder_regime": regime, "tier": tier,
                     "wrong_choice_wsm_pct": round(float(np.mean(values)), 2),
                     "min_pct": round(min(values), 2), "max_pct": round(max(values), 2)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_INPUTS, index=False)
    return df


def main() -> None:
    selection = run_selection_check()
    inputs = run_input_sensitivity(pd.read_csv(sim.EXIO_CSV))
    print("=== Choosing among several suppliers ===")
    print(selection.to_string(index=False))
    print("\n=== Assumed inputs: wrong choices (%) ===")
    print(inputs.pivot_table(index=["variant", "stakeholder_regime"], columns="tier",
                             values="wrong_choice_wsm_pct", sort=False).to_string())


if __name__ == "__main__":
    main()
