"""Robustness tests added in response to the pre-submission editorial review.

1. Correlated classifier errors (Tier 0.5). The main simulation draws each supplier's sector assignment
   independently. Real text classifiers make correlated, semantically structured errors: competing suppliers
   of the same product, described in similar words, tend to be mapped to the same wrong sector. Here, with
   probability rho a tender's suppliers share ONE classification draw (all right, or all mapped to the same
   confuser sector); otherwise they are classified independently. rho = 0 reproduces the main simulation.
   Output: data/sim_correlated_classifier.csv

2. Extended Tier 3 misreporting (low-standard supplier S1), adding to the under-reporting test in
   src/run_strengthening_upgrades.py:
     - Mass_Overreport_Unverified: S1 over-states delivered net mass by gamma, so per-unit cost and
       working hours appear (1 + gamma) times lower; emissions per kg are unaffected.
     - Collusive_Unverified: S1 under-reports emissions and social burden by gamma AND over-states mass
       by gamma, as if both the manifest check and the payroll check were compromised.
   Output: data/sim_tier3_misreporting_extended.csv

3. Published cases with noisy Tier 3 reporting. In the hydrogen and cocoa cases the Tier 3 invoices carry
   the published values, so Tier 3 recovery is an identity. Here each supplier's reported environmental
   and social values are perturbed by independent multiplicative reporting error (log-normal, sigma from
   5% to 30%), and rankings are compared with the published truth.
   Output: data/published_cases_reporting_noise.csv

4. Alternative social indicators. The main social factor (hours at risk of low pay per euro) is a derived
   construct. Here the main tier comparison is repeated with two unweighted EXIOBASE quantities in its place:
   total working hours per euro and low-skilled working hours per euro. All three runs use the same random
   draws (common random numbers), so only the social factor differs.
   Output: data/sim_social_indicator_alternatives.csv

Summary of all four: data/review_robustness_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_lcsa_smaa_simulation as sim  # noqa: E402
import run_published_empirical_cases as cases  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_CORR = DATA_DIR / "sim_correlated_classifier.csv"
OUT_MISREP = DATA_DIR / "sim_tier3_misreporting_extended.csv"
OUT_NOISE = DATA_DIR / "published_cases_reporting_noise.csv"
OUT_SOCIAL = DATA_DIR / "sim_social_indicator_alternatives.csv"
OUT_SUMMARY = DATA_DIR / "review_robustness_summary.json"

SOCIAL_INDICATORS = {
    "Hours_at_risk_of_low_pay": "slca_risk_hours_per_eur",  # main indicator
    "Total_working_hours": "work_hours_total_per_eur",
    "Low_skilled_working_hours": "work_hours_low_skill_per_eur",
}

PRO = [2, 3, 4]  # S3, S4, S5


# ---------------------------------------------------------------------------------------------
# 1. Correlated classifier errors
# ---------------------------------------------------------------------------------------------
def correlated_tier05(rng: np.random.Generator, exio: pd.DataFrame, arch_key: str, acc: float, rho: float,
                      n: int) -> tuple[dict, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return the archetype simulation and a Tier 0.5 matrix with tender-level correlated sector errors."""
    mats = sim.simulate_archetype(rng, exio, "WA", arch_key, n_trials=n, tier05_acc=acc)
    gross = mats["Tier05_AI_GL"][1]  # Tier 0.5 cost = gross payable amount, shape (n, J)
    J = gross.shape[1]
    cfg = sim.ARCHETYPES[arch_key]
    true_sec = sim.get_sector_params(exio, "WA", cfg["exio_sector"])
    confusers = [sim.get_sector_params(exio, "WA", cs) for cs in cfg["confuser_sectors"]]
    conf_e = np.array([c["ghg"] for c in confusers])
    conf_s = np.array([c["slca"] for c in confusers])

    shared = rng.random(n) < rho
    # independent draws per supplier
    ok_ind = rng.random((n, J)) < acc
    idx_ind = rng.integers(0, len(confusers), size=(n, J))
    # one shared draw per tender, broadcast to all suppliers
    ok_sh = np.repeat((rng.random(n) < acc)[:, None], J, axis=1)
    idx_sh = np.repeat(rng.integers(0, len(confusers), size=n)[:, None], J, axis=1)
    ok = np.where(shared[:, None], ok_sh, ok_ind)
    idx = np.where(shared[:, None], idx_sh, idx_ind)

    e_fac = np.where(ok, true_sec["ghg"], conf_e[idx])
    s_fac = np.where(ok, true_sec["slca"], conf_s[idx])
    return mats, (gross * e_fac, gross, gross * s_fac)


def run_correlated_classifier(exio: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(sim.SEED + 61)
    n = 2500
    rows = []
    for rho in (0.0, 0.5, 0.9, 1.0):
        for acc in np.round(np.linspace(0.50, 1.00, 6), 2):
            for regime in ("Balanced_ESG", "Global_Simplex"):
                inv, s1, pro = [], [], []
                for arch_key in sim.ARCHETYPES:
                    mats, t05 = correlated_tier05(rng, exio, arch_key, float(acc), rho, n)
                    w = sim.sample_stakeholder_weights(rng, n, regime)
                    win_tr = sim.evaluate_smaa_winners(*mats["Truth"], w)
                    win = sim.evaluate_smaa_winners(*t05, w)
                    inv.append(np.mean(win != win_tr) * 100.0)
                    s1.append(np.mean(win == 0) * 100.0)
                    pro.append(np.mean(np.isin(win, PRO)) * 100.0)
                rows.append({
                    "error_correlation_rho": rho,
                    "classifier_accuracy": float(acc),
                    "stakeholder_regime": regime,
                    "wrong_choice_wsm_pct": round(float(np.mean(inv)), 2),
                    "s1_chosen_pct": round(float(np.mean(s1)), 2),
                    "pro_s3_s5_chosen_pct": round(float(np.mean(pro)), 2),
                })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CORR, index=False)
    return df


# ---------------------------------------------------------------------------------------------
# 2. Extended Tier 3 misreporting by S1
# ---------------------------------------------------------------------------------------------
def run_extended_misreporting(exio: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(sim.SEED + 71)
    n = 3500
    rows = []
    for gamma in (0.00, 0.05, 0.10, 0.15, 0.20, 0.30):
        for mode in ("Mass_Overreport_Unverified", "Collusive_Unverified"):
            for regime in ("Global_Simplex", "Balanced_ESG", "Worker_MSME_Advocate"):
                s1, pro, inv = [], [], []
                for arch_key in sim.ARCHETYPES:
                    mats = sim.simulate_archetype(rng, exio, "WA", arch_key, n_trials=n)
                    w = sim.sample_stakeholder_weights(rng, n, regime)
                    win_tr = sim.evaluate_smaa_winners(*mats["Truth"], w)
                    E, C, S = (a.copy() for a in mats["Tier3_UBL_ItemProp"])
                    if gamma > 0:
                        C[:, 0] /= (1.0 + gamma)
                        S[:, 0] /= (1.0 + gamma)
                        if mode == "Collusive_Unverified":
                            E[:, 0] *= (1.0 - gamma)
                            S[:, 0] *= (1.0 - gamma)
                    win = sim.evaluate_smaa_winners(E, C, S, w)
                    s1.append(np.mean(win == 0) * 100.0)
                    pro.append(np.mean(np.isin(win, PRO)) * 100.0)
                    inv.append(np.mean(win != win_tr) * 100.0)
                rows.append({
                    "s1_misreporting_pct": int(round(gamma * 100)),
                    "misreporting_mode": mode,
                    "stakeholder_regime": regime,
                    "s1_chosen_pct": round(float(np.mean(s1)), 2),
                    "pro_s3_s5_chosen_pct": round(float(np.mean(pro)), 2),
                    "wrong_choice_wsm_pct": round(float(np.mean(inv)), 2),
                })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_MISREP, index=False)
    return df


# ---------------------------------------------------------------------------------------------
# 3. Published cases with noisy Tier 3 reporting
# ---------------------------------------------------------------------------------------------
def case_truths() -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    h2_e = np.array([np.mean([v[i] / v[0] for v in cases.WULF_LCA_14_INDICATORS.values()]) for i in range(3)])
    h2_c = np.array(cases.H2_LCOH_EUR_PER_KG) * cases.H2_BATCH_KG
    h2_s = np.array(cases.WULF_SLCA_23_INDICATORS_MED_RH["Fair salary"]) * cases.H2_BATCH_KG
    co_e = np.array(cases.COCOA_GWP_ECOEFF_KG_CO2E) * cases.COCOA_BATCH_KG
    co_c = np.array(cases.COCOA_LCC_USD_PER_KG) * cases.COCOA_BATCH_KG
    co_s = np.array(cases.COCOA_SOCIAL_DEFICIT) * cases.COCOA_BATCH_KG
    return {"European hydrogen (Wulf et al., 2022)": (h2_e, h2_c, h2_s),
            "Indonesian cocoa (Rahmah et al., 2024)": (co_e, co_c, co_s)}


def run_published_case_noise() -> pd.DataFrame:
    rng = np.random.default_rng(cases.SEED + 81)
    W = rng.dirichlet([1.0, 1.0, 1.0], size=cases.N_WEIGHTS)
    regimes = {
        "Global_Simplex": np.ones(len(W), dtype=bool),
        "Balanced_ESG": (W[:, 0] >= 0.20) & (W[:, 1] >= 0.20) & (W[:, 2] >= 0.20),
    }
    reps = 400
    rows = []
    for case_name, (E, C, S) in case_truths().items():
        en, cn, sn = E / E[0], C / C[0], S / S[0]
        for rname, mask in regimes.items():
            Wm = W[mask]
            win_true = np.argmin(Wm[:, [0]] * en + Wm[:, [1]] * cn + Wm[:, [2]] * sn, axis=1)
            true_pro = float(np.mean(np.isin(win_true, [1, 2])) * 100.0)
            for sigma in (0.0, 0.05, 0.10, 0.20, 0.30):
                inv, pro = [], []
                for _ in range(reps if sigma > 0 else 1):
                    e_rep = E * rng.lognormal(0.0, sigma, size=3) if sigma > 0 else E
                    s_rep = S * rng.lognormal(0.0, sigma, size=3) if sigma > 0 else S
                    u = Wm[:, [0]] * (e_rep / e_rep[0]) + Wm[:, [1]] * cn + Wm[:, [2]] * (s_rep / s_rep[0])
                    win = np.argmin(u, axis=1)
                    inv.append(np.mean(win != win_true) * 100.0)
                    pro.append(np.mean(np.isin(win, [1, 2])) * 100.0)
                rows.append({
                    "case": case_name,
                    "stakeholder_regime": rname,
                    "reporting_error_sigma": sigma,
                    "true_cleaner_fairer_chosen_pct": round(true_pro, 2),
                    "tier3_cleaner_fairer_chosen_pct_mean": round(float(np.mean(pro)), 2),
                    "tier3_wrong_choice_wsm_pct_mean": round(float(np.mean(inv)), 2),
                    "tier3_wrong_choice_wsm_pct_p95": round(float(np.percentile(inv, 95)), 2),
                })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_NOISE, index=False)
    return df


# ---------------------------------------------------------------------------------------------
# 4. Alternative social indicators
# ---------------------------------------------------------------------------------------------
def run_social_indicator_alternatives(exio: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    n = 2500
    regimes = ("Global_Simplex", "Balanced_ESG", "Worker_MSME_Advocate")
    rows = []
    for label, col in SOCIAL_INDICATORS.items():
        rng = np.random.default_rng(sim.SEED + 91)  # common random numbers across indicators
        ex = exio.copy()
        ex["slca_risk_hours_per_eur"] = ex[col]
        for arch_key in sim.ARCHETYPES:
            mats = sim.simulate_archetype(rng, ex, "WA", arch_key, n_trials=n, tier05_acc=0.88)
            for regime in regimes:
                w = sim.sample_stakeholder_weights(rng, n, regime)
                win_true = sim.evaluate_smaa_winners(*mats["Truth"], w, method="ratio_wsm")
                for tier, (E, C, S) in mats.items():
                    win = sim.evaluate_smaa_winners(E, C, S, w, method="ratio_wsm")
                    rows.append({
                        "social_indicator": label, "archetype": arch_key, "stakeholder_regime": regime, "tier": tier,
                        "s1_chosen_pct": 100 * float(np.mean(win == 0)),
                        "pro_s3_s5_chosen_pct": 100 * float(np.mean(np.isin(win, PRO))),
                        "wrong_choice_wsm_pct": 100 * float(np.mean(win != win_true)),
                    })
    df = (pd.DataFrame(rows)
          .groupby(["social_indicator", "stakeholder_regime", "tier"], as_index=False, sort=False)
          .mean(numeric_only=True).round(2))
    df.to_csv(OUT_SOCIAL, index=False)
    # how far the alternatives differ from the main indicator across active sectors
    act = exio[exio["gross_output_meur"] > 1.0]
    rank_corr = {label: round(float(act["slca_risk_hours_per_eur"].corr(act[col], method="spearman")), 4)
                 for label, col in SOCIAL_INDICATORS.items() if label != "Hours_at_risk_of_low_pay"}
    return df, {"n_active_sectors": int(len(act)), "spearman_vs_main_indicator": rank_corr}


def main() -> None:
    exio = pd.read_csv(sim.EXIO_CSV)
    corr = run_correlated_classifier(exio)
    mis = run_extended_misreporting(exio)
    noise = run_published_case_noise()
    social, social_corr = run_social_indicator_alternatives(exio)

    def rec(df: pd.DataFrame, **flt) -> list[dict]:
        sub = df
        for k, v in flt.items():
            sub = sub[sub[k] == v]
        return sub.to_dict(orient="records")

    summary = {
        "correlated_classifier_balanced": rec(corr, stakeholder_regime="Balanced_ESG"),
        "extended_misreporting_balanced": rec(mis, stakeholder_regime="Balanced_ESG"),
        "published_cases_reporting_noise": noise.to_dict(orient="records"),
        "social_indicator_alternatives": social.to_dict(orient="records"),
        "social_indicator_rank_correlation": social_corr,
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.set_option("display.width", 200)
    print("=== Correlated classifier errors (Balanced) ===")
    print(corr[corr["stakeholder_regime"] == "Balanced_ESG"].pivot(
        index="classifier_accuracy", columns="error_correlation_rho", values="wrong_choice_wsm_pct").to_string())
    print("\n=== Extended misreporting (Balanced) ===")
    print(mis[mis["stakeholder_regime"] == "Balanced_ESG"].to_string(index=False))
    print("\n=== Published cases with noisy Tier 3 reporting ===")
    print(noise.to_string(index=False))
    print("\n=== Alternative social indicators ===")
    print(social.to_string(index=False))
    print(json.dumps(social_corr))


if __name__ == "__main__":
    main()
