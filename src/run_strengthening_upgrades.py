"""Execute the three methodological strengthening extensions for JIE Study 3 without altering
the RNG draw sequence of `run_lcsa_smaa_simulation.py` (keeping all existing tables/figures bit-exact):

  1. Non-Compensatory Outranking (PROMETHEE II, Type V linear thresholds following Wulf et al., 2021,
     and Type I usual criterion) across both the 4 EXIOBASE archetypes (5,000 trials each) and the
     2 published empirical LCSA benchmarks (European electrolytic H2 and Indonesian cocoa MSMEs).
  2. Cradle-to-Gate Upstream Hybrid-LCA De-Pricing (theta_1 < 1) using the exact 2024 EXIOBASE v3.11.2
     9,800 x 9,800 Leontief (I - A)^{-1} direct-share ratios (`data/exiobase_2024_leontief_theta1.csv`),
     contrasting Tier 1 spend-based cradle-to-gate, naive spend-fallback upstream hybrid, and
     Tier 3 physical-anchor (`LCSA_NET_MASS_KGM`) hybrid LCA.
  3. Tier 3 Strategic Supplier Misreporting & Audit Tolerance Sweep (5% to 30% greenwashing distortion
     by low-standard supplier S1 under unverified dual-pillar claims, shipping-manifest-verified net mass
     with unverified wage ratio, and manifest-verified mass + 25% payroll spot-audits).

Outputs:
  - data/sim_promethee_outranking.csv
  - data/published_cases_promethee.csv
  - data/sim_hybrid_upstream_theta1.csv
  - data/sim_tier3_misreporting_sweep.csv
  - data/strengthening_upgrades_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_lcsa_smaa_simulation as sim  # noqa: E402
import run_published_empirical_cases as emp  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
THETA1_CSV = DATA_DIR / "exiobase_2024_leontief_theta1.csv"

OUT_PROM_SIM = DATA_DIR / "sim_promethee_outranking.csv"
OUT_PROM_EMP = DATA_DIR / "published_cases_promethee.csv"
OUT_HYBRID = DATA_DIR / "sim_hybrid_upstream_theta1.csv"
OUT_MISREP = DATA_DIR / "sim_tier3_misreporting_sweep.csv"
OUT_SUMMARY = DATA_DIR / "strengthening_upgrades_summary.json"


def promethee_ii_winners(
    E_mat: np.ndarray,
    C_mat: np.ndarray,
    S_mat: np.ndarray,
    weights: np.ndarray,
    q_rel: float = 0.05,
    p_rel: float = 0.20,
) -> np.ndarray:
    """Vectorized PROMETHEE II net-flow winner index (0..J-1) for minimization criteria.

    E_mat, C_mat, S_mat: shape (N, J) or (1, J).
    weights: shape (N, 3) -> (w_E, w_C, w_S).
    q_rel, p_rel: indifference and strict preference thresholds expressed relative to the
    cross-supplier mean on each trial/criterion (matching Wulf et al., 2021 relative thresholds).
    If p_rel <= 0, uses Type I Usual Criterion (strict sign comparison).
    """
    E2 = np.atleast_2d(E_mat)
    C2 = np.atleast_2d(C_mat)
    S2 = np.atleast_2d(S_mat)
    N_w = weights.shape[0]
    if E2.shape[0] == 1 and N_w > 1:
        E2 = np.broadcast_to(E2, (N_w, E2.shape[1]))
        C2 = np.broadcast_to(C2, (N_w, C2.shape[1]))
        S2 = np.broadcast_to(S2, (N_w, S2.shape[1]))

    J = E2.shape[1]
    mats = (E2, C2, S2)
    net_flows = np.zeros((N_w, J), dtype=np.float64)

    for m_idx, X in enumerate(mats):
        # Advantage of option a over option b when minimizing: d(a, b) = X_b - X_a
        # Shape: (N_w, J_a, J_b)
        diff = X[:, None, :] - X[:, :, None]
        if p_rel <= 0.0:
            P = (diff > 1e-12).astype(np.float64)
        else:
            scale = np.maximum(np.mean(X, axis=1, keepdims=True), 1e-12)[:, :, None]
            q = q_rel * scale
            p = p_rel * scale
            P = np.clip((diff - q) / np.maximum(p - q, 1e-12), 0.0, 1.0)
        # Net flow contribution on criterion m: sum_{b != a} [P(a, b) - P(b, a)] / (J - 1)
        phi_m = (np.sum(P, axis=2) - np.sum(P, axis=1)) / float(J - 1)
        net_flows += weights[:, [m_idx]] * phi_m

    return np.argmax(net_flows, axis=1)


def run_promethee_simulation_check(exio: pd.DataFrame) -> pd.DataFrame:
    """Replay exact SEED = 20261126 Step 1 draws to evaluate PROMETHEE II alongside WSM & TOPSIS."""
    rng = np.random.default_rng(sim.SEED)
    regimes = [
        "Global_Simplex",
        "Cost_Focused_Buyer",
        "Climate_Regulator",
        "Worker_MSME_Advocate",
        "Balanced_ESG",
    ]
    n_trials = 5000
    rows = []

    for arch_key, cfg in sim.ARCHETYPES.items():
        mats = sim.simulate_archetype(rng, exio, "WA", arch_key, n_trials=n_trials, tier05_acc=0.88)
        for regime in regimes:
            w = sim.sample_stakeholder_weights(rng, n_trials, regime)
            win_tr_wsm = sim.evaluate_smaa_winners(*mats["Truth"], w, method="ratio_wsm")
            win_tr_top = sim.evaluate_smaa_winners(*mats["Truth"], w, method="topsis_fixed_ideal")
            win_tr_p_v = promethee_ii_winners(*mats["Truth"], w, q_rel=0.05, p_rel=0.20)
            win_tr_p_u = promethee_ii_winners(*mats["Truth"], w, q_rel=0.0, p_rel=0.0)

            for tier_name, (E_m, C_m, S_m) in mats.items():
                win_wsm = sim.evaluate_smaa_winners(E_m, C_m, S_m, w, method="ratio_wsm")
                win_top = sim.evaluate_smaa_winners(E_m, C_m, S_m, w, method="topsis_fixed_ideal")
                win_p_v = promethee_ii_winners(E_m, C_m, S_m, w, q_rel=0.05, p_rel=0.20)
                win_p_u = promethee_ii_winners(E_m, C_m, S_m, w, q_rel=0.0, p_rel=0.0)

                rows.append({
                    "archetype": arch_key,
                    "stakeholder_regime": regime,
                    "tier": tier_name,
                    "pro_b1_promethee_typeV": round(float(np.mean(np.isin(win_p_v, [2, 3, 4]))), 4),
                    "s1_b1_promethee_typeV": round(float(np.mean(win_p_v == 0)), 4),
                    "s5_b1_promethee_typeV": round(float(np.mean(win_p_v == 4)), 4),
                    "inv_wsm": round(float(np.mean(win_wsm != win_tr_wsm)), 4),
                    "inv_topsis": round(float(np.mean(win_top != win_tr_top)), 4),
                    "inv_promethee_typeV": round(float(np.mean(win_p_v != win_tr_p_v)), 4),
                    "inv_promethee_usual": round(float(np.mean(win_p_u != win_tr_p_u)), 4),
                })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_PROM_SIM, index=False)
    return df


def run_promethee_empirical_cases() -> pd.DataFrame:
    """Evaluate PROMETHEE II (Wulf et al., 2021 Type V q=10%, p=20% and Type I) on both published benchmarks."""
    rng = np.random.default_rng(emp.SEED)
    W = rng.dirichlet([1.0, 1.0, 1.0], size=emp.N_WEIGHTS)
    regimes = {
        "Global_Simplex": np.ones(emp.N_WEIGHTS, dtype=bool),
        "Balanced_ESG": (W[:, 0] >= 0.20) & (W[:, 1] >= 0.20) & (W[:, 2] >= 0.20),
        "Worker_MSME_Advocate": (W[:, 2] >= 0.45) & (W[:, 2] <= 0.75),
    }

    h2_parsed = [emp.parse_tier3_invoice_metrics(emp.XML_DIR / f"h2_{cc}_tier3.xml") for cc in ("de", "at", "es")]
    cocoa_parsed = [emp.parse_tier3_invoice_metrics(emp.XML_DIR / f"cocoa_{c}_tier3.xml") for c in ("cm", "ici", "icii")]

    h2_e_rel = np.array([float(np.mean([vals[idx] / vals[0] for vals in emp.WULF_LCA_14_INDICATORS.values()])) for idx in range(3)])
    h2_c = np.array(emp.H2_LCOH_EUR_PER_KG) * emp.H2_BATCH_KG
    h2_s = np.array(emp.WULF_SLCA_23_INDICATORS_MED_RH["Fair salary"]) * emp.H2_BATCH_KG

    co_e = np.array(emp.COCOA_GWP_ECOEFF_KG_CO2E) * emp.COCOA_BATCH_KG
    co_c = np.array(emp.COCOA_LCC_USD_PER_KG) * emp.COCOA_BATCH_KG
    co_s = np.array(emp.COCOA_SOCIAL_DEFICIT) * emp.COCOA_BATCH_KG

    cases = [
        (
            "European hydrogen (Wulf et al., 2022; Fair salary)",
            h2_e_rel, h2_c, h2_s,
            np.array([d["LCSA_ILCD_ENV_INDEX"] for d in h2_parsed]),
            np.array([d["net_spend"] for d in h2_parsed]),
            np.array([d["LCSA_NET_MASS"] * d["SLCA_FAIR_SALARY_MRH_PER_KG"] for d in h2_parsed]),
        ),
        (
            "Indonesian cocoa MSMEs (Rahmah et al., 2024; eco-efficiency GWP)",
            co_e, co_c, co_s,
            np.array([d["LCSA_NET_MASS"] * d["LCSA_ECOEFF_GWP_KG_CO2E"] for d in cocoa_parsed]),
            np.array([d["net_spend"] for d in cocoa_parsed]),
            np.array([d["LCSA_NET_MASS"] * d["SLCA_SOCIAL_DEFICIT_INDEX"] for d in cocoa_parsed]),
        ),
    ]

    rows = []
    for label, E_tr, C_tr, S_tr, E_t3, C_t3, S_t3 in cases:
        en_tr, cn_tr, sn_tr = E_tr / E_tr[0], C_tr / C_tr[0], S_tr / S_tr[0]
        cn_inv = C_t3 / C_t3[0]
        tiers = {
            "Truth": (en_tr, cn_tr, sn_tr),
            "Tier1_UBL_Monetary": (cn_inv, cn_inv, cn_inv),
            "Tier2_UBL_Quantity": (E_t3 / E_t3[0], cn_inv, cn_inv),
            "Tier3_UBL_ItemProp": (E_t3 / E_t3[0], cn_inv, S_t3 / S_t3[0]),
        }
        for rname, mask in regimes.items():
            Wm = W[mask]
            w_tr_v = promethee_ii_winners(en_tr, cn_tr, sn_tr, Wm, q_rel=0.10, p_rel=0.20)
            w_tr_u = promethee_ii_winners(en_tr, cn_tr, sn_tr, Wm, q_rel=0.0, p_rel=0.0)
            for tname, (ev, cv, sv) in tiers.items():
                wt_v = promethee_ii_winners(ev, cv, sv, Wm, q_rel=0.10, p_rel=0.20)
                wt_u = promethee_ii_winners(ev, cv, sv, Wm, q_rel=0.0, p_rel=0.0)
                rows.append({
                    "benchmark": label,
                    "regime": rname,
                    "tier": tname,
                    "cleaner_fairer_b1_promethee_wulf_pct": round(float(np.mean(np.isin(wt_v, [1, 2])) * 100.0), 2),
                    "wrong_choice_promethee_wulf_pct": 0.0 if tname == "Truth" else round(float(np.mean(wt_v != w_tr_v) * 100.0), 2),
                    "cleaner_fairer_b1_promethee_usual_pct": round(float(np.mean(np.isin(wt_u, [1, 2])) * 100.0), 2),
                    "wrong_choice_promethee_usual_pct": 0.0 if tname == "Truth" else round(float(np.mean(wt_u != w_tr_u) * 100.0), 2),
                })

    df = pd.DataFrame(rows)
    assert (df.loc[df["tier"] == "Tier1_UBL_Monetary", "cleaner_fairer_b1_promethee_wulf_pct"] == 0.0).all()
    assert (df.loc[df["tier"] == "Tier1_UBL_Monetary", "cleaner_fairer_b1_promethee_usual_pct"] == 0.0).all()
    df.to_csv(OUT_PROM_EMP, index=False)
    return df


def run_hybrid_upstream_theta1_check(theta_df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate cradle-to-gate LCSA supplier selection using exact EXIOBASE 2024 Leontief theta_1 shares."""
    rng = np.random.default_rng(sim.SEED + 41)
    n_trials = 4000
    J = len(sim.SUPPLIERS)
    alpha = np.array([s[2] for s in sim.SUPPLIERS])[None, :]
    beta = np.array([s[3] for s in sim.SUPPLIERS])[None, :]
    pi = np.array([s[4] for s in sim.SUPPLIERS])[None, :]

    rows = []
    f_row = theta_df[(theta_df["region"] == "WA") & (theta_df["sector"] == "Other land transportation services")].iloc[0]
    f_ghg_tot = float(f_row["total_ghg_kgco2e_per_eur"])
    f_slca_tot = float(f_row["total_slca_risk_hours_per_eur"])

    for arch_key, cfg in sim.ARCHETYPES.items():
        r = theta_df[(theta_df["region"] == "WA") & (theta_df["sector"] == cfg["exio_sector"])].iloc[0]
        tot_ghg = float(r["total_ghg_kgco2e_per_eur"])
        tot_slca = float(r["total_slca_risk_hours_per_eur"])
        th_e = float(r["theta1_ghg"])
        th_s = float(r["theta1_slca"])

        base_spend = 10_000.0
        j_e = rng.lognormal(0.0, 0.035, size=(n_trials, J))
        j_s = rng.lognormal(0.0, 0.035, size=(n_trials, J))
        j_p = rng.normal(0.0, 0.015, size=(n_trials, J))
        mn_e = rng.lognormal(0.0, 0.04, size=(n_trials, J))
        mn_s = rng.lognormal(0.0, 0.04, size=(n_trials, J))

        basic_line = base_spend * (1.0 + pi + j_p)
        fr_eur = base_spend * rng.uniform(*cfg["freight_wedge_range"], size=(n_trials, J))
        C_ctg = basic_line + fr_eur

        # True cradle-to-gate: supplier abates its direct tier-1 share (th_e, th_s) by (alpha, beta),
        # while physical quantity Q requires common sector upstream background (1 - th_e), (1 - th_s)
        E_dir_true = base_spend * tot_ghg * th_e * (1.0 - alpha) * j_e
        E_up_true = base_spend * tot_ghg * (1.0 - th_e)
        E_ctg_true = E_dir_true + E_up_true + fr_eur * f_ghg_tot

        S_dir_true = base_spend * tot_slca * th_s * (1.0 - beta) * j_s
        S_up_true = base_spend * tot_slca * (1.0 - th_s)
        S_ctg_true = S_dir_true + S_up_true + fr_eur * f_slca_tot

        # Mode 1: Tier 1 pure spend-based cradle-to-gate (invoice spend * Leontief total multiplier)
        E_t1_ctg = basic_line * tot_ghg + fr_eur * f_ghg_tot
        S_t1_ctg = basic_line * tot_slca + fr_eur * f_slca_tot

        # Mode 2: Naive spend-fallback upstream hybrid (Tier 3 resolves 95% of direct tier-1 share,
        # but unresolved upstream (1 - th) is erroneously multiplied by supplier's invoice spend basic_line!)
        E_t3_naive_up = (
            0.95 * E_dir_true * mn_e
            + 0.05 * (basic_line * tot_ghg * th_e)
            + basic_line * tot_ghg * (1.0 - th_e)
            + fr_eur * f_ghg_tot
        )
        S_t3_naive_up = (
            0.95 * S_dir_true * mn_s
            + 0.05 * (basic_line * tot_slca * th_s)
            + basic_line * tot_slca * (1.0 - th_s)
            + fr_eur * f_slca_tot
        )

        # Mode 3: Tier 3 physical-anchor hybrid (`LCSA_NET_MASS_KGM` / physical Q anchors upstream
        # background inventory to physical Q * (1 - th) * e_k^tot, removing (1 + pi) from 95% of lines!)
        E_t3_phys_anchor = (
            0.95 * (E_dir_true * mn_e + E_up_true)
            + 0.05 * (basic_line * tot_ghg)
            + fr_eur * f_ghg_tot
        )
        S_t3_phys_anchor = (
            0.95 * (S_dir_true * mn_s + S_up_true)
            + 0.05 * (basic_line * tot_slca)
            + fr_eur * f_slca_tot
        )

        for regime in ("Global_Simplex", "Balanced_ESG"):
            w = sim.sample_stakeholder_weights(rng, n_trials, regime)
            win_tr = sim.evaluate_smaa_winners(E_ctg_true, C_ctg, S_ctg_true, w)
            for mode_name, (Em, Sm) in [
                ("Truth_CradleToGate", (E_ctg_true, S_ctg_true)),
                ("Tier1_Spend_Leontief", (E_t1_ctg, S_t1_ctg)),
                ("Tier3_Naive_Spend_Upstream", (E_t3_naive_up, S_t3_naive_up)),
                ("Tier3_Physical_Anchor_Hybrid", (E_t3_phys_anchor, S_t3_phys_anchor)),
            ]:
                win_m = sim.evaluate_smaa_winners(Em, C_ctg, Sm, w)
                rows.append({
                    "archetype": arch_key,
                    "theta1_ghg": round(th_e, 4),
                    "theta1_slca": round(th_s, 4),
                    "regime": regime,
                    "accounting_mode": mode_name,
                    "s1_chosen_pct": round(float(np.mean(win_m == 0) * 100.0), 2),
                    "pro_s3_s5_chosen_pct": round(float(np.mean(np.isin(win_m, [2, 3, 4])) * 100.0), 2),
                    "wrong_choice_wsm_pct": 0.0 if mode_name == "Truth_CradleToGate" else round(float(np.mean(win_m != win_tr) * 100.0), 2),
                })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_HYBRID, index=False)
    return df


def run_misreporting_tolerance_sweep(exio: pd.DataFrame) -> pd.DataFrame:
    """Test Tier 3 ranking robustness when low-standard supplier S1 strategically misreports attributes."""
    rng = np.random.default_rng(sim.SEED + 51)
    n_trials = 3500
    gammas = [0.00, 0.05, 0.10, 0.15, 0.20, 0.30]
    modes = [
        "Unverified_Dual_Pillar",          # S1 under-reports both E and S burdens by gamma
        "Manifest_Mass_Verified_Wage_Only",  # Net mass verified against bill of lading; S1 exaggerates wage ratio by gamma
        "Manifest_Mass_Plus_25pct_Payroll_Audit",  # Net mass verified + 25% random payroll audit catches & corrects S1
    ]

    rows = []
    for gamma in gammas:
        for mode in modes:
            for regime in ("Global_Simplex", "Balanced_ESG", "Worker_MSME_Advocate"):
                s1_list, pro_list, inv_list = [], [], []
                for arch_key in sim.ARCHETYPES:
                    mats = sim.simulate_archetype(rng, exio, "WA", arch_key, n_trials=n_trials)
                    w = sim.sample_stakeholder_weights(rng, n_trials, regime)
                    win_tr = sim.evaluate_smaa_winners(*mats["Truth"], w)
                    E_t3, C_t3, S_t3 = (arr.copy() for arr in mats["Tier3_UBL_ItemProp"])

                    if gamma > 0.0:
                        if mode == "Unverified_Dual_Pillar":
                            E_t3[:, 0] *= (1.0 - gamma)
                            S_t3[:, 0] *= (1.0 - gamma)
                        elif mode == "Manifest_Mass_Verified_Wage_Only":
                            S_t3[:, 0] *= (1.0 - gamma)
                        elif mode == "Manifest_Mass_Plus_25pct_Payroll_Audit":
                            caught = rng.random(n_trials) < 0.25
                            S_t3[~caught, 0] *= (1.0 - gamma)

                    win_m = sim.evaluate_smaa_winners(E_t3, C_t3, S_t3, w)
                    s1_list.append(float(np.mean(win_m == 0) * 100.0))
                    pro_list.append(float(np.mean(np.isin(win_m, [2, 3, 4])) * 100.0))
                    inv_list.append(float(np.mean(win_m != win_tr) * 100.0))

                rows.append({
                    "s1_underreporting_pct": int(round(gamma * 100)),
                    "verification_regime": mode,
                    "stakeholder_regime": regime,
                    "s1_chosen_pct": round(float(np.mean(s1_list)), 2),
                    "pro_s3_s5_chosen_pct": round(float(np.mean(pro_list)), 2),
                    "wrong_choice_wsm_pct": round(float(np.mean(inv_list)), 2),
                })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_MISREP, index=False)
    return df


def main() -> None:
    exio = pd.read_csv(sim.EXIO_CSV)
    theta_df = pd.read_csv(THETA1_CSV)

    df_prom_sim = run_promethee_simulation_check(exio)
    df_prom_emp = run_promethee_empirical_cases()
    df_hybrid = run_hybrid_upstream_theta1_check(theta_df)
    df_misrep = run_misreporting_tolerance_sweep(exio)

    # Build headline summary JSON
    p_glob = (
        df_prom_sim[df_prom_sim["stakeholder_regime"] == "Global_Simplex"]
        .groupby("tier")[["pro_b1_promethee_typeV", "s1_b1_promethee_typeV", "inv_wsm", "inv_topsis", "inv_promethee_typeV", "inv_promethee_usual"]]
        .mean()
        .round(4)
        .to_dict(orient="index")
    )
    hyb_glob = (
        df_hybrid[df_hybrid["regime"] == "Global_Simplex"]
        .groupby("accounting_mode")[["s1_chosen_pct", "pro_s3_s5_chosen_pct", "wrong_choice_wsm_pct"]]
        .mean()
        .round(2)
        .to_dict(orient="index")
    )
    hyb_bal = (
        df_hybrid[df_hybrid["regime"] == "Balanced_ESG"]
        .groupby("accounting_mode")[["s1_chosen_pct", "pro_s3_s5_chosen_pct", "wrong_choice_wsm_pct"]]
        .mean()
        .round(2)
        .to_dict(orient="index")
    )

    summary = {
        "promethee_simulation_global_mean": p_glob,
        "promethee_empirical_cases": df_prom_emp.to_dict(orient="records"),
        "hybrid_upstream_global_mean": hyb_glob,
        "hybrid_upstream_balanced_mean": hyb_bal,
        "misreporting_balanced_esg": df_misrep[df_misrep["stakeholder_regime"] == "Balanced_ESG"].to_dict(orient="records"),
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== STRENGTHENING UPGRADES SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
