"""One-at-a-time sensitivity of the headline result to the supplier premium pi(S5) and to the
abatement magnitudes (alpha, beta) of the three pro-sustainability suppliers (S3-S5), plus
independent seed-locked (SEED + 11) robustness checks for:
  1. Tier 2 HUR labor-hour capture ratio (TIER2_HUR_BETA_CAPTURE in {0.30, 0.55, 0.80});
  2. Supplier profile (S1-S5) discount and abatement dispersion perturbations.

Outputs:
  - data/sim_sensitivity_s5_premium.csv         (WA, mean across 4 archetypes, Global Simplex weights)
  - data/sim_sensitivity_tier2_and_profiles.csv (Tier 2 HUR capture & S1-S5 profile perturbation)
  - data/sim_multi_indicator_k5.csv             (five-indicator check)
  - data/sim_independent_premium.csv            (price premiums drawn independently of performance, SEED + 23)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_lcsa_smaa_simulation as sim  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "sim_sensitivity_s5_premium.csv"
OUT_EXT = ROOT / "data" / "sim_sensitivity_tier2_and_profiles.csv"
OUT_K5 = ROOT / "data" / "sim_multi_indicator_k5.csv"
OUT_INDEP = ROOT / "data" / "sim_independent_premium.csv"

BASE = list(sim.SUPPLIERS)
BASE_HUR_CAPTURE = sim.TIER2_HUR_BETA_CAPTURE
PI_S5 = [0.05, 0.10, 0.18, 0.25, 0.35]
SCALES = [0.5, 1.0, 1.5]
N = 3000

HUR_CAPTURES = [0.30, 0.55, 0.80]
S1_DISCOUNTS = [-0.06, -0.12, -0.20]
DISPERSION_MODES = {
    "compressed": (0.80, 0.80),   # smaller S3/S4 specialization spread, S5 moderate
    "baseline":   (1.00, 1.00),   # paper baseline S1-S5
    "wide":       (1.20, 1.15),   # wider S3-S5 abatement & stronger S1 externalization
}


def run_extended_sensitivity(exio: pd.DataFrame) -> pd.DataFrame:
    """Independent RNG stream (SEED + 11) so sim_sensitivity_s5_premium.csv stays bit-exact."""
    rng2 = np.random.default_rng(sim.SEED + 11)
    n_ext = 2500
    rows: list[dict] = []

    # Part A: Tier 2 HUR labor-hour capture ratio (0.30, 0.55, 0.80)
    for cap in HUR_CAPTURES:
        sim.TIER2_HUR_BETA_CAPTURE = cap
        for regime in ("Global_Simplex", "Worker_MSME_Advocate"):
            truth_pro_all, t2_pro_all, t2_inv_all, t2_s1_all, t3_pro_all, t3_inv_all = [], [], [], [], [], []
            a4_t2_pro, a4_t2_inv = 0.0, 0.0
            for arch in sim.ARCHETYPES:
                s = sim.simulate_archetype(rng2, exio, "WA", arch, n_trials=n_ext)
                w = sim.sample_stakeholder_weights(rng2, n_ext, regime)
                win_tr = sim.evaluate_smaa_winners(*s["Truth"], w)
                win_t2 = sim.evaluate_smaa_winners(*s["Tier2_UBL_Quantity"], w)
                win_t3 = sim.evaluate_smaa_winners(*s["Tier3_UBL_ItemProp"], w)
                truth_pro_all.append(float(np.mean(np.isin(win_tr, [2, 3, 4]))))
                pro = float(np.mean(np.isin(win_t2, [2, 3, 4])))
                inv = float(np.mean(win_t2 != win_tr))
                s1_share = float(np.mean(win_t2 == 0))
                t2_pro_all.append(pro)
                t2_inv_all.append(inv)
                t2_s1_all.append(s1_share)
                t3_pro_all.append(float(np.mean(np.isin(win_t3, [2, 3, 4]))))
                t3_inv_all.append(float(np.mean(win_t3 != win_tr)))
                if arch == "A4_BusinessITServices":
                    a4_t2_pro, a4_t2_inv = pro, inv

            rows.append({
                "check_type": "tier2_hur_capture",
                "parameter_a": f"hur_capture={cap:.2f}",
                "parameter_b": regime,
                "truth_pro": round(float(np.mean(truth_pro_all)), 4),
                "t1_pro": 0.0,
                "t2_pro": round(float(np.mean(t2_pro_all)), 4),
                "t2_inv": round(float(np.mean(t2_inv_all)), 4),
                "t2_s1": round(float(np.mean(t2_s1_all)), 4),
                "a4_t2_pro": round(a4_t2_pro, 4),
                "a4_t2_inv": round(a4_t2_inv, 4),
                "t3_pro": round(float(np.mean(t3_pro_all)), 4),
                "t3_inv": round(float(np.mean(t3_inv_all)), 4),
            })
    sim.TIER2_HUR_BETA_CAPTURE = BASE_HUR_CAPTURE

    # Part B: Supplier profile (S1-S5) discount & abatement dispersion perturbation
    for pi_s1 in S1_DISCOUNTS:
        for mode, (env_mult, soc_mult) in DISPERSION_MODES.items():
            sup = list(BASE)
            # Perturb S1 discount and externalization proportionally
            s1_id, s1_nm, s1_a, s1_b, _ = BASE[0]
            sup[0] = (s1_id, s1_nm, s1_a * env_mult, s1_b * soc_mult, pi_s1)
            # Perturb S3-S5 abatement dispersion
            for j in (2, 3, 4):
                sid, nm, a, b, p = BASE[j]
                sup[j] = (sid, nm, min(0.85, a * env_mult), min(0.85, b * soc_mult), p)
            sim.SUPPLIERS[:] = sup

            acc = {"truth_pro": [], "t1_pro": [], "t2_pro": [], "t2_inv": [], "t2_s1": [], "t3_pro": [], "t3_inv": []}
            a4_t2_pro, a4_t2_inv = 0.0, 0.0
            for arch in sim.ARCHETYPES:
                s = sim.simulate_archetype(rng2, exio, "WA", arch, n_trials=n_ext)
                w = sim.sample_stakeholder_weights(rng2, n_ext, "Global_Simplex")
                win_tr = sim.evaluate_smaa_winners(*s["Truth"], w)
                win_t1 = sim.evaluate_smaa_winners(*s["Tier1_UBL_Monetary"], w)
                win_t2 = sim.evaluate_smaa_winners(*s["Tier2_UBL_Quantity"], w)
                win_t3 = sim.evaluate_smaa_winners(*s["Tier3_UBL_ItemProp"], w)
                pro = lambda x: float(np.mean(np.isin(x, [2, 3, 4])))
                t2p = pro(win_t2)
                t2i = float(np.mean(win_t2 != win_tr))
                acc["truth_pro"].append(pro(win_tr))
                acc["t1_pro"].append(pro(win_t1))
                acc["t2_pro"].append(t2p)
                acc["t2_inv"].append(t2i)
                acc["t2_s1"].append(float(np.mean(win_t2 == 0)))
                acc["t3_pro"].append(pro(win_t3))
                acc["t3_inv"].append(float(np.mean(win_t3 != win_tr)))
                if arch == "A4_BusinessITServices":
                    a4_t2_pro, a4_t2_inv = t2p, t2i
            rows.append({
                "check_type": "supplier_profile_perturbation",
                "parameter_a": f"pi_S1={pi_s1:.2f}",
                "parameter_b": f"dispersion={mode}",
                "truth_pro": round(float(np.mean(acc["truth_pro"])), 4),
                "t1_pro": round(float(np.mean(acc["t1_pro"])), 4),
                "t2_pro": round(float(np.mean(acc["t2_pro"])), 4),
                "t2_inv": round(float(np.mean(acc["t2_inv"])), 4),
                "t2_s1": round(float(np.mean(acc["t2_s1"])), 4),
                "a4_t2_pro": round(a4_t2_pro, 4),
                "a4_t2_inv": round(a4_t2_inv, 4),
                "t3_pro": round(float(np.mean(acc["t3_pro"])), 4),
                "t3_inv": round(float(np.mean(acc["t3_inv"])), 4),
            })
    sim.SUPPLIERS[:] = BASE

    df_ext = pd.DataFrame(rows)
    assert not df_ext.isna().any().any(), "Extended sensitivity table must contain zero NaNs"
    df_ext.to_csv(OUT_EXT, index=False)
    assert (df_ext["t1_pro"] == 0).all(), "Proposition 1 must hold across all profile perturbations"
    return df_ext


def main() -> None:
    rng = np.random.default_rng(sim.SEED + 7)
    exio = pd.read_csv(sim.EXIO_CSV)
    sim.validate_archetype_sectors(exio)
    rows = []
    for scale in SCALES:
        for pi5 in PI_S5:
            sup = list(BASE)
            for j in (2, 3, 4):
                sid, nm, a, b, p = BASE[j]
                sup[j] = (sid, nm, min(0.9, a * scale), min(0.9, b * scale), pi5 if j == 4 else p)
            sim.SUPPLIERS[:] = sup  # patched in place; simulate_archetype reads module-level list
            acc = {"truth_pro": [], "t1_pro": [], "t1_inv": [], "t3_pro": [], "t3_inv": []}
            for arch in sim.ARCHETYPES:
                s = sim.simulate_archetype(rng, exio, "WA", arch, n_trials=N)
                w = sim.sample_stakeholder_weights(rng, N, "Global_Simplex")
                win = {k: sim.evaluate_smaa_winners(*s[k], w) for k in ("Truth", "Tier1_UBL_Monetary", "Tier3_UBL_ItemProp")}
                pro = lambda x: float(np.mean(np.isin(x, [2, 3, 4])))
                acc["truth_pro"].append(pro(win["Truth"]))
                acc["t1_pro"].append(pro(win["Tier1_UBL_Monetary"]))
                acc["t1_inv"].append(float(np.mean(win["Tier1_UBL_Monetary"] != win["Truth"])))
                acc["t3_pro"].append(pro(win["Tier3_UBL_ItemProp"]))
                acc["t3_inv"].append(float(np.mean(win["Tier3_UBL_ItemProp"] != win["Truth"])))
            rows.append({"abatement_scale": scale, "pi_S5": pi5, **{k: round(float(np.mean(v)), 4) for k, v in acc.items()}})
    sim.SUPPLIERS[:] = BASE
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print(df.to_string(index=False))
    assert (df["t1_pro"] == 0).all(), "Proposition 1 must hold for every premium and abatement scale"

    df_ext = run_extended_sensitivity(exio)
    print("\n=== EXTENDED SENSITIVITY (SEED + 11): TIER 2 HUR CAPTURE & S1-S5 PROFILE PERTURBATION ===")
    print(df_ext.to_string(index=False))

    df_k5 = run_multi_indicator_k5_check(exio)
    print("\n=== MULTI-INDICATOR K=5 (GHG + BLUE WATER + ENERGY + LCC + S-LCA) CHECK (SEED + 19) ===")
    print(df_k5.to_string(index=False))

    df_indep = run_independent_premium(exio)
    print("\n=== PRICE PREMIUMS INDEPENDENT OF PERFORMANCE (SEED + 23) ===")
    print(df_indep.to_string(index=False))


# Premium ranges for the independent-price run: the span of the five profiles, and a wider one
INDEP_PREMIUM_RANGES = {"profile_range": (-0.12, 0.18), "wide_range": (-0.20, 0.35)}


def run_independent_premium(exio: pd.DataFrame) -> pd.DataFrame:
    """Break the link between price and performance: every supplier's premium (including the
    conventional one) is drawn uniformly and independently of its emission and social reductions,
    separately for each tender. Weighted-sum ranking, mean across the four product groups."""
    rng = np.random.default_rng(sim.SEED + 23)
    n = 5000
    J = len(sim.SUPPLIERS)
    acc: dict[tuple[str, str, str], dict[str, list[float]]] = {}
    for range_name, (lo, hi) in INDEP_PREMIUM_RANGES.items():
        for arch in sim.ARCHETYPES:
            premiums = rng.uniform(lo, hi, size=(n, J))
            s = sim.simulate_archetype(rng, exio, "WA", arch, n_trials=n, pi_override=premiums)
            for regime in ("Global_Simplex", "Balanced_ESG", "Worker_MSME_Advocate"):
                w = sim.sample_stakeholder_weights(rng, n, regime)
                E, C, S = s["Truth"]
                u = w[:, [0]] * E / E[:, [1]] + w[:, [1]] * C / C[:, [1]] + w[:, [2]] * S / S[:, [1]]
                best = u.min(axis=1)
                win_tr = sim.evaluate_smaa_winners(E, C, S, w)
                win_tr_top = sim.evaluate_smaa_winners(E, C, S, w, method="topsis")
                for tier, mats in s.items():
                    win = sim.evaluate_smaa_winners(*mats, w)
                    win_top = sim.evaluate_smaa_winners(*mats, w, method="topsis")
                    d = acc.setdefault((range_name, regime, tier), {k: [] for k in (
                        "wrong_wsm", "wrong_topsis", "mean_regret_wsm", "random_choice_regret",
                        "cheapest_is_truly_best")})
                    d["wrong_wsm"].append(float(np.mean(win != win_tr)))
                    d["wrong_topsis"].append(float(np.mean(win_top != win_tr_top)))
                    d["mean_regret_wsm"].append(float(np.mean(u[np.arange(n), win] - best)))
                    d["random_choice_regret"].append(float(np.mean(u.mean(axis=1) - best)))
                    d["cheapest_is_truly_best"].append(float(np.mean(s["Truth"][1].argmin(axis=1) == win_tr)))
    df = pd.DataFrame([
        {"premium_range": r, "weight_regime": g, "tier": t,
         **{k: round(float(np.mean(v)), 5) for k, v in d.items()},
         "random_choice_wrong": round(1.0 - 1.0 / J, 4)}
        for (r, g, t), d in acc.items()
    ])
    assert (df.loc[df["tier"] == "Truth", "wrong_wsm"] == 0).all()
    df.to_csv(OUT_INDEP, index=False)
    return df


def _sector_k5_params(exio: pd.DataFrame, region: str, sector_name: str, is_freight: bool = False) -> dict[str, float]:
    base = sim.get_sector_params(exio, region, sector_name)
    row = exio[(exio["region"] == region) & (exio["sector"] == sector_name)]
    ene = float(row["energy_mj_per_eur"].iloc[0]) if not row.empty and pd.notna(row["energy_mj_per_eur"].iloc[0]) else 1.0
    wat = 0.0 if is_freight and base["water"] <= 1e-6 else max(1e-6, base["water"])
    return {**base, "water_pos": wat, "energy_pos": max(1e-4, ene)}


def run_multi_indicator_k5_check(exio: pd.DataFrame) -> pd.DataFrame:
    """Verify K=5 multi-pillar LCSA (GHG, Blue Water, Net Energy, LCC Cost, S-LCA Risk Hours)
    across WA archetypes under Global 5-Simplex Dirichlet(1,1,1,1,1) and Balanced 5-Pillar weights.
    """
    rng5 = np.random.default_rng(sim.SEED + 19)
    n_k5 = 3000
    J = len(sim.SUPPLIERS)
    alpha = np.array([s[2] for s in sim.SUPPLIERS])[None, :]
    beta = np.array([s[3] for s in sim.SUPPLIERS])[None, :]
    pi = np.array([s[4] for s in sim.SUPPLIERS])[None, :]

    rows_k5: list[dict] = []
    tiers_order = [
        "Truth",
        "Tier0_GL_Gross",
        "Tier05_AI_GL",
        "Tier1_UBL_Monetary",
        "Tier2_UBL_Quantity",
        "Tier3_UBL_ItemProp",
    ]
    accum: dict[tuple[str, str], dict[str, list[float]]] = {}

    for arch_key, cfg in sim.ARCHETYPES.items():
        tsec = _sector_k5_params(exio, "WA", cfg["exio_sector"])
        confs = [_sector_k5_params(exio, "WA", cs) for cs in cfg["confuser_sectors"]]
        fsec = _sector_k5_params(exio, "WA", "Other land transportation services", is_freight=True)

        base_spend = 10_000.0
        j_ghg = rng5.lognormal(0.0, 0.035, size=(n_k5, J))
        j_wat = rng5.lognormal(0.0, 0.040, size=(n_k5, J))
        j_ene = rng5.lognormal(0.0, 0.035, size=(n_k5, J))
        j_soc = rng5.lognormal(0.0, 0.035, size=(n_k5, J))
        j_p = rng5.normal(0.0, 0.015, size=(n_k5, J))

        basic_line = base_spend * (1.0 + pi + j_p)
        fr_eur = base_spend * rng5.uniform(*cfg["freight_wedge_range"], size=(n_k5, J))
        tx_rate = rng5.uniform(*cfg["tax_wedge_range"], size=(n_k5, J))
        gross_pay = (basic_line + fr_eur) * (1.0 + tx_rate)

        # Ground-truth physical abatement across GHG, Blue Water (0.85*alpha), and Net Energy (0.90*alpha)
        GHG_tr = base_spend * tsec["ghg"] * (1.0 - alpha) * j_ghg + fr_eur * fsec["ghg"]
        WAT_tr = base_spend * tsec["water_pos"] * (1.0 - 0.85 * alpha) * j_wat + fr_eur * fsec["water_pos"]
        ENE_tr = base_spend * tsec["energy_pos"] * (1.0 - 0.90 * alpha) * j_ene + fr_eur * fsec["energy_pos"]
        COST_tr = basic_line + fr_eur
        SLCA_tr = base_spend * tsec["slca"] * (1.0 - beta) * j_soc + fr_eur * fsec["slca"]

        def _gl_tier(acc_rate: float):
            is_tr = rng5.random((n_k5, J)) < acc_rate
            cidx = rng5.integers(0, len(confs), size=(n_k5, J))
            g_f = np.where(is_tr, tsec["ghg"], np.take([c["ghg"] for c in confs], cidx))
            w_f = np.where(is_tr, tsec["water_pos"], np.take([c["water_pos"] for c in confs], cidx))
            e_f = np.where(is_tr, tsec["energy_pos"], np.take([c["energy_pos"] for c in confs], cidx))
            s_f = np.where(is_tr, tsec["slca"], np.take([c["slca"] for c in confs], cidx))
            return gross_pay * g_f, gross_pay * w_f, gross_pay * e_f, gross_pay, gross_pay * s_f

        mats: dict[str, tuple[np.ndarray, ...]] = {
            "Truth": (GHG_tr, WAT_tr, ENE_tr, COST_tr, SLCA_tr),
            "Tier0_GL_Gross": _gl_tier(0.50),
            "Tier05_AI_GL": _gl_tier(0.88),
            "Tier1_UBL_Monetary": (
                basic_line * tsec["ghg"] + fr_eur * fsec["ghg"],
                basic_line * tsec["water_pos"] + fr_eur * fsec["water_pos"],
                basic_line * tsec["energy_pos"] + fr_eur * fsec["energy_pos"],
                COST_tr,
                basic_line * tsec["slca"] + fr_eur * fsec["slca"],
            ),
        }

        pQ, pL = cfg["tier2_pQ_default"], cfg["tier2_pL_default"]
        mn_g = rng5.lognormal(0.0, 0.04, size=(n_k5, J))
        mn_w = rng5.lognormal(0.0, 0.04, size=(n_k5, J))
        mn_e = rng5.lognormal(0.0, 0.04, size=(n_k5, J))
        mn_s = rng5.lognormal(0.0, 0.04, size=(n_k5, J))

        g_phys = base_spend * tsec["ghg"] * (1.0 - alpha) * j_ghg * mn_g
        w_phys = base_spend * tsec["water_pos"] * (1.0 - 0.85 * alpha) * j_wat * mn_w
        e_phys = base_spend * tsec["energy_pos"] * (1.0 - 0.90 * alpha) * j_ene * mn_e
        s_hur = base_spend * tsec["slca"] * (1.0 - sim.TIER2_HUR_BETA_CAPTURE * beta) * j_soc * mn_s
        s_full = base_spend * tsec["slca"] * (1.0 - beta) * j_soc * mn_s

        mats["Tier2_UBL_Quantity"] = (
            pQ * g_phys + (1.0 - pQ) * basic_line * tsec["ghg"] + fr_eur * fsec["ghg"],
            pQ * w_phys + (1.0 - pQ) * basic_line * tsec["water_pos"] + fr_eur * fsec["water_pos"],
            pQ * e_phys + (1.0 - pQ) * basic_line * tsec["energy_pos"] + fr_eur * fsec["energy_pos"],
            COST_tr,
            pL * s_hur + (1.0 - pL) * basic_line * tsec["slca"] + fr_eur * fsec["slca"],
        )
        mats["Tier3_UBL_ItemProp"] = (
            0.95 * g_phys + 0.05 * basic_line * tsec["ghg"] + fr_eur * fsec["ghg"],
            0.95 * w_phys + 0.05 * basic_line * tsec["water_pos"] + fr_eur * fsec["water_pos"],
            0.95 * e_phys + 0.05 * basic_line * tsec["energy_pos"] + fr_eur * fsec["energy_pos"],
            COST_tr,
            0.95 * s_full + 0.05 * basic_line * tsec["slca"] + fr_eur * fsec["slca"],
        )

        # Sample 5-indicator weights: (1) Global_5Simplex Dirichlet(1,1,1,1,1);
        # (2) Pillar_Balanced_K5 where E-total (w_ghg+w_wat+w_ene), w_cost, w_slca each >= 0.20
        w_glob5 = rng5.dirichlet([1.0, 1.0, 1.0, 1.0, 1.0], size=n_k5)
        raw_b = rng5.dirichlet([1.0, 1.0, 1.0], size=n_k5 * 8)
        raw_b = raw_b[(raw_b[:, 0] >= 0.20) & (raw_b[:, 1] >= 0.20) & (raw_b[:, 2] >= 0.20)][:n_k5]
        e_sub = rng5.dirichlet([1.0, 1.0, 1.0], size=n_k5)
        w_bal5 = np.column_stack([
            raw_b[:, 0:1] * e_sub,
            raw_b[:, 1:2],
            raw_b[:, 2:3],
        ])

        def _win5(tup: tuple[np.ndarray, ...], w5: np.ndarray) -> np.ndarray:
            dis = sum(w5[:, [idx]] * (arr / arr[:, [1]]) for idx, arr in enumerate(tup))
            return np.argmin(dis, axis=1)

        for reg_name, w5 in (("Global_5Simplex", w_glob5), ("Balanced_K5_ESG", w_bal5)):
            win_tr5 = _win5(mats["Truth"], w5)
            for t_name in tiers_order:
                win_t = _win5(mats[t_name], w5)
                key = (reg_name, t_name)
                if key not in accum:
                    accum[key] = {"s1": [], "s5": [], "pro": [], "inv": []}
                accum[key]["s1"].append(float(np.mean(win_t == 0)))
                accum[key]["s5"].append(float(np.mean(win_t == 4)))
                accum[key]["pro"].append(float(np.mean(np.isin(win_t, [2, 3, 4]))))
                accum[key]["inv"].append(float(np.mean(win_t != win_tr5)))

    for reg_name in ("Global_5Simplex", "Balanced_K5_ESG"):
        for t_name in tiers_order:
            d = accum[(reg_name, t_name)]
            rows_k5.append({
                "weight_regime": reg_name,
                "tier": t_name,
                "b1_S1_lowcost": round(float(np.mean(d["s1"])), 4),
                "b1_S5_integrated": round(float(np.mean(d["s5"])), 4),
                "b1_pro_sustainability_sum": round(float(np.mean(d["pro"])), 4),
                "decision_inversion_rate_k5": round(float(np.mean(d["inv"])), 4),
            })

    df_k5 = pd.DataFrame(rows_k5)
    # With stochastic supplier-specific freight wedges fr_eur, Tier 1 pro-sustainability win share is 0.00% (or <= 0.1% boundary jitter)
    assert (df_k5.loc[df_k5["tier"] == "Tier1_UBL_Monetary", "b1_pro_sustainability_sum"] <= 0.002).all()
    df_k5.to_csv(OUT_K5, index=False)
    return df_k5


if __name__ == "__main__":
    main()
