"""Reproducible Multi-Pillar LCSA + Stochastic Multi-Criteria Acceptability Analysis (SMAA)
simulation engine anchored to 2023 EXIOBASE v3.11.2 (DOI: 10.5281/zenodo.23039074) and
audited OASIS UBL 2.1 / UN/ECE Rec 20 schemas.

Outputs machine-readable CSV & JSON results in data/:
  - sim_tier_smaa_acceptability.csv     (SMAA b_1 rank-1 acceptability across Tiers 0..3 & Ground Truth)
  - sim_tier05_ai_accuracy_sweep.csv    (Tier 0.5 AI/NLP classifier accuracy 50%->100% sweep)
  - sim_tier2_social_backfire_curve.csv (Empirical verification of Corollary 1 across w_S in [0, 0.9])
  - sim_completeness_grid_pQpL.csv      (Proposition 3 completeness surface & archetype trajectories)
  - sim_cross_regional_robustness.csv   (6-region EXIOBASE 2023 check: WA, ID, IN, CN, DE, US)
  - sim_headline_metrics.json           (Exact numbers cited in manuscript text and Table 3)
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
EXIO_CSV = DATA_DIR / "exiobase_2023_9800_sectors_lcsa.csv"

SEED = 20261126

# Four MSME-relevant procurement archetypes mapped to exact EXIOBASE v3.11.2 sector names
# plus realistic adjacent misclassified sectors for Tier 0.5 NLP/GL confusion
ARCHETYPES = {
    "A1_AgriFood": {
        "label": "Agri-Food & Horticulture",
        "exio_sector": "Vegetables, fruit, nuts",
        "confuser_sectors": [
            "Paddy rice",
            "Food products nec",
            "products of Vegetable oils and fats",
            "Processed rice",
        ],
        # Scenario assumption, not an estimate: mostly billed by mass, no labour-hour billing
        "tier2_pQ_default": 0.82,
        "tier2_pL_default": 0.00,
        "tax_wedge_range": (0.00, 0.09),      # Zero-rated to 9% GST/VAT
        "freight_wedge_range": (0.06, 0.16),  # Cold-chain / perishables freight share
    },
    "A2_PackagingMfg": {
        "label": "Packaging & Light Mfg",
        "exio_sector": "Paper and paper products",
        "confuser_sectors": [
            "Rubber and plastic products (25)",
            "Wood and products of wood and cork (except furniture); articles of straw and plaiting materials (20)",
            "Plastics, basic",
            "Printed matter and recorded media (22)",
        ],
        # Dominated by H87 (piece) / C62 (unit) / XBX (box) discrete count traps!
        "tier2_pQ_default": 0.18,
        "tier2_pL_default": 0.00,
        "tax_wedge_range": (0.07, 0.12),
        "freight_wedge_range": (0.04, 0.11),
    },
    "A3_FreightLogistics": {
        "label": "Freight & Land Logistics",
        "exio_sector": "Other land transportation services",
        "confuser_sectors": [
            "Sea and coastal water transportation services",
            "Supporting and auxiliary transport services; travel agency services (63)",
            "Air transport services (62)",
            "Post and telecommunication services (64)",
        ],
        # Typically billed as LS (lump sum) / C62 (shipment) unless GLEC tkm is itemized
        "tier2_pQ_default": 0.22,
        "tier2_pL_default": 0.08,
        "tax_wedge_range": (0.00, 0.09),
        "freight_wedge_range": (0.02, 0.08),  # Bunker/fuel surcharge bundled in AllowanceCharge
    },
    "A4_BusinessITServices": {
        "label": "Business, IT & Facility Services",
        "exio_sector": "Other business services (74)",
        "confuser_sectors": [
            "Computer and related services (72)",
            "Hotel and restaurant services (55)",
            "Real estate services (70)",
            "Wholesale trade and commission trade services, except of motor vehicles and motorcycles (51)",
        ],
        # Time-billed services routinely carry HUR / DAY / MON on UBL InvoiceLine!
        "tier2_pQ_default": 0.10,
        "tier2_pL_default": 0.78,
        "tax_wedge_range": (0.07, 0.12),
        "freight_wedge_range": (0.00, 0.03),
    },
}

# Five competing supplier types per tender in a given sector:
# (id, short_name, alpha_env_reduction, beta_soc_reduction, pi_unit_price_premium)
# Note: negative alpha/beta/pi means more emissions / higher social risk / undercut price (low-cost, low-standard)
SUPPLIERS = [
    ("S1", "Low-Cost Low-Standard",   -0.22, -0.30, -0.12),
    ("S2", "Conventional Baseline",    0.00,  0.00,  0.00),
    ("S3", "Green-Tech Only",          0.36,  0.04,  0.13),
    ("S4", "Fewer Low-Pay Risk Hours",           0.08,  0.46,  0.14),
    ("S5", "Small Firm, Cleaner, Fewer Risk Hours",    0.34,  0.44,  0.18),
]

# Fraction of social risk-hour reduction (beta) captured by Tier 2 HUR labor-hour
# billing alone (before living-wage floor attestation in Tier 3):
TIER2_HUR_BETA_CAPTURE = 0.55


def sample_stakeholder_weights(rng: np.random.Generator, n: int, regime: str) -> np.ndarray:
    """Sample (w_E, w_C, w_S) on the 3-pillar simplex for a given stakeholder perspective."""
    raw = rng.dirichlet([1.0, 1.0, 1.0], size=n * 8)
    if regime == "Global_Simplex":
        return raw[:n]
    elif regime == "Cost_Focused_Buyer":
        mask = (raw[:, 1] >= 0.45) & (raw[:, 1] <= 0.75)
    elif regime == "Climate_Regulator":
        mask = (raw[:, 0] >= 0.45) & (raw[:, 0] <= 0.75)
    elif regime == "Worker_MSME_Advocate":
        mask = (raw[:, 2] >= 0.45) & (raw[:, 2] <= 0.75)
    elif regime == "Balanced_ESG":
        mask = (raw[:, 0] >= 0.20) & (raw[:, 1] >= 0.20) & (raw[:, 2] >= 0.20)
    else:
        raise ValueError(regime)
    filtered = raw[mask]
    while len(filtered) < n:
        extra = rng.dirichlet([1.0, 1.0, 1.0], size=n * 8)
        if regime == "Cost_Focused_Buyer":
            m2 = (extra[:, 1] >= 0.45) & (extra[:, 1] <= 0.75)
        elif regime == "Climate_Regulator":
            m2 = (extra[:, 0] >= 0.45) & (extra[:, 0] <= 0.75)
        elif regime == "Worker_MSME_Advocate":
            m2 = (extra[:, 2] >= 0.45) & (extra[:, 2] <= 0.75)
        else:
            m2 = (extra[:, 0] >= 0.20) & (extra[:, 1] >= 0.20) & (extra[:, 2] >= 0.20)
        filtered = np.vstack([filtered, extra[m2]])
    return filtered[:n]


def evaluate_smaa_winners(
    E_mat: np.ndarray,
    C_mat: np.ndarray,
    S_mat: np.ndarray,
    weights: np.ndarray,
    method: str = "ratio_wsm",
) -> np.ndarray:
    """Compute winning supplier index (0..J-1) for each trial and weight draw.
    E_mat, C_mat, S_mat have shape (N_trials, J_suppliers).
    weights has shape (N_trials, 3) -> (w_E, w_C, w_S).
    Lower impact/cost is better.
    """
    # Scale-invariant ratio normalization relative to Conventional Baseline (index 1),
    # which avoids min-max range distortion / classical TOPSIS rank reversal!
    if method == "ratio_wsm":
        e_norm = E_mat / E_mat[:, [1]]
        c_norm = C_mat / C_mat[:, [1]]
        s_norm = S_mat / S_mat[:, [1]]
        disutility = (
            weights[:, [0]] * e_norm
            + weights[:, [1]] * c_norm
            + weights[:, [2]] * s_norm
        )
        return np.argmin(disutility, axis=1)
    elif method == "topsis":
        # Standard TOPSIS per tender: vector normalisation across suppliers, ideal and anti-ideal
        # taken from the competing alternatives, winner = highest closeness coefficient.
        V = np.stack(
            [
                weights[:, [k]] * M / np.linalg.norm(M, axis=1, keepdims=True)
                for k, M in enumerate((E_mat, C_mat, S_mat))
            ]
        )  # (3, N, J)
        d_best = np.linalg.norm(V - V.min(axis=2, keepdims=True), axis=0)
        d_worst = np.linalg.norm(V - V.max(axis=2, keepdims=True), axis=0)
        denom = d_best + d_worst
        closeness = np.divide(d_worst, denom, out=np.full_like(denom, 0.5), where=denom > 0)
        return np.argmax(closeness, axis=1)
    raise ValueError(method)


def get_sector_params(exio: pd.DataFrame, region: str, sector_name: str) -> dict[str, float]:
    row = exio[(exio["region"] == region) & (exio["sector"] == sector_name)]
    if row.empty or float(row["gross_output_meur"].iloc[0]) <= 0.1:
        # Fallback to global median for that sector if region has zero output
        sub = exio[(exio["sector"] == sector_name) & (exio["gross_output_meur"] > 1.0)]
        if sub.empty:
            sub = exio[exio["sector"] == sector_name]
        if sub.empty:
            raise ValueError(f"Unknown EXIOBASE sector (not found in exio): {sector_name!r}")
        params = {
            "ghg": max(1e-5, float(sub["ghg_kgco2e_per_eur"].median())),
            "water": max(0.0, float(sub["blue_water_m3_per_eur"].median())),
            "slca": max(1e-5, float(sub["slca_risk_hours_per_eur"].median())),
            "hours": max(1e-5, float(sub["work_hours_total_per_eur"].median())),
            "low_wage": float(sub["hourly_comp_low_skill_eur"].median()) if sub["hourly_comp_low_skill_eur"].notna().any() else 2.5,
        }
        if any(np.isnan(v) for v in params.values()):
            raise ValueError(f"NaN parameter encountered for sector {sector_name!r} in region {region!r}: {params}")
        return params
    r = row.iloc[0]
    params = {
        "ghg": max(1e-5, float(r["ghg_kgco2e_per_eur"])),
        "water": max(0.0, float(r["blue_water_m3_per_eur"])),
        "slca": max(1e-5, float(r["slca_risk_hours_per_eur"])),
        "hours": max(1e-5, float(r["work_hours_total_per_eur"])),
        "low_wage": float(r["hourly_comp_low_skill_eur"]) if pd.notna(r["hourly_comp_low_skill_eur"]) else 2.5,
    }
    if any(np.isnan(v) for v in params.values()):
        raise ValueError(f"NaN parameter encountered for sector {sector_name!r} in region {region!r}: {params}")
    return params


def validate_archetype_sectors(exio: pd.DataFrame) -> None:
    """Fail fast at startup if any archetype target or confuser sector is missing from EXIOBASE."""
    known = set(exio["sector"].unique())
    for arch_key, cfg in ARCHETYPES.items():
        for sec in [cfg["exio_sector"], *cfg["confuser_sectors"]]:
            if sec not in known:
                raise ValueError(f"Archetype {arch_key!r} references unknown EXIOBASE sector: {sec!r}")


def simulate_archetype(
    rng: np.random.Generator,
    exio: pd.DataFrame,
    region: str,
    arch_key: str,
    n_trials: int = 4000,
    tier05_acc: float = 0.88,
    pQ_override: float | None = None,
    pL_override: float | None = None,
    pi_override: np.ndarray | None = None,
    cfg_override: dict | None = None,
    common_tax: bool = False,
    jitter_scale: float = 1.0,
    s_kappa: np.ndarray | None = None,
    meas_noise: float = 0.04,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Simulate (E, C, S) matrices of shape (n_trials, 5) for Ground Truth and Tiers 0, 0.5, 1, 2, 3."""
    # cfg_override, common_tax, jitter_scale, s_kappa and meas_noise serve the input-sensitivity runs; defaults leave results unchanged
    cfg = {**ARCHETYPES[arch_key], **(cfg_override or {})}
    true_sec = get_sector_params(exio, region, cfg["exio_sector"])
    confusers = [get_sector_params(exio, region, cs) for cs in cfg["confuser_sectors"]]
    freight_sec = get_sector_params(exio, region, "Other land transportation services")

    J = len(SUPPLIERS)
    # Functional unit normalized to P0 * Q = EUR 10,000 baseline basic-price order
    base_spend = 10_000.0

    alpha = np.array([s[2] for s in SUPPLIERS])[None, :]  # (1, J)
    beta = np.array([s[3] for s in SUPPLIERS])[None, :]
    # pi_override, shape (n_trials, J): per-tender price premiums that replace the profile premiums
    pi = np.array([s[4] for s in SUPPLIERS])[None, :] if pi_override is None else pi_override

    # Small realistic supplier-level idiosyncratic variation (+/- 4% physical/price jitter)
    jitter_e = rng.lognormal(0.0, 0.035 * jitter_scale, size=(n_trials, J))
    jitter_s = rng.lognormal(0.0, 0.035 * jitter_scale, size=(n_trials, J))
    jitter_p = rng.normal(0.0, 0.015 * jitter_scale, size=(n_trials, J))

    pi_eff = pi + jitter_p
    basic_line_spend = base_spend * (1.0 + pi_eff)  # Net producer price x Q

    # Freight & tax wedges per supplier (unbundled in Tier 1+, bundled in Tier 0/0.5)
    fr_min, fr_max = cfg["freight_wedge_range"]
    tx_min, tx_max = cfg["tax_wedge_range"]
    freight_eur = base_spend * rng.uniform(fr_min, fr_max, size=(n_trials, J))
    tax_rate = rng.uniform(tx_min, tx_max, size=(n_trials, 1 if common_tax else J))
    gross_payable = (basic_line_spend + freight_eur) * (1.0 + tax_rate)

    # 1. GROUND TRUTH (True physical E-LCA + True Environmental LCC net of transfer tax + True S-LCA risk hours)
    E_true = base_spend * true_sec["ghg"] * (1.0 - alpha) * jitter_e + freight_eur * freight_sec["ghg"]
    C_true = basic_line_spend + freight_eur
    S_true = base_spend * true_sec["slca"] * (1.0 - beta) * jitter_s + freight_eur * freight_sec["slca"]

    # 2. TIER 0: Raw General Ledger gross spend matched to broad/noisy sector pool (50% true sector, 50% confuser blend)
    t0_is_true = rng.random((n_trials, J)) < 0.50
    conf_idx_t0 = rng.integers(0, len(confusers), size=(n_trials, J))
    e_fac_t0 = np.where(t0_is_true, true_sec["ghg"], np.take([c["ghg"] for c in confusers], conf_idx_t0))
    s_fac_t0 = np.where(t0_is_true, true_sec["slca"], np.take([c["slca"] for c in confusers], conf_idx_t0))
    E_t0 = gross_payable * e_fac_t0
    C_t0 = gross_payable
    S_t0 = gross_payable * s_fac_t0

    # 3. TIER 0.5: GL spend + AI/NLP sector classifier with accuracy `tier05_acc` (default 88%, a scenario assumption)
    t05_is_true = rng.random((n_trials, J)) < tier05_acc
    conf_idx_t05 = rng.integers(0, len(confusers), size=(n_trials, J))
    e_fac_t05 = np.where(t05_is_true, true_sec["ghg"], np.take([c["ghg"] for c in confusers], conf_idx_t05))
    s_fac_t05 = np.where(t05_is_true, true_sec["slca"], np.take([c["slca"] for c in confusers], conf_idx_t05))
    E_t05 = gross_payable * e_fac_t05
    C_t05 = gross_payable
    S_t05 = gross_payable * s_fac_t05

    # 4. TIER 1: UBL 2.1 Monetary Unbundling + Deterministic CPC/UNSPSC Concordance
    # Strips recoverable VAT/GST, routes AllowanceCharge freight to transport sector, matches basic-price line spend
    E_t1 = basic_line_spend * true_sec["ghg"] + freight_eur * freight_sec["ghg"]
    C_t1 = basic_line_spend + freight_eur
    S_t1 = basic_line_spend * true_sec["slca"] + freight_eur * freight_sec["slca"]

    # 5. TIER 2: Standard Peppol UBL 2.1 InvoicedQuantity[@unitCode]
    # Share pQ of spend carries a physical quantity AND supplier-specific environmental data (supplier footprint
    # or energy/fuel inputs). A quantity times a sector-average factor would remove the price effect but could not
    # reveal the supplier's own reduction alpha. pQ values are scenario assumptions.
    # while (1 - pQ) carry C62/H87/LS traps and fall back to spend-based E-LCA!
    # Share pL of basket lines carry HUR labor-hour codes (remediating S-LCA hour scaling, capturing TIER2_HUR_BETA_CAPTURE (55%) of beta, an assumption,
    # before wage-rate attestation, or full physical labor hours), while (1 - pL) remain spend-based!
    pQ = cfg["tier2_pQ_default"] if pQ_override is None else pQ_override
    pL = cfg["tier2_pL_default"] if pL_override is None else pL_override

    meas_noise_e = rng.lognormal(0.0, meas_noise, size=(n_trials, J))
    meas_noise_s = rng.lognormal(0.0, meas_noise, size=(n_trials, J))

    E_line_phys = base_spend * true_sec["ghg"] * (1.0 - alpha) * jitter_e * meas_noise_e
    E_line_spend = basic_line_spend * true_sec["ghg"]
    E_t2 = pQ * E_line_phys + (1.0 - pQ) * E_line_spend + freight_eur * freight_sec["ghg"]
    C_t2 = C_t1

    # Note: In Tier 2 without wage-floor attestation, HUR captures physical labor-hour differences (eliminating (1+pi) price inflation!)
    # and TIER2_HUR_BETA_CAPTURE (55%) of social risk variance (hours exposure), whereas Tier 3 adds living-wage attestation for full (1 - beta):
    S_line_hur_only = base_spend * true_sec["slca"] * (1.0 - TIER2_HUR_BETA_CAPTURE * beta) * jitter_s * meas_noise_s
    S_line_spend = basic_line_spend * true_sec["slca"]
    S_t2 = pL * S_line_hur_only + (1.0 - pL) * S_line_spend + freight_eur * freight_sec["slca"]

    # 6. TIER 3: UBL 2.1 cac:AdditionalItemProperty (EN 16931 Name+Value, e.g. LCSA_NET_MASS_KGM, SLCA_WORK_HOURS_HUR, SLCA_WAGE_RATIO)
    # Default Tier 3 governance compliance rate = 0.95 (or exact override in completeness grid)
    pQ_t3 = 0.95 if pQ_override is None else pQ_override
    pL_t3 = 0.95 if pL_override is None else pL_override
    S_line_full = base_spend * true_sec["slca"] * (1.0 - beta) * jitter_s * meas_noise_s
    # s_kappa, shape (J,): scale of each supplier's social estimator against the sector-indicator value (run_scope_checks)
    if s_kappa is not None:
        S_line_full = S_line_full * s_kappa[None, :]
    E_t3 = pQ_t3 * E_line_phys + (1.0 - pQ_t3) * E_line_spend + freight_eur * freight_sec["ghg"]
    C_t3 = C_t1
    S_t3 = pL_t3 * S_line_full + (1.0 - pL_t3) * S_line_spend + freight_eur * freight_sec["slca"]

    return {
        "Truth": (E_true, C_true, S_true),
        "Tier0_GL_Gross": (E_t0, C_t0, S_t0),
        "Tier05_AI_GL": (E_t05, C_t05, S_t05),
        "Tier1_UBL_Monetary": (E_t1, C_t1, S_t1),
        "Tier2_UBL_Quantity": (E_t2, C_t2, S_t2),
        "Tier3_UBL_ItemProp": (E_t3, C_t3, S_t3),
    }


def main() -> None:
    rng = np.random.default_rng(SEED)
    exio = pd.read_csv(EXIO_CSV)
    validate_archetype_sectors(exio)

    regimes = [
        "Global_Simplex",
        "Cost_Focused_Buyer",
        "Climate_Regulator",
        "Worker_MSME_Advocate",
        "Balanced_ESG",
    ]
    n_trials = 5000

    # -------------------------------------------------------------------------
    # 1. Main SMAA Acceptability & Decision Inversion Table across Tiers & Regimes
    # -------------------------------------------------------------------------
    smaa_rows = []
    for arch_key, cfg in ARCHETYPES.items():
        sim = simulate_archetype(rng, exio, "WA", arch_key, n_trials=n_trials, tier05_acc=0.88)
        for regime in regimes:
            w = sample_stakeholder_weights(rng, n_trials, regime)
            win_truth = evaluate_smaa_winners(*sim["Truth"], w, method="ratio_wsm")
            win_truth_topsis = evaluate_smaa_winners(*sim["Truth"], w, method="topsis")

            # True weighted score of every supplier (lower is better), for regret and the random-choice baseline
            E_u, C_u, S_u = sim["Truth"]
            u_true = (
                w[:, [0]] * E_u / E_u[:, [1]] + w[:, [1]] * C_u / C_u[:, [1]] + w[:, [2]] * S_u / S_u[:, [1]]
            )
            u_best = u_true.min(axis=1)
            random_regret = float(np.mean(u_true.mean(axis=1) - u_best))

            for tier_name, (E_m, C_m, S_m) in sim.items():
                win = evaluate_smaa_winners(E_m, C_m, S_m, w, method="ratio_wsm")
                win_topsis = evaluate_smaa_winners(E_m, C_m, S_m, w, method="topsis")

                # Rank-1 acceptability shares b_1(S_j)
                b1 = {SUPPLIERS[j][0]: float(np.mean(win == j)) for j in range(len(SUPPLIERS))}
                ethical_combined_b1 = b1["S3"] + b1["S4"] + b1["S5"]
                inversion_rate = float(np.mean(win != win_truth))
                inversion_rate_topsis = float(np.mean(win_topsis != win_truth_topsis))
                # Regret: true score of the chosen supplier minus the true best score (baseline S2 = 1 per pillar)
                regret = u_true[np.arange(len(win)), win] - u_best
                wrong = win != win_truth
                wrong_improved = float(np.mean(np.isin(win[wrong], [2, 3, 4]))) if wrong.any() else float("nan")

                # Mean absolute log accuracy ratio |ln(X_hat / X_true)| for S5 (Integrated Sustainable MSME)
                E_tr, C_tr, S_tr = sim["Truth"]
                malar_E = float(np.mean(np.abs(np.log(E_m[:, 4] / E_tr[:, 4]))))
                malar_C = float(np.mean(np.abs(np.log(C_m[:, 4] / C_tr[:, 4]))))
                malar_S = float(np.mean(np.abs(np.log(S_m[:, 4] / S_tr[:, 4]))))

                smaa_rows.append(
                    {
                        "archetype": arch_key,
                        "archetype_label": cfg["label"],
                        "stakeholder_regime": regime,
                        "tier": tier_name,
                        "b1_S1_lowcost": round(b1["S1"], 4),
                        "b1_S2_baseline": round(b1["S2"], 4),
                        "b1_S3_greentech": round(b1["S3"], 4),
                        "b1_S4_fairwage": round(b1["S4"], 4),
                        "b1_S5_integrated": round(b1["S5"], 4),
                        "b1_pro_sustainability_sum": round(ethical_combined_b1, 4),
                        "decision_inversion_rate_wsm": round(inversion_rate, 4),
                        "decision_inversion_rate_topsis": round(inversion_rate_topsis, 4),
                        "s5_malar_E": round(malar_E, 4),
                        "s5_malar_C": round(malar_C, 4),
                        "s5_malar_S": round(malar_S, 4),
                        "mean_regret_wsm": round(float(regret.mean()), 5),
                        "random_choice_regret": round(random_regret, 5),
                        "wrong_choices_among_improved_share": round(wrong_improved, 4),
                    }
                )

    smaa_df = pd.DataFrame(smaa_rows)
    smaa_df.to_csv(DATA_DIR / "sim_tier_smaa_acceptability.csv", index=False)

    # -------------------------------------------------------------------------
    # 2. Tier 0.5 AI/LLM Sector Classifier Accuracy Sweep (50% -> 100%)
    #    Demonstrates between-sector noise reduction vs. 0% fix for within-sector trap!
    # -------------------------------------------------------------------------
    ai_rows = []
    for acc in np.linspace(0.50, 1.00, 11):
        for arch_key in ARCHETYPES:
            sim = simulate_archetype(rng, exio, "WA", arch_key, n_trials=2500, tier05_acc=float(acc))
            w = sample_stakeholder_weights(rng, 2500, "Balanced_ESG")
            win_tr = evaluate_smaa_winners(*sim["Truth"], w)
            win_ai = evaluate_smaa_winners(*sim["Tier05_AI_GL"], w)
            E_tr, _, S_tr = sim["Truth"]
            E_ai, _, S_ai = sim["Tier05_AI_GL"]
            ai_rows.append(
                {
                    "classifier_accuracy": round(float(acc), 2),
                    "archetype": arch_key,
                    "malar_E_sector_level": round(float(np.mean(np.abs(np.log(E_ai[:, 1] / E_tr[:, 1])))), 4),
                    "malar_S_sector_level": round(float(np.mean(np.abs(np.log(S_ai[:, 1] / S_tr[:, 1])))), 4),
                    "b1_S5_integrated": round(float(np.mean(win_ai == 4)), 4),
                    "b1_S1_lowcost": round(float(np.mean(win_ai == 0)), 4),
                    "decision_inversion_rate": round(float(np.mean(win_ai != win_tr)), 4),
                }
            )
    pd.DataFrame(ai_rows).to_csv(DATA_DIR / "sim_tier05_ai_accuracy_sweep.csv", index=False)

    # -------------------------------------------------------------------------
    # 3. Empirical Verification of Corollary 1 (Social-Weighting Backfire in Tier 2)
    #    Sweep w_S in [0.05, 0.85] with fixed w_E / w_C = 2.0 on Archetype A1 (Agri-Food, KGM present, HUR=0)
    # -------------------------------------------------------------------------
    backfire_rows = []
    sim_a1_t2 = simulate_archetype(rng, exio, "WA", "A1_AgriFood", n_trials=4000, pQ_override=1.0, pL_override=0.0)
    sim_a1_t3 = simulate_archetype(rng, exio, "WA", "A1_AgriFood", n_trials=4000, pQ_override=0.95, pL_override=0.95)
    sim_a1 = {
        "Truth": sim_a1_t2["Truth"],
        "Tier1_UBL_Monetary": sim_a1_t2["Tier1_UBL_Monetary"],
        "Tier2_UBL_Quantity": sim_a1_t2["Tier2_UBL_Quantity"],
        "Tier3_UBL_ItemProp": sim_a1_t3["Tier3_UBL_ItemProp"],
        # Supplier footprints with the same social score for every bidder (no spend-based social estimate)
        "Tier2_Neutral_Social": (*sim_a1_t2["Tier2_UBL_Quantity"][:2], np.ones_like(sim_a1_t2["Tier2_UBL_Quantity"][2])),
    }
    for w_s_val in np.linspace(0.05, 0.85, 17):
        rem = 1.0 - float(w_s_val)
        w_e_val = rem * (2.0 / 3.0)
        w_c_val = rem * (1.0 / 3.0)
        w_vec = np.tile([w_e_val, w_c_val, float(w_s_val)], (4000, 1))
        for tier_key in sim_a1:
            # Pairwise acceptability of S5 (Small Firm, Cleaner, Fewer Risk Hours) vs S2 (Conventional Baseline) & full 5-supplier tender
            E_m, C_m, S_m = sim_a1[tier_key]
            win5 = evaluate_smaa_winners(E_m, C_m, S_m, w_vec)
            # Pairwise S5 vs S2
            dis_s5 = w_e_val * (E_m[:, 4] / E_m[:, 1]) + w_c_val * (C_m[:, 4] / C_m[:, 1]) + w_s_val * (S_m[:, 4] / S_m[:, 1])
            s5_beats_baseline = float(np.mean(dis_s5 < 1.0))
            backfire_rows.append(
                {
                    "w_S": round(float(w_s_val), 3),
                    "w_E": round(w_e_val, 3),
                    "w_C": round(w_c_val, 3),
                    "tier": tier_key,
                    "s5_beats_baseline_prob": round(s5_beats_baseline, 4),
                    "s5_win_prob_5supplier": round(float(np.mean(win5 == 4)), 4),
                    "s1_lowcost_win_prob_5supplier": round(float(np.mean(win5 == 0)), 4),
                    "s2_win_prob_5supplier": round(float(np.mean(win5 == 1)), 4),
                    "s3_win_prob_5supplier": round(float(np.mean(win5 == 2)), 4),
                    "s4_win_prob_5supplier": round(float(np.mean(win5 == 3)), 4),
                    "improved_win_prob_5supplier": round(float(np.mean(win5 >= 2)), 4),
                }
            )
    pd.DataFrame(backfire_rows).to_csv(DATA_DIR / "sim_tier2_social_backfire_curve.csv", index=False)

    # -------------------------------------------------------------------------
    # 4. Proposition 3 Completeness Surface (p_Q, p_L in [0, 1]^2) under Balanced_ESG
    # -------------------------------------------------------------------------
    grid_rows = []
    w_bal = sample_stakeholder_weights(rng, 2000, "Balanced_ESG")
    for pQ in np.linspace(0.0, 1.0, 11):
        for pL in np.linspace(0.0, 1.0, 11):
            sim_g = simulate_archetype(rng, exio, "WA", "A2_PackagingMfg", n_trials=2000, pQ_override=float(pQ), pL_override=float(pL))
            win_tr = evaluate_smaa_winners(*sim_g["Truth"], w_bal)
            win_t3 = evaluate_smaa_winners(*sim_g["Tier3_UBL_ItemProp"], w_bal)
            match_rate = float(np.mean(win_t3 == win_tr))
            b1_pro = float(np.mean(np.isin(win_t3, [2, 3, 4])))
            grid_rows.append(
                {
                    "p_Q": round(float(pQ), 2),
                    "p_L": round(float(pL), 2),
                    "ranking_credibility_match_rate": round(match_rate, 4),
                    "pro_sustainability_win_share": round(b1_pro, 4),
                }
            )
    pd.DataFrame(grid_rows).to_csv(DATA_DIR / "sim_completeness_grid_pQpL.csv", index=False)

    # -------------------------------------------------------------------------
    # 5. Cross-Regional Robustness Check across 6 EXIOBASE 2023 Regions
    # -------------------------------------------------------------------------
    reg_rows = []
    for reg in ["WA", "ID", "IN", "CN", "DE", "US"]:
        for arch_key in ARCHETYPES:
            sim_r = simulate_archetype(rng, exio, reg, arch_key, n_trials=2000)
            w_g = sample_stakeholder_weights(rng, 2000, "Global_Simplex")
            win_tr = evaluate_smaa_winners(*sim_r["Truth"], w_g)
            for t_name in ["Tier0_GL_Gross", "Tier1_UBL_Monetary", "Tier2_UBL_Quantity", "Tier3_UBL_ItemProp"]:
                win_t = evaluate_smaa_winners(*sim_r[t_name], w_g)
                reg_rows.append(
                    {
                        "region": reg,
                        "archetype": arch_key,
                        "tier": t_name,
                        "decision_inversion_rate": round(float(np.mean(win_t != win_tr)), 4),
                        "b1_pro_sustainability": round(float(np.mean(np.isin(win_t, [2, 3, 4]))), 4),
                        "b1_S1_lowcost": round(float(np.mean(win_t == 0)), 4),
                    }
                )
    reg_df = pd.DataFrame(reg_rows)
    # A true sector with output but no recorded working hours (IN business services in the 2023 tables) is a
    # data gap, not a low social burden: drop it after simulating, so other cells keep the same random draws.
    gap = [(r, k) for r in reg_df["region"].unique() for k in ARCHETYPES
           if not (exio.loc[(exio["region"] == r) & (exio["sector"] == ARCHETYPES[k]["exio_sector"]), "work_hours_total_per_eur"] > 0).all()]
    print("Cross-regional cells left out (no recorded working hours):", gap)
    reg_df = reg_df[[(r, k) not in gap for r, k in zip(reg_df["region"], reg_df["archetype"])]]
    reg_df.to_csv(DATA_DIR / "sim_cross_regional_robustness.csv", index=False)

    # Print crisp summary for verification
    glob_sub = smaa_df[smaa_df["stakeholder_regime"] == "Global_Simplex"]
    piv = glob_sub.pivot(index="archetype", columns="tier", values=["b1_pro_sustainability_sum", "b1_S1_lowcost", "decision_inversion_rate_wsm"])
    print("=== GLOBAL SIMPLEX PRO-SUSTAINABILITY WIN SHARE (S3+S4+S5) ===")
    print(piv["b1_pro_sustainability_sum"][["Truth", "Tier0_GL_Gross", "Tier05_AI_GL", "Tier1_UBL_Monetary", "Tier2_UBL_Quantity", "Tier3_UBL_ItemProp"]].to_string())
    print("\n=== GLOBAL SIMPLEX DECISION INVERSION RATE (WSM) ===")
    print(piv["decision_inversion_rate_wsm"][["Tier0_GL_Gross", "Tier05_AI_GL", "Tier1_UBL_Monetary", "Tier2_UBL_Quantity", "Tier3_UBL_ItemProp"]].to_string())

    bal_sub = smaa_df[smaa_df["stakeholder_regime"] == "Balanced_ESG"]
    piv_bal = bal_sub.pivot(index="archetype", columns="tier", values=["b1_pro_sustainability_sum", "b1_S1_lowcost", "decision_inversion_rate_wsm"])
    print("\n=== BALANCED ESG PRO-SUSTAINABILITY WIN SHARE (S3+S4+S5) ===")
    print(piv_bal["b1_pro_sustainability_sum"][["Truth", "Tier0_GL_Gross", "Tier05_AI_GL", "Tier1_UBL_Monetary", "Tier2_UBL_Quantity", "Tier3_UBL_ItemProp"]].to_string())

    # Save headline summary JSON
    headline = {
        "seed": SEED,
        "n_trials": n_trials,
        "tier2_hur_beta_capture": TIER2_HUR_BETA_CAPTURE,
        "global_simplex_mean_across_4_archetypes": (
            glob_sub.groupby("tier")[
                [
                    "b1_S1_lowcost",
                    "b1_S5_integrated",
                    "b1_pro_sustainability_sum",
                    "decision_inversion_rate_wsm",
                    "decision_inversion_rate_topsis",
                    "s5_malar_E",
                    "s5_malar_C",
                    "s5_malar_S",
                    "mean_regret_wsm",
                    "random_choice_regret",
                    "wrong_choices_among_improved_share",
                ]
            ]
            .mean()
            .round(4)
            .to_dict(orient="index")
        ),
        "worker_advocate_mean_across_4_archetypes": (
            smaa_df[smaa_df["stakeholder_regime"] == "Worker_MSME_Advocate"]
            .groupby("tier")[["b1_S1_lowcost", "b1_S4_fairwage", "b1_S5_integrated", "b1_pro_sustainability_sum", "decision_inversion_rate_wsm"]]
            .mean()
            .round(4)
            .to_dict(orient="index")
        ),
    }
    # Undefined shares (no wrong choices under true data) become null, so the file is strict JSON
    for block in headline.values():
        if isinstance(block, dict):
            for metrics in block.values():
                for key, val in metrics.items():
                    if val != val:
                        metrics[key] = None
    (DATA_DIR / "sim_headline_metrics.json").write_text(
        json.dumps(headline, indent=2, allow_nan=False), encoding="utf-8"
    )
    print("\n=== HEADLINE SUMMARY ===")
    print(json.dumps(headline, indent=2))


if __name__ == "__main__":
    main()
