"""Scope checks behind Online Resource 1, Sections S9, S11 and S16.

1. Suppliers in different countries (S13). Each supplier's spending is mapped to the sector factor of its own
   country, drawn from the EXIOBASE regions. Two limiting assumptions about the truth bracket reality:
   country differences in the factors are not real for the competing suppliers, or they are fully real.
   Output: data/sim_cross_country.csv
2. The hydrogen case with country-specific factors in place of one common factor (S13).
   Output: data/sim_hydrogen_country_factors.csv
3. Random supplier profiles with a controlled correlation between performance and price premium (S14).
   Output: data/sim_random_profiles.csv
4. The supplier social estimator h*g(r) scored against the sector-indicator construction (S15).
   Output: data/sim_social_estimator.csv

Only shares, rates and ratios are written; no EXIOBASE coefficient is exported.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_lcsa_smaa_simulation as sim  # noqa: E402
import run_published_empirical_cases as h2  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT_COUNTRY = DATA / "sim_cross_country.csv"
OUT_H2 = DATA / "sim_hydrogen_country_factors.csv"
OUT_PROFILES = DATA / "sim_random_profiles.csv"
OUT_SOCIAL = DATA / "sim_social_estimator.csv"

EU27 = ["AT", "BE", "BG", "CY", "CZ", "DE", "DK", "EE", "ES", "FI", "FR", "GR", "HR", "HU", "IE", "IT",
        "LT", "LU", "LV", "MT", "NL", "PL", "PT", "RO", "SE", "SI", "SK"]
REGIMES = ["Global_Simplex", "Balanced_ESG"]
N_TENDERS = 5_000
N_PROFILE_TENDERS = 50_000
ALPHA, BETA, PI = (np.array([s[i] for s in sim.SUPPLIERS]) for i in (2, 3, 4))
FREIGHT_SECTOR = "Other land transportation services"
IMPROVED = [2, 3, 4]


def utility(weights: np.ndarray, E: np.ndarray, C: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Weighted score of every supplier relative to column 1 (S2), as in the main simulation; lower is better."""
    return (weights[:, [0]] * E / E[:, [1]] + weights[:, [1]] * C / C[:, [1]]
            + weights[:, [2]] * S / S[:, [1]])


# ---------------------------------------------------------------------------------------------------------
# 1. Suppliers in different countries
# ---------------------------------------------------------------------------------------------------------
def country_pool(exio: pd.DataFrame, sector: str, regions: list[str] | None) -> pd.DataFrame:
    """Countries with output, emissions and working hours recorded for the product and freight sectors."""
    ok = (exio["gross_output_meur"] > 1.0) & (exio["ghg_kgco2e_per_eur"] > 0) & (exio["slca_risk_hours_per_eur"] > 0) \
        & (exio["work_hours_total_per_eur"] > 0)
    product = exio[ok & (exio["sector"] == sector)].set_index("region")
    freight = exio[ok & (exio["sector"] == FREIGHT_SECTOR)].set_index("region")
    keep = [r for r in product.index if r in freight.index and (regions is None or r in regions)]
    return pd.DataFrame({
        "ghg": product.loc[keep, "ghg_kgco2e_per_eur"], "slca": product.loc[keep, "slca_risk_hours_per_eur"],
        "f_ghg": freight.loc[keep, "ghg_kgco2e_per_eur"], "f_slca": freight.loc[keep, "slca_risk_hours_per_eur"],
    })


def run_cross_country(exio: pd.DataFrame) -> pd.DataFrame:
    base_spend = 10_000.0
    J = len(sim.SUPPLIERS)
    scopes = [("One country (WA)", ["WA"]), ("EU-27 suppliers", EU27), ("All EXIOBASE regions", None)]
    acc: dict[tuple[str, str, str], list[dict[str, float]]] = {}
    for k, (arch, cfg) in enumerate(sim.ARCHETYPES.items()):
        for scope, regions in scopes:
            pool = country_pool(exio, cfg["exio_sector"], regions)
            ref = country_pool(exio, cfg["exio_sector"], ["WA"]).iloc[0]
            rng = np.random.default_rng(sim.SEED + 161 + k)  # common random numbers across scopes
            u = rng.random((N_TENDERS, J))
            idx = np.minimum((u * len(pool)).astype(int), len(pool) - 1)
            jitter_e = rng.lognormal(0.0, 0.035, (N_TENDERS, J))
            jitter_s = rng.lognormal(0.0, 0.035, (N_TENDERS, J))
            spend = base_spend * (1.0 + PI + rng.normal(0.0, 0.015, (N_TENDERS, J)))
            freight = base_spend * rng.uniform(*cfg["freight_wedge_range"], size=(N_TENDERS, J))
            noise_e = rng.lognormal(0.0, 0.04, (N_TENDERS, J))
            noise_s = rng.lognormal(0.0, 0.04, (N_TENDERS, J))
            ghg, slca = pool["ghg"].to_numpy()[idx], pool["slca"].to_numpy()[idx]
            f_ghg, f_slca = pool["f_ghg"].to_numpy()[idx], pool["f_slca"].to_numpy()[idx]
            cost = spend + freight
            # Tier 1: each supplier's net spend times its own country's sector factor
            E1 = spend * ghg + freight * f_ghg
            S1_ = spend * slca + freight * f_slca
            for truth_name in ("not real", "real"):
                if truth_name == "real":
                    base_e, base_s, fr_e, fr_s = ghg, slca, f_ghg, f_slca
                else:
                    base_e, base_s, fr_e, fr_s = ref["ghg"], ref["slca"], ref["f_ghg"], ref["f_slca"]
                E_true = base_spend * base_e * (1.0 - ALPHA) * jitter_e + freight * fr_e
                S_true = base_spend * base_s * (1.0 - BETA) * jitter_s + freight * fr_s
                E3 = 0.95 * base_spend * base_e * (1.0 - ALPHA) * jitter_e * noise_e + 0.05 * spend * ghg + freight * fr_e
                S3_ = 0.95 * base_spend * base_s * (1.0 - BETA) * jitter_s * noise_s + 0.05 * spend * slca + freight * fr_s
                for r, regime in enumerate(REGIMES):
                    w = sim.sample_stakeholder_weights(
                        np.random.default_rng(sim.SEED + 171 + 10 * k + r), N_TENDERS, regime)
                    u_true = utility(w, E_true, cost, S_true)
                    best = u_true.argmin(axis=1)
                    for tier, (E, S) in {"Tier 1": (E1, S1_), "Tier 3": (E3, S3_)}.items():
                        pick = utility(w, E, cost, S).argmin(axis=1)
                        # share of tenders in which the cheapest supplier also has the lowest estimated impacts
                        cheapest = cost.argmin(axis=1)
                        dominated = (E.argmin(axis=1) == cheapest) & (S.argmin(axis=1) == cheapest)
                        acc.setdefault((scope, truth_name, f"{regime}|{tier}"), []).append({
                            "wrong_choice_pct": 100.0 * np.mean(pick != best),
                            "cheapest_chosen_pct": 100.0 * np.mean(pick == cheapest),
                            "improved_chosen_pct": 100.0 * np.mean(np.isin(pick, IMPROVED)),
                            "improved_true_best_pct": 100.0 * np.mean(np.isin(best, IMPROVED)),
                            "cheapest_lowest_on_all_pct": 100.0 * np.mean(dominated),
                            "regret": np.mean(u_true[np.arange(N_TENDERS), pick] - u_true.min(axis=1)),
                            "random_regret": np.mean(u_true.mean(axis=1) - u_true.min(axis=1)),
                            "countries": float(len(pool)),
                        })
    rows = []
    for (scope, truth_name, key), values in acc.items():
        regime, tier = key.split("|")
        mean = pd.DataFrame(values).mean()
        rows.append({"supplier_countries": scope, "country_differences": truth_name, "stakeholder_regime": regime,
                     "tier": tier, **{c: round(float(v), 4 if "regret" in c else 2) for c, v in mean.items()}})

    # Pairwise condition: share of ordered country pairs in which the dearer, better S5 still loses on both
    # impact scores, i.e. both factor ratios exceed 1/(1+pi) (Lemma 1c with country factors).
    for scope, regions in scopes[1:]:
        shares = []
        for cfg in sim.ARCHETYPES.values():
            pool = country_pool(exio, cfg["exio_sector"], regions)
            g, s = pool["ghg"].to_numpy(), pool["slca"].to_numpy()
            limit = 1.0 / (1.0 + PI[4])
            loses = (g[:, None] / g[None, :] > limit) & (s[:, None] / s[None, :] > limit)
            np.fill_diagonal(loses, False)
            shares.append(100.0 * loses.sum() / (len(g) * (len(g) - 1)))
        rows.append({"supplier_countries": scope, "country_differences": "pairwise condition",
                     "stakeholder_regime": "any", "tier": "Tier 1",
                     "cheapest_lowest_on_all_pct": round(float(np.mean(shares)), 2)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_COUNTRY, index=False)
    return df


# ---------------------------------------------------------------------------------------------------------
# 2. Hydrogen case with country-specific factors
# ---------------------------------------------------------------------------------------------------------
def run_hydrogen_country(exio: pd.DataFrame) -> pd.DataFrame:
    # Same inputs as the main hydrogen case (unrounded published values, invoice-rounded amounts), so the
    # common-factor rows reproduce its shares exactly.
    env = np.array([np.mean([v[i] / v[0] for v in h2.WULF_LCA_14_INDICATORS.values()]) for i in range(3)])
    env_invoiced = np.array([round(float(v), 6) for v in env])
    lcoh = np.array(h2.H2_LCOH_EUR_PER_KG)
    billed = np.array([round(h2.H2_BATCH_KG * v / h2.H2_BUNDLES, 2) for v in h2.H2_LCOH_EUR_PER_KG])
    salary = np.array(h2.WULF_SLCA_23_INDICATORS_MED_RH["Fair salary"])
    all23 = np.array([round(sum(v[i] for v in h2.WULF_SLCA_23_INDICATORS_MED_RH.values()), 2) for i in range(3)])
    weights = sim.sample_stakeholder_weights(np.random.default_rng(sim.SEED), 10_000, "Global_Simplex")
    rows = []
    for indicator, social in (("Fair salary", salary), ("All 23 social rows", all23)):
        truth = np.argmin(weights @ np.vstack([env / env[0], lcoh / lcoh[0], social / social[0]]), axis=1)
        C = billed / billed[0]
        E_item = env_invoiced / env_invoiced[0]
        for factor_name, sector in (("One common factor", None), ("Country factors: Chemicals nec", "Chemicals nec"),
                                    ("Country factors: Electricity nec", "Electricity nec")):
            if sector is None:
                fe = fs = np.ones(3)
            else:
                t = exio[exio["sector"] == sector].set_index("region").loc[["DE", "AT", "ES"]]
                fe = t["ghg_kgco2e_per_eur"].to_numpy() / t["ghg_kgco2e_per_eur"].iloc[0]
                fs = t["slca_risk_hours_per_eur"].to_numpy() / t["slca_risk_hours_per_eur"].iloc[0]
            for tier, E, S in (("Tier 1", C * fe, C * fs), ("Tier 2", E_item, C * fs)):
                pick = np.argmin(weights @ np.vstack([E, C, S]), axis=1)
                rows.append({
                    "social_indicator": indicator, "factors": factor_name, "tier": tier,
                    "germany_chosen_pct": round(100.0 * float(np.mean(pick == 0)), 2),
                    "austria_chosen_pct": round(100.0 * float(np.mean(pick == 1)), 2),
                    "spain_chosen_pct": round(100.0 * float(np.mean(pick == 2)), 2),
                    "wrong_choice_pct": round(100.0 * float(np.mean(pick != truth)), 2),
                })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_H2, index=False)
    return df


# ---------------------------------------------------------------------------------------------------------
# 3. Random supplier profiles
# ---------------------------------------------------------------------------------------------------------
def run_random_profiles() -> pd.DataFrame:
    """Five suppliers per tender with reductions drawn uniformly on [-30%, 50%] and premiums on [-12%, 18%].

    A Gaussian copula sets the correlation rho between a supplier's latent performance (mean of its two
    reduction latents, rescaled to unit variance) and its latent price premium. Noise-free and freight-free;
    Tier 3 covers 95% of spend with 4% log-normal error; scores are normalized to the sector average.
    """
    from statistics import NormalDist

    def uniform(z: np.ndarray, lo: float, hi: float) -> np.ndarray:
        cdf = np.vectorize(NormalDist().cdf, otypes=[float])
        return lo + (hi - lo) * cdf(z)

    J = 5
    n = N_PROFILE_TENDERS
    rng = np.random.default_rng(sim.SEED + 181)
    za, zb, ze = (rng.standard_normal((n, J)) for _ in range(3))
    noise_e, noise_s = (rng.lognormal(0.0, 0.04, (n, J)) for _ in range(2))
    alpha, beta = uniform(za, -0.30, 0.50), uniform(zb, -0.30, 0.50)
    perf = (za + zb) / np.sqrt(2.0)
    weights = {r: sim.sample_stakeholder_weights(np.random.default_rng(sim.SEED + 182 + i), n, r)
               for i, r in enumerate(REGIMES)}
    rows = []
    for rho in np.round(np.arange(-1.0, 1.001, 0.25), 2):
        pi = uniform(rho * perf + np.sqrt(max(0.0, 1.0 - rho**2)) * ze, -0.12, 0.18)
        spend = 1.0 + pi
        E_true, S_true = 1.0 - alpha, 1.0 - beta
        tiers = {
            "Tier 1": (spend, spend),
            "Tier 2": (E_true * noise_e, spend),
            "Tier 3": (0.95 * E_true * noise_e + 0.05 * spend, 0.95 * S_true * noise_s + 0.05 * spend),
        }
        for regime, w in weights.items():
            def score(E, S):
                return w[:, [0]] * E + w[:, [1]] * spend + w[:, [2]] * S

            u_true = score(E_true, S_true)
            best = u_true.argmin(axis=1)
            for tier, (E, S) in tiers.items():
                pick = score(E, S).argmin(axis=1)
                rows.append({
                    "rho": float(rho), "stakeholder_regime": regime, "tier": tier,
                    "wrong_choice_pct": round(100.0 * float(np.mean(pick != best)), 2),
                    "mean_regret": round(float(np.mean(u_true[np.arange(n), pick] - u_true.min(axis=1))), 4),
                    "random_wrong_pct": 80.0,
                    "random_regret": round(float(np.mean(u_true.mean(axis=1) - u_true.min(axis=1))), 4),
                })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_PROFILES, index=False)
    return df


def break_even(df: pd.DataFrame, regime: str, tier: str, metric: str, reference: str) -> float | None:
    """Correlation at which a tier's metric first reaches the random-choice value (linear interpolation)."""
    d = df[(df["stakeholder_regime"] == regime) & (df["tier"] == tier)].sort_values("rho")
    x, gap = d["rho"].to_numpy(), (d[metric] - d[reference]).to_numpy()
    for i in range(1, len(x)):
        if gap[i - 1] < 0 <= gap[i]:
            return round(float(x[i - 1] - gap[i - 1] * (x[i] - x[i - 1]) / (gap[i] - gap[i - 1])), 2)
    return None


# ---------------------------------------------------------------------------------------------------------
# 4. The supplier social estimator against the sector-indicator construction
# ---------------------------------------------------------------------------------------------------------
def g(r: np.ndarray | float) -> np.ndarray | float:
    return np.maximum(1.5 - 0.5 * r, 0.25)


def estimator_kappa(low_share: float, r0: float, theta: float, wage_channel: float) -> np.ndarray:
    """kappa_j = (estimator ratio to reference) / (sector-indicator ratio to reference) for the five profiles.

    Truth follows the sector construction: low-skilled hours (share low_share) weighted by g of pay relative
    to the low-pay line, other hours weighted 0.25. A supplier reaches its social cut beta through pay
    (share wage_channel) and through hours (the rest; hours also absorb what the floor of g rules out).
    The estimator applies one wage ratio, theta times the sector pay ratio, to all hours.
    """
    base = low_share * g(r0) + 0.25 * (1.0 - low_share)
    kappa = []
    for beta in BETA:
        target = (1.0 - beta) * base
        wanted = (1.0 - wage_channel * beta) * base
        factor = np.clip((wanted - 0.25 * (1.0 - low_share)) / low_share, 0.25, 1.5)
        if wage_channel == 0.0 or beta == 0.0:
            r = r0
        else:
            r = (1.5 - factor) / 0.5
        weighted = low_share * g(r) + 0.25 * (1.0 - low_share)
        hours = target / weighted
        estimate = hours * g(theta * r) / g(theta * r0)
        kappa.append(estimate / (1.0 - beta))
    return np.array(kappa)


def evaluate_kappa(exio: pd.DataFrame, kappa_by_arch: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    out: dict[str, list[dict[str, float]]] = {r: [] for r in REGIMES}
    for k, arch in enumerate(sim.ARCHETYPES):
        mats = sim.simulate_archetype(np.random.default_rng(sim.SEED + 191 + k), exio, "WA", arch,
                                      n_trials=N_TENDERS, s_kappa=kappa_by_arch[arch])
        for r, regime in enumerate(REGIMES):
            w = sim.sample_stakeholder_weights(np.random.default_rng(sim.SEED + 201 + 10 * k + r), N_TENDERS, regime)
            truth = sim.evaluate_smaa_winners(*mats["Truth"], w)
            pick = sim.evaluate_smaa_winners(*mats["Tier3_UBL_ItemProp"], w)
            out[regime].append({"wrong_choice_pct": 100.0 * np.mean(pick != truth),
                                "improved_chosen_pct": 100.0 * np.mean(np.isin(pick, IMPROVED)),
                                "improved_true_best_pct": 100.0 * np.mean(np.isin(truth, IMPROVED))})
    return {regime: pd.DataFrame(v).mean().to_dict() for regime, v in out.items()}


def run_social_estimator(exio: pd.DataFrame) -> pd.DataFrame:
    sector_inputs = {}
    for arch, cfg in sim.ARCHETYPES.items():
        row = exio[(exio["region"] == "WA") & (exio["sector"] == cfg["exio_sector"])].iloc[0]
        r0 = float(row["hourly_comp_low_skill_eur"] / (row["regional_mean_hourly_comp_eur"] * 2.0 / 3.0))
        sector_inputs[arch] = (float(row["low_skill_hour_share"]), r0)
    rows = []

    def record(case: str, theta, channel, kappa_by_arch):
        stacked = np.vstack(list(kappa_by_arch.values()))
        for regime, m in evaluate_kappa(exio, kappa_by_arch).items():
            rows.append({
                "case": case, "theta": theta, "wage_channel": channel, "stakeholder_regime": regime,
                "kappa_min": round(float(stacked.min()), 3), "kappa_max": round(float(stacked.max()), 3),
                **{c: round(float(v), 2) for c, v in m.items()},
            })

    for theta in (0.6, 0.8, 1.0, 1.2, 1.4):
        for channel in (0.0, 0.5, 1.0):
            record("estimator", theta, channel,
                   {a: estimator_kappa(*sector_inputs[a], theta, channel) for a in sim.ARCHETYPES})
    # Uniform kappa on every supplier other than the sector-average reference (Section 5.3 of the main text)
    for kappa in (0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6):
        vector = np.where(np.arange(len(sim.SUPPLIERS)) == 1, 1.0, kappa)
        record(f"uniform kappa {kappa}", "", "", {a: vector for a in sim.ARCHETYPES})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_SOCIAL, index=False)
    return df


def main() -> None:
    exio = pd.read_csv(sim.EXIO_CSV)
    pd.set_option("display.width", 250)
    print("=== Suppliers in different countries ===")
    print(run_cross_country(exio).to_string(index=False))
    print("\n=== Hydrogen with country factors ===")
    print(run_hydrogen_country(exio).to_string(index=False))
    profiles = run_random_profiles()
    print("\n=== Random supplier profiles ===")
    print(profiles.to_string(index=False))
    for regime in REGIMES:
        for tier in ("Tier 1", "Tier 2"):
            print(regime, tier,
                  "break-even rho (wrong choice):", break_even(profiles, regime, tier, "wrong_choice_pct", "random_wrong_pct"),
                  "(regret):", break_even(profiles, regime, tier, "mean_regret", "random_regret"))
    print("\n=== Social estimator ===")
    print(run_social_estimator(exio).to_string(index=False))


if __name__ == "__main__":
    main()
