"""Observed check: does the cheapest supplier of outsourced labour pay its workers the least? (Online Resource 1, Section S10)

Brazil's federal agencies report the monthly salary and total monthly cost of every outsourced worker. Suppliers are
compared when they provide the same occupation at the same weekly hours to the same agency office. Pay and cost are
medians over a supplier's workers. p-values reshuffle pay within comparisons. Salary is part of cost, so the
"built-in" columns give the share expected if non-pay cost were unrelated to pay, and the "proportional" columns the
share expected if the ratio of cost to pay were unrelated to pay (a mark-up proportional to pay).

  python src/run_brazil_pay_check.py <folder>     needs python-calamine

The folder holds terceirizados202401.xlsx, terceirizados202501.xlsx and terceirizados202605.xlsx, downloaded by hand from
https://www.gov.br/cgu/pt-br/acesso-a-informacao/dados-abertos/arquivos/terceirizados (22 December 2026).

PRIVACY: the raw files contain workers' names and tax numbers (CPF). Both columns are dropped on reading. This script
writes summary results only (data/observed_brazil_pay_check.csv). Do not publish the raw files or any row-level extract.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "observed_brazil_pay_check.csv"
PERIODS = {"202401": "January 2024", "202501": "January 2025", "202605": "May 2026"}
PERSONAL = {"nr_cpf", "nm_terceirizado"}
USED = ["cd_ug_gestora", "nr_cnpj", "nm_categoria_profissional", "nr_jornada", "nm_unidade_prestacao",
        "vl_mensal_salario", "vl_mensal_custo"]
CELL = ["office", "job", "hours"]
SEED, N_SHUFFLES, N_BOOT = 20261222, 2_000, 3_000
TOL = 1e-9


def load(path: Path) -> pd.DataFrame:
    d = pd.read_excel(path, engine="calamine", usecols=lambda c: str(c).strip() in USED)
    assert not PERSONAL & set(d.columns)
    number = lambda c: pd.to_numeric(d[c], errors="coerce")  # noqa: E731
    x = pd.DataFrame({
        "office": number("cd_ug_gestora"),
        "supplier": number("nr_cnpj").astype("int64").astype(str).str.zfill(14).str[:8],  # company, not branch
        "job": d.nm_categoria_profissional.astype(str).str.strip().str.extract(r"^(\d{6})")[0],
        "hours": number("nr_jornada"),
        "workplace": d.nm_unidade_prestacao.astype(str).str.strip().str.upper(),
        "pay": number("vl_mensal_salario"),
        "cost": number("vl_mensal_custo"),
    })
    ratio = x.cost / x.pay
    keep = (x.job.notna() & x.hours.between(10, 44) & (x.pay >= 500) & (x.pay < 40_000) & (ratio > 1.1) & (ratio < 6))
    x = x[keep].copy()
    x.attrs = {"records": len(d), "kept": int(keep.sum())}
    return x


def compare(x: pd.DataFrame, cell: list[str]) -> dict:
    g = x.groupby([*cell, "supplier"], as_index=False).agg(pay=("pay", "median"), cost=("cost", "median"))
    g = g[g.groupby(cell).supplier.transform("size") > 1].sort_values([*cell, "supplier"])
    cid = g.groupby(cell).ngroup().to_numpy()
    pay, cost = g.pay.to_numpy(), g.cost.to_numpy()
    size = np.bincount(cid)
    start = np.r_[0, np.cumsum(size)[:-1]]
    tri = [np.triu_indices(m, 1) for m in size]
    a = np.concatenate([s + t[0] for s, t in zip(start, tri)])
    b = np.concatenate([s + t[1] for s, t in zip(start, tri)])
    most, least = np.maximum.reduceat(pay, start), np.minimum.reduceat(pay, start)
    differ = most > least * (1 + TOL)

    def shares(p, c):
        """Per comparison: cheapest not best payer, chance; cheapest lowest payer, chance. Then pairs."""
        cheap = c <= np.minimum.reduceat(c, start)[cid] * (1 + TOL)
        best, low = p >= most[cid] * (1 - TOL), p <= least[cid] * (1 + TOL)
        n_cheap = np.bincount(cid, cheap)
        each = np.c_[1 - np.bincount(cid, best & cheap) / n_cheap, 1 - np.bincount(cid, best) / size,
                     np.bincount(cid, low & cheap) / n_cheap, np.bincount(cid, low) / size][differ]
        sign = np.sign(p[a] - p[b]) * np.sign(c[a] - c[b])
        return 100 * each, 100 * (sign > 0).sum() / (sign != 0).sum(), int((sign != 0).sum())

    rng = np.random.default_rng(SEED)
    shuffle = lambda v: v[np.lexsort((rng.random(len(v)), cid))]  # noqa: E731
    each, dearer, pairs = shares(pay, cost)
    not_best, not_best_chance, lowest, lowest_chance = each.mean(0)
    null, built_in, markup = np.empty((N_SHUFFLES, 3)), np.empty(N_SHUFFLES), np.empty(N_SHUFFLES)
    for i in range(N_SHUFFLES):
        e, d, _ = shares(shuffle(pay), cost)
        null[i] = e[:, 0].mean(), e[:, 2].mean(), d
        built_in[i] = shares(pay, pay + shuffle(cost - pay))[0][:, 2].mean()
    rng_markup = np.random.default_rng(SEED + 1)  # separate generator: leaves the results above unchanged
    for i in range(N_SHUFFLES):
        ratio = (cost / pay)[np.lexsort((rng_markup.random(len(pay)), cid))]
        markup[i] = shares(pay, pay * ratio)[0][:, 2].mean()
    centre, seen = null.mean(0), np.array([not_best, lowest, dearer])
    p_values = (1 + (np.abs(null - centre) >= np.abs(seen - centre)).sum(0)) / (1 + N_SHUFFLES)

    office = pd.factorize(g.office.to_numpy()[start][differ])[0]
    gap, n = np.bincount(office, each[:, 2] - each[:, 3]), np.bincount(office)
    draw = rng.integers(0, len(n), (N_BOOT, len(n)))
    low, high = np.percentile(gap[draw].sum(1) / n[draw].sum(1), [2.5, 97.5])
    first = np.lexsort((cost, cid))[start]
    shortfall = (100 * (1 - pay[first] / most))[pay[first] < most * (1 - TOL)]
    return {"comparisons": int(differ.sum()), "same_pay_excluded": int((~differ).sum()), "suppliers": g.supplier.nunique(),
            "offices": g.office.nunique(), "cheapest_not_best_payer_pct": not_best, "not_best_chance_pct": not_best_chance,
            "cheapest_pays_least_pct": lowest, "pays_least_chance_pct": lowest_chance,
            "pays_least_built_in_pct": built_in.mean(), "built_in_low_pct": np.percentile(built_in, 2.5),
            "built_in_high_pct": np.percentile(built_in, 97.5),
            "pays_least_proportional_pct": markup.mean(), "proportional_low_pct": np.percentile(markup, 2.5),
            "proportional_high_pct": np.percentile(markup, 97.5), "gap_low_pct": low, "gap_high_pct": high,
            "pairs": pairs, "better_payer_dearer_pct": dearer, "median_pay_shortfall_pct": np.median(shortfall),
            "p_not_best": p_values[0], "p_pays_least": p_values[1], "p_dearer": p_values[2]}


def run_period(args: tuple[str, str]) -> list[dict]:
    folder, period = args
    x = load(Path(folder) / f"terceirizados{period}.xlsx")
    samples = [("Same job, hours and office", x, CELL), ("Same workplace too", x, [*CELL, "workplace"]),
               ("Cleaners", x[x.job == "514320"], CELL), ("Guards", x[x.job == "517330"], CELL),
               ("Administrative assistants", x[x.job == "411010"], CELL)]
    return [{"period": PERIODS[period], "sample": name, **x.attrs, **compare(s, cell)} for name, s, cell in samples]


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    with ProcessPoolExecutor(3) as pool:
        rows = [r for part in pool.map(run_period, [(sys.argv[1], p) for p in PERIODS]) for r in part]
    df = pd.DataFrame(rows)
    df = df.round({c: 1 for c in df if c.endswith("_pct")} | {c: 4 for c in df if c.startswith("p_")})
    df.to_csv(OUT, index=False)
    print(df.T.to_string())


if __name__ == "__main__":
    main()
