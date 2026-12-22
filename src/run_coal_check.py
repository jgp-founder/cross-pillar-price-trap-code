"""Observed check: is the cheapest coal mine supplying a power plant also the best one? (Online Resource 1, Section S10)

Mines are compared when they deliver to the same plant in the same month and share a coal region and mine type
(surface or underground). For each comparison the script asks whether the cheapest mine (delivered price per unit
of heat) has the best record on injuries, injury rate, working hours or methane, and compares that with a mine
picked at random. p-values reshuffle mine-average records among mines of the same region and type.

  python src/run_coal_check.py              reruns the test from data/coal_mine_deliveries.csv
  python src/run_coal_check.py <folder>     first rebuilds that table from the raw files (needs python-calamine)

Raw files, all from US federal agencies, downloaded 22 December 2026:
  f923_2019.zip ... f923_2024.zip   https://www.eia.gov/electricity/data/eia923/
  MinesProdQuarterly.zip, Accidents.zip   https://arlweb.msha.gov/OpenGovernmentData/OGIMSHA.asp
  ch4.json   https://data.epa.gov/efservice/ff_subpart_level_information/ (greenhouse gas reporting, subpart FF)

Limits: no wage data; delivered price includes transport; only utility plants publish prices; hours exclude
contractors but injury counts include them; 2023 methane is used for 2024. These are deliveries, not contract awards.
Writes data/observed_coal_check.csv.
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
TABLE = DATA / "coal_mine_deliveries.csv"
YEARS = range(2019, 2025)
SEED = 20261222
N_SHUFFLES = 10_000
N_BOOT = 4_000
CELL = ["plant_id", "year", "month", "region", "mine_type"]
RECORDS = {
    "injuries": "Injuries per unit of heat",
    "injury_rate": "Injuries per 200,000 hours worked",
    "hours": "Working hours per unit of heat",
    "methane": "Methane per unit of heat",
}
REGIONS = {"WY": "PRB", "MT": "PRB", "IL": "ILB", "IN": "ILB", "CO": "WEST", "UT": "WEST", "NM": "WEST", "AZ": "WEST",
           **dict.fromkeys(["WV", "PA", "OH", "VA", "MD", "AL", "TN"], "APP")}
WEST_KENTUCKY = {47, 55, 59, 101, 107, 149, 177, 183, 225, 233}  # county codes in the Illinois Basin


def build_table(raw: Path) -> pd.DataFrame:
    """One row per plant, month and mine, with delivered price and the mine's records."""
    def msha(name: str, cols: list[str]) -> pd.DataFrame:
        with zipfile.ZipFile(raw / f"{name}.zip") as z:
            d = pd.read_csv(z.open(f"{name}.txt"), sep="|", encoding="latin1", dtype=str, usecols=cols)
        d = d[(d.COAL_METAL_IND == "C") & d.CAL_YR.isin([str(y) for y in YEARS])].copy()
        d["year"] = d.CAL_YR.astype(int)
        return d

    q = msha("MinesProdQuarterly", ["MINE_ID", "CAL_YR", "HOURS_WORKED", "COAL_PRODUCTION", "COAL_METAL_IND"])
    for c in ("HOURS_WORKED", "COAL_PRODUCTION"):
        q[c] = pd.to_numeric(q[c]).fillna(0)
    annual = q.groupby(["MINE_ID", "year"])[["HOURS_WORKED", "COAL_PRODUCTION"]].sum()
    # Rates need enough output: 25,000 tons a year for hours and methane, 100,000 tons a period for injuries
    output = annual.COAL_PRODUCTION.where(annual.COAL_PRODUCTION >= 25_000)

    injuries = msha("Accidents", ["MINE_ID", "CAL_YR", "DEGREE_INJURY_CD", "COAL_METAL_IND"])
    injuries = injuries[injuries.DEGREE_INJURY_CD.isin(["01", "02", "03", "04", "05", "06"])]
    # Injuries are rare, so they are pooled over 2019-2022 and 2023-2024
    pooled = annual.groupby(["MINE_ID", annual.index.get_level_values("year") >= 2023]).sum()
    pooled["cases"] = injuries.groupby(["MINE_ID", injuries.year >= 2023]).size().reindex(pooled.index).fillna(0)
    pooled = pooled[pooled.COAL_PRODUCTION >= 100_000]

    ch4 = pd.DataFrame(json.loads((raw / "ch4.json").read_text()))
    ch4 = ch4[(ch4.ghg_name == "METHANE") & ch4.reporting_year.between(YEARS[0], 2023)]
    ch4 = ch4.assign(mine=ch4.msha_identification_number.str.replace("-", "").str.zfill(7),
                     v=ch4.ghg_quantity.astype(float)).groupby(["mine", "reporting_year"]).v.sum()

    frames = []
    for y in YEARS:
        with zipfile.ZipFile(raw / f"f923_{y}.zip") as z:
            book = next(n for n in z.namelist() if "Schedules_2_3_4_5" in n)
            d = pd.read_excel(z.open(book), sheet_name="Page 5 Fuel Receipts and Costs", header=4, dtype=str,
                              engine="calamine")
        frames.append(d.rename(columns=lambda c: " ".join(c.split())))
    d = pd.concat(frames, ignore_index=True)
    d = d[d.FUEL_GROUP == "Coal"].copy()
    for c in ("QUANTITY", "Average Heat Content", "FUEL_COST"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    print(f"coal tonnage with a published price: {d[d.FUEL_COST > 0].QUANTITY.sum() / d.QUANTITY.sum():.3f}")
    d = d[(d.FUEL_COST > 0) & d["Coalmine Msha Id"].notna() & d["Coalmine Type"].isin(["S", "U", "SU", "US", "S/U", "U/S"])]
    d["mine_id"] = d["Coalmine Msha Id"].str.replace(r"\.0$", "", regex=True).str.zfill(7)
    d["mine_type"] = d["Coalmine Type"].str[0]
    for new, old in (("plant_id", "Plant Id"), ("year", "YEAR"), ("month", "MONTH")):
        d[new] = d[old].astype(float).astype(int)
    county = pd.to_numeric(d["Coalmine County"], errors="coerce")
    d["region"] = [("ILB" if c in WEST_KENTUCKY else "APP") if s == "KY" else REGIONS.get(s, s)
                   for s, c in zip(d["Coalmine State"], county)]
    d["heat"] = d.QUANTITY * d["Average Heat Content"]
    d["cost"] = d.FUEL_COST * d.heat
    g = d.groupby(["plant_id", "year", "month", "mine_id"], as_index=False).agg(
        heat=("heat", "sum"), tons=("QUANTITY", "sum"), cost=("cost", "sum"), region=("region", "first"),
        mine_type=("mine_type", "first"), transport=("Primary Transportation Mode", "first"))
    g["price"] = g.cost / g.heat
    heat_per_ton = g.heat / g.tons

    def look_up(series: pd.Series, year: pd.Series) -> np.ndarray:
        return series.reindex(pd.MultiIndex.from_arrays([g.mine_id, year])).to_numpy()

    g["hours"] = look_up(annual.HOURS_WORKED / output, g.year) / heat_per_ton
    g["injuries"] = look_up(pooled.cases / pooled.COAL_PRODUCTION, g.year >= 2023) / heat_per_ton
    g["injury_rate"] = look_up(pooled.cases * 200_000 / pooled.HOURS_WORKED, g.year >= 2023)
    ch4_year = g.year.clip(upper=2023)
    g["methane"] = look_up(ch4, ch4_year) / look_up(output, ch4_year) / heat_per_ton
    cols = [*CELL[:3], "mine_id", *CELL[3:], "transport", "heat", "price", *RECORDS]
    return g[cols].sort_values(cols[:4])


def compare(x: pd.DataFrame, record: str, cell: list[str] = CELL, shuffle: bool = True) -> dict:
    x = x.dropna(subset=[record])
    x = x[x.groupby(cell, dropna=False).mine_id.transform("size") > 1]
    if x.empty:
        return {}
    cell_id = x.groupby(cell, dropna=False).ngroup().to_numpy()
    slot = x.groupby(cell_id).cumcount().to_numpy()
    mine, mines = pd.factorize(x.mine_id, sort=True)
    shape = (cell_id.max() + 1, slot.max() + 1)

    def grid(values, fill):
        out = np.full(shape, fill, dtype=np.result_type(values, type(fill)))
        out[cell_id, slot] = values
        return out

    price, value, who = grid(x.price.to_numpy(), np.inf), grid(x[record].to_numpy(), np.inf), grid(mine, -1)
    present = who >= 0
    size = present.sum(1)
    # Mines tied for the lowest price share the comparison equally
    cheapest = present & (price <= price.min(1, keepdims=True) * (1 + 1e-9))
    cheapest = cheapest / cheapest.sum(1, keepdims=True)
    a, b = np.triu_indices(shape[1], 1)
    r, k = np.nonzero(present[:, a] & present[:, b])
    a, b = a[k], b[k]
    gap_ab = price[r, a] - price[r, b]
    dearer = np.where(np.abs(gap_ab) <= 1e-9 * price[r, a], 0, np.sign(gap_ab))

    def stats(v):
        best = present & (v <= v.min(1, keepdims=True) * (1 + 1e-9))
        n_best = best.sum(1)
        differ = n_best < size
        worse = np.sign(v[r, a] - v[r, b])
        use = (worse != 0) & (dearer != 0)
        miss, chance = 1 - (cheapest * best).sum(1), 1 - n_best / size
        return miss, chance, differ, (100 * miss[differ].mean(), 100 * chance[differ].mean(),
                                      100 * (worse * dearer < 0)[use].mean()), int(use.sum())

    miss, chance, differ, (wrong, by_chance, better_dearer), pairs = stats(value)
    used = x[differ[cell_id]]  # comparisons in which the records differ
    out = {"plants": used.plant_id.nunique(), "mines": used.mine_id.nunique(), "comparisons": int(differ.sum()), "pairs": pairs,
           "cheapest_not_best_pct": wrong, "chance_pct": by_chance, "better_mine_dearer_pct": better_dearer}

    # Plants resampled with replacement: the same plant recurs over many months
    rng = np.random.default_rng(SEED)
    plant = pd.factorize(x.groupby(cell_id).plant_id.first())[0]
    gap = np.bincount(plant, (miss - chance) * differ)
    n = np.bincount(plant, differ)
    draw = rng.integers(0, len(n), (N_BOOT, len(n)))
    out["gap_low"], out["gap_high"] = np.percentile(100 * gap[draw].sum(1) / n[draw].sum(1), [2.5, 97.5])
    if not shuffle:
        return out

    # Reshuffle test on mine averages, within region and mine type
    average = x.groupby("mine_id")[record].mean().reindex(mines).to_numpy()
    first = x.groupby("mine_id")[["region", "mine_type"]].first().reindex(mines)
    groups = [np.flatnonzero(g) for _, g in pd.get_dummies(first.region + first.mine_type).items()]

    def on_averages(v):
        s = stats(np.where(present, v[who], np.inf))[3]
        return s[0] - s[1], s[2]

    observed, null = np.array(on_averages(average)), np.empty((N_SHUFFLES, 2))
    for i in range(N_SHUFFLES):
        v = average.copy()
        for g in groups:
            v[g] = average[rng.permutation(g)]
        null[i] = on_averages(v)
    centre = null.mean(0)
    p = (1 + (np.abs(null - centre) >= np.abs(observed - centre)).sum(0)) / (1 + N_SHUFFLES)
    out["p_cheapest_vs_chance"], out["p_better_dearer"] = p
    return out


def run_record(record: str) -> list[dict]:
    d = pd.read_csv(TABLE, dtype={"mine_id": str})
    share = d.heat / d.groupby(["plant_id", "year", "month"]).heat.transform("sum")
    samples = [("All, 2019-2024", d, CELL, True), ("Underground", d[d.mine_type == "U"], CELL, True),
               ("Surface", d[d.mine_type == "S"], CELL, True), ("2019-2022", d[d.year <= 2022], CELL, True),
               ("2023-2024", d[d.year >= 2023], CELL, False), ("Mines with 10%+ of plant heat", d[share >= 0.1], CELL, False),
               ("Same transport mode", d, [*CELL, "transport"], False)]
    rows = []
    for name, x, cell, shuffle in samples:
        r = compare(x, record, cell, shuffle)
        if r:
            rows.append({"record": RECORDS[record], "sample": name, **r})
    return rows


def main() -> None:
    from concurrent.futures import ProcessPoolExecutor

    if len(sys.argv) > 1:
        build_table(Path(sys.argv[1])).to_csv(TABLE, index=False, float_format="%.8g")
    with ProcessPoolExecutor(4) as pool:
        rows = [row for part in pool.map(run_record, RECORDS) for row in part]
    df = pd.DataFrame(rows)
    digits = {c: 1 for c in df if c.endswith("_pct") or c.startswith("gap")} | {c: 4 for c in df if c.startswith("p_")}
    df = df.round(digits)
    df.to_csv(DATA / "observed_coal_check.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
