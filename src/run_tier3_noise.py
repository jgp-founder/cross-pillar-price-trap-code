"""Tier 3 choices when supplier-reported data are noisier than the assumed 4% (Section 3.3).

Repeats the main run (same seed and call order) with log-normal measurement noise of 4% to 30% on the emissions
and social values of covered lines. Tier 2 uses the same noise. The 4% rows reproduce Table 2.
Writes data/sim_tier3_noise.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_lcsa_smaa_simulation as sim  # noqa: E402
from run_price_scenarios import TIERS, rows_for, run  # noqa: E402

NOISE = [0.04, 0.10, 0.15, 0.20, 0.30]


def main() -> None:
    exio = pd.read_csv(sim.EXIO_CSV)
    rows = []
    for sigma in NOISE:
        rows += rows_for({"noise_sigma": sigma}, run(exio, TIERS, meas_noise=sigma))
    df = pd.DataFrame(rows)
    df.to_csv(sim.DATA_DIR / "sim_tier3_noise.csv", index=False)
    print(df[df.choice_rule == "Tier3_UBL_ItemProp"].to_string(index=False))


if __name__ == "__main__":
    main()
