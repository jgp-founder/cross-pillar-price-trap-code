"""Compute exact 2024 EXIOBASE v3.11.2 (9,800 x 9,800) Leontief cradle-to-gate multipliers
and direct tier-1 supplier shares theta_1 = d_k / m_k^total for GHG emissions, total working
hours, and low-wage social risk hours.

The output table is not distributed with this repository (EXIOBASE licence). If a locally built
`data/exiobase_2024_leontief_theta1.csv` is already present, this script validates its schema and
summary statistics in <1 second without network access.
If absent (or `--recompute` is passed), it streams `Z.txt` from Zenodo record 23039074
(`IOT_2024_pxp.zip`) in parallel HTTP Range chunks, decompresses row-by-row in memory without
writing a 702 MB intermediate file, solves `(I - A^T) m = d` across all 9,800 sectors, and
writes `data/exiobase_2024_leontief_theta1.csv` and `data/exiobase_2024_leontief_summary.json`.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import struct
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_exiobase_multipliers as fem  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
EXIO_CSV = DATA_DIR / "exiobase_2024_9800_sectors_lcsa.csv"
OUT_CSV = DATA_DIR / "exiobase_2024_leontief_theta1.csv"
OUT_JSON = DATA_DIR / "exiobase_2024_leontief_summary.json"


def stream_z_matrix(url: str, entry: dict, n_sectors: int = 9800, chunk_mb: int = 16, workers: int = 8) -> np.ndarray:
    """Download compressed Z.txt in parallel HTTP Range chunks and stream-parse into (9800, 9800) float64."""
    hdr = fem.fetch_range(url, entry["offset"], entry["offset"] + 255)
    fname_len, extra_len = struct.unpack("<HH", hdr[26:30])
    data_start = entry["offset"] + 30 + fname_len + extra_len
    comp_size = entry["comp_size"]

    chunk_size = chunk_mb * 1024 * 1024
    ranges = []
    cur = 0
    while cur < comp_size:
        end = min(cur + chunk_size - 1, comp_size - 1)
        ranges.append((data_start + cur, data_start + end))
        cur = end + 1

    t0 = time.time()
    print(f"Fetching Z.txt ({comp_size / 1e6:.1f} MB compressed) in {len(ranges)} parallel chunks...")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        comp_chunks = list(pool.map(lambda r: fem.fetch_range(url, r[0], r[1]), ranges))
    print(f"Downloaded Z.txt in {time.time() - t0:.1f}s; streaming decompression into {n_sectors}x{n_sectors} matrix...")

    decomp = zlib.decompressobj(-zlib.MAX_WBITS) if entry["comp_method"] != 0 else None
    Z = np.zeros((n_sectors, n_sectors), dtype=np.float64)
    buf = b""
    line_idx = 0
    data_row = 0

    def process_lines(lines: list[bytes]) -> None:
        nonlocal line_idx, data_row
        for raw_ln in lines:
            line_idx += 1
            if line_idx <= 3:
                continue  # 2 header rows (region, sector) + 1 blank/index header row in EXIOBASE Z.txt
            if not raw_ln.strip():
                continue
            parts = raw_ln.split(b"\t")
            # First two columns are region and sector
            if len(parts) < n_sectors + 2:
                continue
            Z[data_row, :] = np.fromiter((float(x) for x in parts[2 : 2 + n_sectors]), dtype=np.float64, count=n_sectors)
            data_row += 1

    for ch in comp_chunks:
        text_bytes = decomp.decompress(ch) if decomp is not None else ch
        buf += text_bytes
        if b"\n" in buf:
            *complete, buf = buf.split(b"\n")
            process_lines(complete)
    if decomp is not None:
        buf += decomp.flush()
    if buf:
        process_lines(buf.split(b"\n"))

    assert data_row == n_sectors, f"Expected {n_sectors} rows in Z.txt, parsed {data_row}"
    print(f"Parsed Z.txt ({n_sectors}x{n_sectors}) in {time.time() - t0:.1f}s total.")
    return Z


def summarize_and_save(df: pd.DataFrame) -> dict:
    active = df[df["gross_output_meur"] > 1.0].copy()
    valid_e = active[(active["total_ghg_kgco2e_per_eur"] > 1e-6) & (active["direct_ghg_kgco2e_per_eur"] >= 0)]
    valid_s = active[(active["total_slca_risk_hours_per_eur"] > 1e-6) & (active["direct_slca_risk_hours_per_eur"] >= 0)]

    arch_sectors = {
        "A1_AgriFood": "Vegetables, fruit, nuts",
        "A2_PackagingMfg": "Paper and paper products",
        "A3_FreightLogistics": "Other land transportation services",
        "A4_BusinessITServices": "Other business services (74)",
    }
    wa_arch = {}
    for k, sname in arch_sectors.items():
        row = df[(df["region"] == "WA") & (df["sector"] == sname)].iloc[0]
        wa_arch[k] = {
            "sector": sname,
            "direct_ghg": round(float(row["direct_ghg_kgco2e_per_eur"]), 5),
            "total_ghg": round(float(row["total_ghg_kgco2e_per_eur"]), 5),
            "theta1_ghg": round(float(row["theta1_ghg"]), 4),
            "direct_slca": round(float(row["direct_slca_risk_hours_per_eur"]), 5),
            "total_slca": round(float(row["total_slca_risk_hours_per_eur"]), 5),
            "theta1_slca": round(float(row["theta1_slca"]), 4),
        }

    summary = {
        "exiobase_version": "3.11.2 (2024 PxP, 9800x9800 Leontief inverse)",
        "active_sectors_evaluated": int(len(active)),
        "theta1_ghg_quantiles": {
            "p10": round(float(valid_e["theta1_ghg"].quantile(0.10)), 4),
            "p25": round(float(valid_e["theta1_ghg"].quantile(0.25)), 4),
            "median": round(float(valid_e["theta1_ghg"].median()), 4),
            "mean": round(float(valid_e["theta1_ghg"].mean()), 4),
            "p75": round(float(valid_e["theta1_ghg"].quantile(0.75)), 4),
            "p90": round(float(valid_e["theta1_ghg"].quantile(0.90)), 4),
        },
        "theta1_slca_quantiles": {
            "p10": round(float(valid_s["theta1_slca"].quantile(0.10)), 4),
            "p25": round(float(valid_s["theta1_slca"].quantile(0.25)), 4),
            "median": round(float(valid_s["theta1_slca"].median()), 4),
            "mean": round(float(valid_s["theta1_slca"].mean()), 4),
            "p75": round(float(valid_s["theta1_slca"].quantile(0.75)), 4),
            "p90": round(float(valid_s["theta1_slca"].quantile(0.90)), 4),
        },
        "share_sectors_theta1_ghg_below_0_50": round(float((valid_e["theta1_ghg"] < 0.50).mean() * 100.0), 2),
        "share_sectors_theta1_slca_below_0_50": round(float((valid_s["theta1_slca"] < 0.50).mean() * 100.0), 2),
        "wa_archetypes": wa_arch,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    recompute = "--recompute" in sys.argv or not OUT_CSV.exists()
    if not recompute:
        df = pd.read_csv(OUT_CSV)
        assert len(df) == 9800 and {"theta1_ghg", "theta1_slca"}.issubset(df.columns)
        summary = summarize_and_save(df)
        print("Cached Leontief theta_1 table verified:", json.dumps(summary, indent=2))
        return

    exio = pd.read_csv(EXIO_CSV)
    assert len(exio) == 9800
    x = exio["gross_output_meur"].fillna(0.0).to_numpy(dtype=np.float64)

    entries = fem.list_zip_entries(fem.URL)
    Z = stream_z_matrix(fem.URL, entries["Z.txt"], n_sectors=9800)

    # Technical coefficient matrix A_{ij} = Z_{ij} / x_j where x_j > 1e-6
    A = np.zeros_like(Z)
    pos = x > 1e-6
    A[:, pos] = Z[:, pos] / x[None, pos]
    del Z  # free 768 MB immediately

    # Solve (I - A^T) m = d for GHG, total work hours, and S-LCA low-wage risk hours
    d_ghg = exio["ghg_kgco2e_per_eur"].fillna(0.0).to_numpy(dtype=np.float64)
    d_hrs = exio["work_hours_total_per_eur"].fillna(0.0).to_numpy(dtype=np.float64)
    d_slca = exio["slca_risk_hours_per_eur"].fillna(0.0).to_numpy(dtype=np.float64)

    I_minus_AT = np.eye(9800, dtype=np.float64) - A.T
    del A
    rhs = np.column_stack([d_ghg, d_hrs, d_slca])
    t_solve = time.time()
    sol = np.linalg.solve(I_minus_AT, rhs)
    print(f"Solved 9800x9800 Leontief linear system for 3 satellite vectors in {time.time() - t_solve:.2f}s.")

    m_ghg = np.maximum(sol[:, 0], d_ghg)
    m_hrs = np.maximum(sol[:, 1], d_hrs)
    m_slca = np.maximum(sol[:, 2], d_slca)

    out = pd.DataFrame({
        "region": exio["region"],
        "sector": exio["sector"],
        "gross_output_meur": x,
        "direct_ghg_kgco2e_per_eur": np.where(pos, d_ghg, np.nan),
        "total_ghg_kgco2e_per_eur": np.where(pos, m_ghg, np.nan),
        "theta1_ghg": np.where(pos & (m_ghg > 1e-12), np.clip(np.divide(d_ghg, m_ghg, out=np.zeros_like(d_ghg), where=m_ghg > 1e-12), 0.0, 1.0), np.nan),
        "direct_work_hours_per_eur": np.where(pos, d_hrs, np.nan),
        "total_work_hours_per_eur": np.where(pos, m_hrs, np.nan),
        "theta1_work_hours": np.where(pos & (m_hrs > 1e-12), np.clip(np.divide(d_hrs, m_hrs, out=np.zeros_like(d_hrs), where=m_hrs > 1e-12), 0.0, 1.0), np.nan),
        "direct_slca_risk_hours_per_eur": np.where(pos, d_slca, np.nan),
        "total_slca_risk_hours_per_eur": np.where(pos, m_slca, np.nan),
        "theta1_slca": np.where(pos & (m_slca > 1e-12), np.clip(np.divide(d_slca, m_slca, out=np.zeros_like(d_slca), where=m_slca > 1e-12), 0.0, 1.0), np.nan),
    })
    out.to_csv(OUT_CSV, index=False)
    summary = summarize_and_save(out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
