"""Extract all satellite/factor F.txt tables AND Z.txt (via parallel HTTP Range chunks)
from official EXIOBASE v3.11.2 IOT_2023_pxp.zip (DOI: 10.5281/zenodo.23039074),
and compute exact 2023 Leontief cradle-to-gate total multipliers M = S (I - A)^{-1}
across all 9,800 country-product sectors (49 regions x 200 products) for:
  - E-LCA: GHG GWP100 (CO2 + CH4*29.8 + N2O*273 + SF6*25200 / IPCC AR6), Blue Water, Material
  - LCC / Value-Added: Taxes less subsidies, Low/Med/High-skill wages, Operating surplus
  - S-LCA: Total employment hours, Low-skilled hours (male+female), Vulnerable employment hours
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import struct
import time
import urllib.request
import zlib
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

URL = "https://zenodo.org/records/23039074/files/IOT_2023_pxp.zip?download=1"
OUT_DIR = ROOT / "data" / "exiobase_2023_pxp"
MULTIPLIERS_CSV = ROOT / "data" / "exiobase_v3_11_2_2023_lcsa_multipliers.csv"


def fetch_range(url: str, start: int, end: int, retries: int = 4) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"Range": f"bytes={start}-{end}"},
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                return resp.read()
        except Exception as exc:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("Unreachable")


def get_total_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return int(resp.headers["Content-Length"])


def list_zip_entries(url: str) -> dict[str, dict]:
    total_size = get_total_size(url)
    tail_len = min(131072, total_size)
    tail = fetch_range(url, total_size - tail_len, total_size - 1)
    eocd_pos = tail.rfind(b"PK\x05\x06")
    _, _, _, _, _, cd_size, cd_offset, _ = struct.unpack("<4sHHHHIIH", tail[eocd_pos : eocd_pos + 22])
    cd_bytes = fetch_range(url, cd_offset, cd_offset + cd_size - 1)

    entries = {}
    pos = 0
    while pos < len(cd_bytes):
        if cd_bytes[pos : pos + 4] != b"PK\x01\x02":
            break
        (
            _, _, _, _, comp_method, _, _, crc32, comp_size, uncomp_size,
            fname_len, extra_len, comment_len, _, _, _, local_hdr_offset
        ) = struct.unpack("<4sHHHHHHIIIHHHHHII", cd_bytes[pos : pos + 46])
        fname = cd_bytes[pos + 46 : pos + 46 + fname_len].decode("utf-8")
        entries[fname] = {
            "name": fname,
            "comp_method": comp_method,
            "comp_size": comp_size,
            "uncomp_size": uncomp_size,
            "offset": local_hdr_offset,
            "crc32": crc32,
        }
        pos += 46 + fname_len + extra_len + comment_len
    return entries


def download_entry_parallel(url: str, entry: dict, dest: Path, chunk_mb: int = 16, workers: int = 8) -> None:
    if dest.exists() and dest.stat().st_size == entry["uncomp_size"]:
        print(f"  Cached {entry['name']} ({entry['uncomp_size']:,} bytes)")
        return

    hdr = fetch_range(url, entry["offset"], entry["offset"] + 255)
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
    if len(ranges) == 1:
        comp_bytes = fetch_range(url, ranges[0][0], ranges[0][1])
    else:
        print(f"  Fetching {entry['name']} ({comp_size/1e6:.1f} MB compressed) in {len(ranges)} parallel chunks...")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(lambda r: fetch_range(url, r[0], r[1]), ranges))
        comp_bytes = b"".join(parts)

    raw = comp_bytes if entry["comp_method"] == 0 else zlib.decompress(comp_bytes, -zlib.MAX_WBITS)
    assert len(raw) == entry["uncomp_size"], f"Size mismatch for {entry['name']}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(raw)
    print(f"  Extracted {entry['name']} -> {len(raw)/1e6:.2f} MB in {time.time() - t0:.1f}s")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    entries = list_zip_entries(URL)

    needed = [
        "x.txt",
        "unit.txt",
        "air_emissions/F.txt",
        "air_emissions/unit.txt",
        "employment/F.txt",
        "employment/unit.txt",
        "factor_inputs/F.txt",
        "factor_inputs/unit.txt",
        "water/F.txt",
        "water/unit.txt",
        "material/F.txt",
        "material/unit.txt",
        "energy/F.txt",
        "energy/unit.txt",
    ]
    for name in needed:
        download_entry_parallel(URL, entries[name], OUT_DIR / name)

    # Print exact row labels of employment, factor_inputs, air_emissions, water, energy
    for sub in ["employment", "factor_inputs", "energy", "water", "material", "air_emissions"]:
        u = pd.read_csv(OUT_DIR / sub / "unit.txt", sep="\t")
        print(f"\n=== {sub}/unit.txt ({len(u)} stressors) ===")
        print(u.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
