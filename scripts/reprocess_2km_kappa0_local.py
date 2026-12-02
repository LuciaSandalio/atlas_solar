#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convierte localmente los 2,192 archivos diarios históricos 2020-2025 de
`data/processed_2km/` (ESUN=663.274, recorte 1.2) hacia `data/processed_2km_v2/`
con radiometría física oficial BRF = (L · κ₀) / cosZ sin recorte 1.2,
conservando la identidad satelital (GOES-16 < 2025-04-08 <= GOES-19) y trazabilidad
SHA-256 completa sin necesidad de redescargar desde S3.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.fase_1_b_mass_grid2km import ESUN_BY_SAT, SCHEMA_2KM, file_sha256

IN_DIR = ROOT / "data" / "processed_2km"
OUT_DIR = ROOT / "data" / "processed_2km_v2"
GRID_FILE = ROOT / "data" / "ready" / "cordoba_grid_2km_regions.parquet"
GOES19_START = pd.Timestamp("2025-04-08 00:00:00+00:00")

_GRID_SHA = None
_SCRIPT_SHA = None


def spencer_d2(doy: np.ndarray) -> np.ndarray:
    b = 2.0 * np.pi * (doy - 1.0) / 365.0
    inv_d2 = (
        1.000110
        + 0.034221 * np.cos(b)
        + 0.001280 * np.sin(b)
        + 0.000719 * np.cos(2.0 * b)
        + 0.000077 * np.sin(2.0 * b)
    )
    return 1.0 / inv_d2


def _init_worker(grid_sha: str, script_sha: str):
    global _GRID_SHA, _SCRIPT_SHA
    _GRID_SHA = grid_sha
    _SCRIPT_SHA = script_sha


def _convert_day(args_tuple):
    src_str, out_dir_str, overwrite = args_tuple
    src = Path(src_str)
    out_dir = Path(out_dir_str)
    out_file = out_dir / src.name
    sidecar = out_file.with_suffix(".provenance.json")

    if (not overwrite) and out_file.exists() and sidecar.exists():
        return {"day": src.stem.replace("reflectancia_", ""), "status": "EXISTS", "rows": 0}

    df = pd.read_parquet(src)
    if df.empty:
        return {"day": src.stem.replace("reflectancia_", ""), "status": "EMPTY", "rows": 0}

    ts = pd.to_datetime(df["timestamp"], utc=True)
    sat = np.where(ts >= GOES19_START, "G19", "G16")
    doy = ts.dt.dayofyear.to_numpy(dtype=np.float64)
    d2 = spencer_d2(doy)
    esun = np.where(sat == "G19", ESUN_BY_SAT["G19"], ESUN_BY_SAT["G16"])
    kappa0 = np.pi * d2 / esun

    rad = df["radiance"].to_numpy(dtype=np.float64)
    zen = df["zenith_deg"].to_numpy(dtype=np.float64)
    cosz = np.cos(np.radians(zen))
    brf = np.where((cosz > 0.0) & np.isfinite(rad), (rad * kappa0) / cosz, np.nan)
    brf = np.where(np.isfinite(brf), np.maximum(brf, 0.0), np.nan).astype(np.float32)

    out_df = pd.DataFrame({
        "cell_id": df["cell_id"].to_numpy(dtype=np.int32),
        "lon": df["lon"].to_numpy(dtype=np.float32),
        "lat": df["lat"].to_numpy(dtype=np.float32),
        "radiance": df["radiance"].to_numpy(dtype=np.float32),
        "zenith_deg": df["zenith_deg"].to_numpy(dtype=np.float32),
        "azimuth_deg": df["azimuth_deg"].to_numpy(dtype=np.float32),
        "reflectance": brf,
        "timestamp": ts,
        "satellite": sat.astype(str),
        "source_file": f"local_v1_{src.name}",
    })

    extraction_info = {
        "version": 2,
        "grid_sha256": _GRID_SHA,
        "extractor_sha256": _SCRIPT_SHA,
        "minute_step": 30,
        "coverage_status": "LOCAL_RADIANCE_TO_KAPPA0_BRF_2020_2025",
    }
    schema = SCHEMA_2KM.with_metadata({"atlas_extraction": json.dumps(extraction_info)})
    table = pa.Table.from_pandas(out_df, schema=schema, preserve_index=False)

    tmp_out = out_file.with_suffix(".parquet.tmp")
    pq.write_table(table, str(tmp_out), compression="zstd", compression_level=3)
    tmp_out.replace(out_file)

    scenes = []
    uniq_ts = sorted(ts.unique())
    for st in uniq_ts:
        st_sat = "G19" if st >= GOES19_START else "G16"
        st_d2 = float(spencer_d2(np.array([float(st.dayofyear)]))[0])
        st_k0 = float(np.pi * st_d2 / ESUN_BY_SAT[st_sat])
        scenes.append({
            "source_file": src.name,
            "satellite": st_sat,
            "timestamp": str(st),
            "radiometry": "abi_Rad_mul_kappa0_div_cosZ_unclipped",
            "kappa0": st_k0,
            "kappa0_source": "spencer_esun_verified_local",
        })

    tmp_sidecar = sidecar.with_suffix(".json.tmp")
    tmp_sidecar.write_text(json.dumps({
        **extraction_info,
        "source_parquet": str(src.relative_to(ROOT)),
        "source_parquet_sha256": file_sha256(src),
        "scenes": scenes,
        "output_sha256": file_sha256(out_file),
    }))
    tmp_sidecar.replace(sidecar)

    return {"day": src.stem.replace("reflectancia_", ""), "status": "OK", "rows": len(out_df), "max_brf": float(np.nanmax(brf)) if np.isfinite(brf).any() else 0.0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", default="2020,2021,2022,2023,2024,2025")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    years = [y.strip() for y in args.years.split(",") if y.strip()]
    files = sorted(f for y in years for f in IN_DIR.glob(f"reflectancia_{y}*.parquet"))
    print(f"📂 Archivos históricos encontrados ({years[0]}..{years[-1]}): {len(files)}", flush=True)

    grid_sha = file_sha256(GRID_FILE)
    script_sha = file_sha256(__file__)
    tasks = [(str(f), str(OUT_DIR), args.overwrite) for f in files]

    t0 = time.time()
    ok, ex_cnt = 0, 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(grid_sha, script_sha)) as ex:
        for idx, res in enumerate(ex.map(_convert_day, tasks, chunksize=1), start=1):
            if res["status"] == "OK":
                ok += 1
            elif res["status"] == "EXISTS":
                ex_cnt += 1
            if idx % 50 == 0 or idx == len(tasks):
                print(f"[{idx:4d}/{len(tasks):4d}] {res['day']} | OK={ok}, EXISTS={ex_cnt} | {(time.time()-t0)/60:.2f} min", flush=True)
    print(f"✅ Reprocesamiento local κ₀/cosZ completado en {(time.time()-t0)/60:.2f} min", flush=True)


if __name__ == "__main__":
    main()
