#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Inferencia Nativa 2 km (2020-2025, GOES-16/19 kappa0/cosZ) — Estrategia C1 (Midpoint +30m)
==========================================================================================
Reconstruye los 6 años históricos completos (2020-2025, 2.192 días) a partir de las
reflectancias físicas BRF = (L · κ₀) / cosZ almacenadas en data/processed_2km_v2/,
utilizando el modelo 3×4 calibrado con centro horario exacto y generando productos anuales,
mensuales y series horarias en celdas de estaciones para validación integral.

Salidas en --out-dir (default data/ready/atlas_2020_2025_kappa0):
- daily/daily_YYYYMMDD.parquet
- hourly_stations/hourly_YYYYMMDD.parquet (celdas de station_to_grid_2km.parquet)
- annual/atlas_anual_{2020..2025}.parquet
- annual/atlas_monthly_{2020..2025}.npy
- annual/qa_diario_{2020..2025}.parquet
- run_manifest.json
"""
import argparse
import json
import shutil
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pvlib
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

warnings.filterwarnings("ignore", category=RuntimeWarning, module="pvlib")
warnings.filterwarnings("ignore", category=FutureWarning, module="models.atlas_native")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.atlas_contract import FEATURES, predict_regional, season, sha256, validate_models
from models.atlas_native import DailyEnergy, ENERGY_COLUMNS, GridSolar, irradiance_and_pv, native_features
from scripts.run_atlas_2026_kappa0 import _apply_daily_gapfill

READY_DIR = ROOT / "data" / "ready"
IN_DIR_V2 = ROOT / "data" / "processed_2km_v2"
CANDIDATE_DIR = READY_DIR / "atlas_candidate_kappa0_brf"
B0_FILE = READY_DIR / "b0_model" / "B0_params_kappa0_brf.json"
DEFAULT_OUT_DIR = READY_DIR / "atlas_2020_2025_kappa0"
DEF_DIR = READY_DIR / "atlas_definitivo_2km"

_W_GRID = None
_W_MODELS = None
_W_B0 = None
_W_SOLAR = None
_W_STATION_CELLS = None


def _init_worker(grid_path: str, model_path: str, b0_path: str, station_cells: list[int]):
    global _W_GRID, _W_MODELS, _W_B0, _W_SOLAR, _W_STATION_CELLS
    _W_GRID = pd.read_parquet(grid_path).sort_values("cell_id").reset_index(drop=True)
    _W_MODELS = joblib.load(model_path)
    validate_models(_W_MODELS)
    _W_B0 = json.loads(Path(b0_path).read_text())
    _W_SOLAR = GridSolar(_W_GRID)
    _W_STATION_CELLS = set(int(c) for c in station_cells)


def _process_day_hist(args_tuple):
    fpath, daily_dir, station_hourly_dir, full_hourly_dir, save_station_hourly, save_full_hourly, mode, overwrite = args_tuple
    global _W_GRID, _W_MODELS, _W_B0, _W_SOLAR, _W_STATION_CELLS
    fpath = Path(fpath)
    day = fpath.name.replace("reflectancia_", "").replace(".parquet", "")
    daily_out = Path(daily_dir) / f"daily_{day}.parquet"
    stn_out = Path(station_hourly_dir) / f"hourly_{day}.parquet"
    full_out = Path(full_hourly_dir) / f"hourly_{day}.parquet"

    need_daily = overwrite or (not daily_out.exists())
    need_stn = save_station_hourly and (overwrite or (not stn_out.exists()))
    need_full = save_full_hourly and (overwrite or (not full_out.exists()))
    if not (need_daily or need_stn or need_full):
        return {"day": day, "status": "EXISTS"}

    t0 = time.time()
    raw = pd.read_parquet(fpath)
    if raw.empty:
        return {"day": day, "status": "EMPTY"}

    with threadpool_limits(limits=1):
        _, aligned = native_features(raw, _W_B0, _W_GRID)
        ids = _W_GRID["cell_id"].to_numpy()
        weights = _W_GRID[["weight_R0", "weight_R1", "weight_R2"]].to_numpy()
        by_time = {t: grp.set_index("cell_id") for t, grp in aligned.groupby("timestamp")}

        day_ts = pd.Timestamp(day).tz_localize("UTC").normalize()
        # Esquinas + centro del dominio para descarte exacto de horas nocturnas puras (>93° en toda Córdoba)
        lat_min, lat_max = float(_W_GRID["lat"].min()), float(_W_GRID["lat"].max())
        lon_min, lon_max = float(_W_GRID["lon"].min()), float(_W_GRID["lon"].max())
        c_lats = np.array([lat_min, lat_min, lat_max, lat_max, 0.5 * (lat_min + lat_max)])
        c_lons = np.array([lon_min, lon_max, lon_min, lon_max, 0.5 * (lon_min + lon_max)])
        start = None
        acc = DailyEnergy(ids)
        stn_frames = []
        full_frames = []
        n_cells = len(ids)
        false_arr = np.zeros(n_cells, dtype=bool)
        zero_energy = {k: np.zeros(n_cells, dtype=np.float32) for k in ENERGY_COLUMNS}
        exp_mat = np.zeros((n_cells, 24), dtype=bool)
        val_mat = np.zeros((n_cells, 24), dtype=bool)
        kt_mat = np.full((n_cells, 24), np.nan, dtype=np.float64)
        eval_states = {}
        stn_mask_grid = np.isin(ids, list(_W_STATION_CELLS))

        for h in range(24):
            cur_t = day_ts + pd.Timedelta(hours=h)
            mid_t = cur_t + pd.Timedelta(minutes=30)
            end_t = cur_t + pd.Timedelta(hours=1)
            c_idx = pd.DatetimeIndex([cur_t, mid_t, end_t]).repeat(5)
            c_zen = pvlib.solarposition.get_solarposition(
                c_idx, np.tile(c_lats, 3), np.tile(c_lons, 3)
            )["apparent_zenith"].to_numpy()
            if c_zen.min() > 93.0 and cur_t not in by_time:
                acc.add(pd.DataFrame({
                    "cell_id": ids,
                    "timestamp": cur_t,
                    "expected_daylight": false_arr,
                    "valid_daylight": false_arr,
                    **zero_energy,
                }))
                start = None
                continue

            if start is None:
                start = _W_SOLAR.at(cur_t)
            middle = _W_SOLAR.at(mid_t)
            end = _W_SOLAR.at(end_t)
            expected = np.minimum.reduce([start["apparent_zenith"], middle["apparent_zenith"], end["apparent_zenith"]]) < 90
            model_domain = (middle["ghi_cs"] > 20) & (middle["apparent_zenith"] < 87)

            part = by_time.get(cur_t, pd.DataFrame(columns=[*FEATURES, "complete_pair"])).reindex(ids)
            features = part[FEATURES].to_numpy(dtype=float)
            complete = part["complete_pair"].eq(True).to_numpy()
            eligible = model_domain & complete
            features[~eligible] = np.nan

            kt = predict_regional(_W_MODELS, season(cur_t.month), features, middle["ghi_cs"], weights, mode=mode)
            values = irradiance_and_pv(kt * middle["ghi_cs"], middle, mid_t)
            valid = expected & np.logical_and.reduce([np.isfinite(x) for x in values.values()])

            for v in values.values():
                v[~expected] = 0.0
                v[expected & ~valid] = np.nan

            exp_mat[:, h] = expected
            val_mat[:, h] = valid
            kt_mat[valid, h] = kt[valid]
            if np.any(expected & ~valid & (middle["ghi_cs"] > 0)):
                eval_states[h] = middle

            frame = pd.DataFrame({
                "cell_id": ids,
                "timestamp": cur_t,
                "expected_daylight": expected,
                "valid_daylight": valid,
                "complete_scene_pair": complete,
                "within_model_domain": model_domain,
                "ghi_cs": middle["ghi_cs"].astype(np.float32),
                "kt": np.where(valid, kt, np.nan).astype(np.float32),
                "zenith_deg": middle["zenith"].astype(np.float32),
                **{k: v.astype(np.float32) for k, v in values.items()},
            })
            acc.add(frame)
            if save_station_hourly and (expected & stn_mask_grid).any():
                stn_frames.append(frame[frame["expected_daylight"] & stn_mask_grid])
            if save_full_hourly and expected.any():
                full_frames.append(frame[frame["expected_daylight"]])
            start = end

        daily_df = _W_GRID[["cell_id", "lat", "lon", "region", "in_province"]].merge(
            acc.finish(), on="cell_id", validate="one_to_one"
        )
        _apply_daily_gapfill(daily_df, day_ts, exp_mat, val_mat, kt_mat, eval_states)
        daily_df["date"] = day

        if need_daily:
            tmp_d = daily_out.with_suffix(".parquet.tmp")
            daily_df.to_parquet(tmp_d, index=False, compression="zstd")
            tmp_d.rename(daily_out)

        if need_stn and stn_frames:
            df_s = pd.concat(stn_frames, ignore_index=True)
            tmp_s = stn_out.with_suffix(".parquet.tmp")
            df_s.to_parquet(tmp_s, index=False, compression="zstd")
            tmp_s.rename(stn_out)

        if need_full and full_frames:
            df_f = pd.concat(full_frames, ignore_index=True)
            tmp_f = full_out.with_suffix(".parquet.tmp")
            df_f.to_parquet(tmp_f, index=False, compression="zstd")
            tmp_f.rename(full_out)

    return {
        "day": day,
        "status": "OK",
        "cov_mean": float(daily_df["coverage_pct"].mean()),
        "obs_ghi_mean": float(daily_df.loc[daily_df["in_province"], "observed_ghi_kwh_m2"].mean()),
        "fill_ghi_mean": float(daily_df.loc[daily_df["in_province"], "ghi_kwh_m2"].mean()),
        "time_s": time.time() - t0,
    }


def aggregate_years(years: list[int], daily_dir: Path, annual_dir: Path, grid: pd.DataFrame, contract_info: dict):
    annual_dir.mkdir(parents=True, exist_ok=True)
    prov_mask = grid["in_province"].to_numpy(dtype=bool)
    n_cells = len(grid)
    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    summaries = {}

    float32_cols = [
        "ghi_kwh_m2",
        "dni_kwh_m2",
        "dhi_kwh_m2",
        "poa_fixed_kwh_m2",
        "poa_tracker_kwh_m2",
        "yf_fixed_kwh_kwp",
        "yf_tracker_kwh_kwp",
        "observed_ghi_kwh_m2",
    ]
    count_cols = ["n_valid_hours", "n_expected_hours"]

    for y in years:
        files = sorted(daily_dir.glob(f"daily_{y}*.parquet"))
        if not files:
            print(f"⚠️ Sin archivos diarios para {y}", flush=True)
            continue

        accum_f = {c: np.zeros(n_cells, dtype=np.float64) for c in float32_cols}
        accum_i = {c: np.zeros(n_cells, dtype=np.int64) for c in count_cols}
        monthly = np.zeros((n_cells, 12), dtype=np.float64)
        qa_rows = []

        for f in files:
            d = pd.read_parquet(f).sort_values("cell_id").reset_index(drop=True)
            if not np.array_equal(d["cell_id"].to_numpy(), grid["cell_id"].to_numpy()):
                raise ValueError(f"Orden de cell_id inconsistente en {f.name}")
            m_idx = int(str(d["date"].iloc[0])[4:6]) - 1
            for c in float32_cols:
                accum_f[c] += d[c].to_numpy(dtype=np.float64)
            for c in count_cols:
                accum_i[c] += d[c].to_numpy(dtype=np.int64)
            monthly[:, m_idx] += d["ghi_kwh_m2"].to_numpy(dtype=np.float64)
            qa_rows.append({
                "date": str(d["date"].iloc[0]),
                "coverage_pct_mean": float(d.loc[prov_mask, "coverage_pct"].mean()),
                "observed_ghi_mean": float(d.loc[prov_mask, "observed_ghi_kwh_m2"].mean()),
                "ghi_mean": float(d.loc[prov_mask, "ghi_kwh_m2"].mean()),
                "dni_mean": float(d.loc[prov_mask, "dni_kwh_m2"].mean()),
            })

        run_id = f"kappa0_brf_c1_{y}_{run_stamp}"
        df_out = pd.DataFrame({
            "cell_id": grid["cell_id"].to_numpy(dtype=np.int32),
            "lat": grid["lat"].to_numpy(dtype=np.float64),
            "lon": grid["lon"].to_numpy(dtype=np.float64),
            "in_province": prov_mask,
            "region": grid["region"].to_numpy(dtype=np.int32),
            **{c: accum_f[c].astype(np.float32) for c in float32_cols},
            "n_valid_hours": accum_i["n_valid_hours"].astype(np.int32),
            "n_expected_hours": accum_i["n_expected_hours"].astype(np.int32),
            "coverage_pct": (100.0 * accum_i["n_valid_hours"] / np.maximum(accum_i["n_expected_hours"], 1)).astype(np.float32),
            "run_id": run_id,
        })

        tbl = pa.Table.from_pandas(df_out, preserve_index=False)
        existing_meta = tbl.schema.metadata or {}
        prov_meta = {
            **contract_info,
            "year": y,
            "n_days": len(files),
            "run_id": run_id,
        }
        tbl = tbl.replace_schema_metadata({**existing_meta, b"atlas_run": json.dumps(prov_meta).encode("utf-8")})
        out_pq = annual_dir / f"atlas_anual_{y}.parquet"
        pq.write_table(tbl, out_pq, compression="zstd")

        out_npy = annual_dir / f"atlas_monthly_{y}.npy"
        np.save(out_npy, monthly.astype(np.float32))
        pd.DataFrame(qa_rows).to_parquet(annual_dir / f"qa_diario_{y}.parquet", index=False)

        s = {
            "year": y,
            "n_days": len(files),
            "run_id": run_id,
            "coverage_pct_mean": round(float(df_out.loc[prov_mask, "coverage_pct"].mean()), 2),
            "ghi_mean_kwh_m2": round(float(df_out.loc[prov_mask, "ghi_kwh_m2"].mean()), 2),
            "observed_ghi_mean_kwh_m2": round(float(df_out.loc[prov_mask, "observed_ghi_kwh_m2"].mean()), 2),
            "dni_mean_kwh_m2": round(float(df_out.loc[prov_mask, "dni_kwh_m2"].mean()), 2),
            "dhi_mean_kwh_m2": round(float(df_out.loc[prov_mask, "dhi_kwh_m2"].mean()), 2),
            "poa_fixed_mean_kwh_m2": round(float(df_out.loc[prov_mask, "poa_fixed_kwh_m2"].mean()), 2),
            "poa_tracker_mean_kwh_m2": round(float(df_out.loc[prov_mask, "poa_tracker_kwh_m2"].mean()), 2),
            "yf_fixed_mean_kwh_kwp": round(float(df_out.loc[prov_mask, "yf_fixed_kwh_kwp"].mean()), 2),
            "yf_tracker_mean_kwh_kwp": round(float(df_out.loc[prov_mask, "yf_tracker_kwh_kwp"].mean()), 2),
        }
        summaries[str(y)] = s
        print(
            f"✅ {y} ({len(files)} días): GHI={s['ghi_mean_kwh_m2']:.1f} (obs={s['observed_ghi_mean_kwh_m2']:.1f}), "
            f"DNI={s['dni_mean_kwh_m2']:.1f}, Yf_trk={s['yf_tracker_mean_kwh_kwp']:.1f}, cov={s['coverage_pct_mean']:.1f}%",
            flush=True,
        )

    return summaries


def promote_to_definitivo(annual_dir: Path, years: list[int]):
    backup_dir = READY_DIR / f"archive_pre_kappa0_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    backup_dir.mkdir(parents=True, exist_ok=True)
    for fname in list(DEF_DIR.glob("atlas_*")) + list(DEF_DIR.glob("qa_diario_*")):
        shutil.copy2(fname, backup_dir / fname.name)
    for y in years:
        for pat in (f"atlas_anual_{y}.parquet", f"atlas_monthly_{y}.npy", f"qa_diario_{y}.parquet"):
            src = annual_dir / pat
            if src.exists():
                shutil.copy2(src, DEF_DIR / pat)
    print(f"📦 Backup previo en {backup_dir.name} y archivos {years} promovidos a {DEF_DIR}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=IN_DIR_V2)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--model-dir", type=Path, default=CANDIDATE_DIR)
    parser.add_argument("--b0-file", type=Path, default=B0_FILE)
    parser.add_argument("--years", default="2020,2021,2022,2023,2024,2025")
    parser.add_argument("--mode", default="blended", choices=("blended", "hard"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-station-hourly", action="store_true")
    parser.add_argument("--save-full-hourly", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--only-aggregate", action="store_true")
    parser.add_argument("--promote", action="store_true")
    args = parser.parse_args()

    years = [int(y.strip()) for y in args.years.split(",") if y.strip()]
    grid_path = READY_DIR / "cordoba_grid_2km_regions.parquet"
    grid = pd.read_parquet(grid_path).sort_values("cell_id").reset_index(drop=True)
    s2g = pd.read_parquet(READY_DIR / "station_to_grid_2km.parquet")
    station_cells = sorted(set(s2g["cell_id_2km"].astype(int).tolist()))

    daily_dir = args.out_dir / "daily"
    stn_hourly_dir = args.out_dir / "hourly_stations"
    full_hourly_dir = args.out_dir / "hourly"
    annual_dir = args.out_dir / "annual"
    daily_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_station_hourly:
        stn_hourly_dir.mkdir(parents=True, exist_ok=True)
    if args.save_full_hourly:
        full_hourly_dir.mkdir(parents=True, exist_ok=True)

    model_path = args.model_dir / "models_regional_seasonal.pkl"
    contract_path = args.model_dir / "contract.json"
    contract_info = {
        "radiometry": "abi_Rad_mul_kappa0_div_cosZ_unclipped",
        "clearsky_midpoint_offset_min": 30,
        "mode": args.mode,
        "model_sha256": sha256(model_path),
        "b0_sha256": sha256(args.b0_file),
        "contract_sha256": sha256(contract_path) if contract_path.exists() else None,
    }

    if not args.only_aggregate:
        files = []
        for y in years:
            for f in sorted(args.input_dir.glob(f"reflectancia_{y}*.parquet")):
                prov_f = f.with_suffix(".provenance.json")
                if prov_f.exists():
                    prov = json.loads(prov_f.read_text())
                    scenes = prov.get("scenes", [])
                    if scenes and scenes[0].get("radiometry") == "abi_Rad_mul_kappa0_div_cosZ_unclipped":
                        files.append(f)
                        continue
                print(f"⚠️ Omitiendo {f.name}: sin provenance kappa0/cosZ válido.", flush=True)
        print(f"📂 Archivos verificados ({years}): {len(files)}", flush=True)
        if not files:
            raise RuntimeError(f"Sin archivos para {years} en {args.input_dir}")

        tasks = [
            (
                str(f),
                str(daily_dir),
                str(stn_hourly_dir),
                str(full_hourly_dir),
                not args.no_station_hourly,
                args.save_full_hourly,
                args.mode,
                args.overwrite,
            )
            for f in files
        ]
        t0 = time.time()
        n_ok = 0
        n_exists = 0
        with ProcessPoolExecutor(
            max_workers=min(args.workers, len(tasks)),
            initializer=_init_worker,
            initargs=(str(grid_path), str(model_path), str(args.b0_file), station_cells),
        ) as ex:
            for idx, res in enumerate(ex.map(_process_day_hist, tasks, chunksize=4), start=1):
                if res["status"] == "OK":
                    n_ok += 1
                elif res["status"] == "EXISTS":
                    n_exists += 1
                if idx % 50 == 0 or idx == len(tasks):
                    print(
                        f"[{idx:4d}/{len(tasks):4d}] {res['day']} | OK={n_ok}, EXISTS={n_exists} | {(time.time()-t0)/60:.2f} min",
                        flush=True,
                    )
        print(f"⏱️ Inferencia 2020-2025 completada en {(time.time()-t0)/60:.2f} min", flush=True)

    summaries = aggregate_years(years, daily_dir, annual_dir, grid, contract_info)
    (args.out_dir / "run_manifest.json").write_text(
        json.dumps({"created_at": datetime.now(timezone.utc).isoformat(), "contract": contract_info, "years": summaries}, indent=2) + "\n"
    )

    if args.promote:
        promote_to_definitivo(annual_dir, years)


if __name__ == "__main__":
    main()
