#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Inferencia Nativa 2 km (GOES-19 kappa0/cosZ) y Mapa de Irradiación 2026 Disponible
==================================================================================
Utiliza el modelo candidato 3×4 calibrado con BRF = (L · κ₀) / cosZ y la cadena
física oficial (models/atlas_native.py + models/atlas_contract.py) para procesar
todos los días disponibles de 2026 en data/processed_2km_v2/.

Salidas:
- data/ready/atlas_2026_kappa0/daily/daily_YYYYMMDD.parquet
- data/ready/atlas_2026_kappa0/hourly/hourly_YYYYMMDD.parquet (opcional --save-hourly)
- data/ready/atlas_2026_kappa0/atlas_2026_disponible_2km.parquet
- data/ready/atlas_2026_kappa0/maps/*.tif (GeoTIFFs 2 km oficiales EPSG:4326)
- reportes/figures/atlas_2026_disponible_panel.png
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import geopandas as gpd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rasterio.transform import from_origin
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.atlas_contract import FEATURES, predict_regional, season, validate_models
from models.atlas_native import DailyEnergy, ENERGY_COLUMNS, GridSolar, irradiance_and_pv, native_features
from scripts.exportar_catalogo_geotiff_oficial import NODATA_VALUE, export_cog

READY_DIR = ROOT / "data" / "ready"
IN_DIR_V2 = ROOT / "data" / "processed_2km_v2"
CANDIDATE_DIR = READY_DIR / "atlas_candidate_kappa0_brf"
B0_FILE = READY_DIR / "b0_model" / "B0_params_kappa0_brf.json"
DEFAULT_OUT_DIR = READY_DIR / "atlas_2026_kappa0"

_W_GRID = None
_W_MODELS = None
_W_B0 = None
_W_SOLAR = None


def _init_worker(grid_path: str, model_path: str, b0_path: str):
    global _W_GRID, _W_MODELS, _W_B0, _W_SOLAR
    _W_GRID = pd.read_parquet(grid_path).sort_values("cell_id").reset_index(drop=True)
    _W_MODELS = joblib.load(model_path)
    validate_models(_W_MODELS)
    _W_B0 = json.loads(Path(b0_path).read_text())
    _W_SOLAR = GridSolar(_W_GRID)


def _process_day(args_tuple):
    fpath, daily_dir, hourly_dir, save_hourly, mode, overwrite = args_tuple
    global _W_GRID, _W_MODELS, _W_B0, _W_SOLAR
    fpath = Path(fpath)
    day = fpath.name.replace("reflectancia_", "").replace(".parquet", "")
    daily_out = Path(daily_dir) / f"daily_{day}.parquet"
    hourly_out = Path(hourly_dir) / f"hourly_{day}.parquet"

    if (not overwrite) and daily_out.exists() and (not save_hourly or hourly_out.exists()):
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
        start = _W_SOLAR.at(day_ts)
        acc = DailyEnergy(ids)
        hourly_frames = []
        n_cells = len(ids)
        exp_mat = np.zeros((n_cells, 24), dtype=bool)
        val_mat = np.zeros((n_cells, 24), dtype=bool)
        kt_mat = np.full((n_cells, 24), np.nan, dtype=np.float64)
        eval_states = {}

        for h in range(24):
            cur_t = day_ts + pd.Timedelta(hours=h)
            mid_t = cur_t + pd.Timedelta(minutes=30)
            middle = _W_SOLAR.at(mid_t)
            end = _W_SOLAR.at(cur_t + pd.Timedelta(hours=1))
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
            if save_hourly and valid.any():
                hourly_frames.append(frame[frame["expected_daylight"]])
            start = end

        daily_df = _W_GRID[["cell_id", "lat", "lon", "region", "in_province"]].merge(
            acc.finish(), on="cell_id", validate="one_to_one"
        )
        _apply_daily_gapfill(daily_df, day_ts, exp_mat, val_mat, kt_mat, eval_states)
        daily_df["date"] = day

        tmp_d = daily_out.with_suffix(".parquet.tmp")
        daily_df.to_parquet(tmp_d, index=False, compression="zstd")
        tmp_d.rename(daily_out)

        if save_hourly and hourly_frames:
            df_h = pd.concat(hourly_frames, ignore_index=True)
            tmp_h = hourly_out.with_suffix(".parquet.tmp")
            df_h.to_parquet(tmp_h, index=False, compression="zstd")
            tmp_h.rename(hourly_out)

    return {
        "day": day,
        "status": "OK",
        "cov_mean": float(daily_df["coverage_pct"].mean()),
        "obs_ghi_mean": float(daily_df.loc[daily_df["in_province"], "observed_ghi_kwh_m2"].mean()),
        "fill_ghi_mean": float(daily_df.loc[daily_df["in_province"], "ghi_kwh_m2"].mean()),
        "time_s": time.time() - t0,
    }


_FILL_MAP = [
    ("ghi", "observed_ghi_kwh_m2", "ghi_kwh_m2"),
    ("dni", "observed_dni_kwh_m2", "dni_kwh_m2"),
    ("dhi", "observed_dhi_kwh_m2", "dhi_kwh_m2"),
    ("poa_fixed", "observed_poa_fixed_kwh_m2", "poa_fixed_kwh_m2"),
    ("poa_tracker", "observed_poa_tracker_kwh_m2", "poa_tracker_kwh_m2"),
    ("pac_fixed", "observed_yf_fixed_kwh_kwp", "yf_fixed_kwh_kwp"),
    ("pac_tracker", "observed_yf_tracker_kwh_kwp", "yf_tracker_kwh_kwp"),
]


def _apply_daily_gapfill(daily_df: pd.DataFrame, day_ts: pd.Timestamp, exp_mat: np.ndarray, val_mat: np.ndarray, kt_mat: np.ndarray, eval_states: dict):
    """Reconstruye las horas diurnas faltantes (cortes de escena o crepúsculos) preservando observed_*."""
    kt_filled = pd.DataFrame(kt_mat).interpolate(axis=1, limit_direction="both").fillna(0.65).to_numpy()
    kt_filled = np.clip(kt_filled, 0.0, 1.0)
    add_sums = {k: np.zeros(len(daily_df), dtype=np.float64) for k, _, _ in _FILL_MAP}

    for h, state_h in eval_states.items():
        miss = exp_mat[:, h] & (~val_mat[:, h]) & (state_h["ghi_cs"] > 0)
        if not np.any(miss):
            continue
        mid_t = day_ts + pd.Timedelta(hours=h, minutes=30)
        sub_state = {k: (v[miss] if isinstance(v, np.ndarray) and v.shape[:1] == (len(daily_df),) else v) for k, v in state_h.items()}
        vals = irradiance_and_pv(kt_filled[miss, h] * sub_state["ghi_cs"], sub_state, mid_t)
        for k, _, _ in _FILL_MAP:
            arr = np.nan_to_num(vals[k], nan=0.0, posinf=0.0, neginf=0.0)
            add_sums[k][miss] += arr / 1000.0

    for k, obs_col, fill_col in _FILL_MAP:
        daily_df[fill_col] = daily_df[obs_col].to_numpy(dtype=np.float64) + add_sums[k]


def _backfill_day_worker(args_tuple):
    """Rellena ghi_kwh_m2..yf_tracker_kwh_kwp en un daily_YYYYMMDD.parquet existente usando hourly_YYYYMMDD."""
    daily_path_str, hourly_path_str, force = args_tuple
    global _W_GRID, _W_SOLAR
    t0 = time.time()
    daily_path = Path(daily_path_str)
    hourly_path = Path(hourly_path_str)
    day = daily_path.stem.replace("daily_", "")

    daily_df = pd.read_parquet(daily_path).sort_values("cell_id").reset_index(drop=True)
    if (not force) and daily_df["ghi_kwh_m2"].notna().all():
        return {"day": day, "status": "EXISTS", "fill_ghi_mean": float(daily_df.loc[daily_df["in_province"], "ghi_kwh_m2"].mean())}

    ids = _W_GRID["cell_id"].to_numpy()
    n_cells = len(ids)
    hr_df = pd.read_parquet(hourly_path, columns=["cell_id", "timestamp", "valid_daylight", "kt"])
    hr_df["ts"] = pd.to_datetime(hr_df["timestamp"], utc=True)
    by_h = {int(ts.hour): grp.set_index("cell_id").reindex(ids) for ts, grp in hr_df.groupby("ts")}

    day_ts = pd.Timestamp(day).tz_localize("UTC").normalize()
    start = _W_SOLAR.at(day_ts)
    exp_mat = np.zeros((n_cells, 24), dtype=bool)
    val_mat = np.zeros((n_cells, 24), dtype=bool)
    kt_mat = np.full((n_cells, 24), np.nan, dtype=np.float64)
    start_states = {}

    for h in range(24):
        cur_t = day_ts + pd.Timedelta(hours=h)
        middle = _W_SOLAR.at(cur_t + pd.Timedelta(minutes=30))
        end = _W_SOLAR.at(cur_t + pd.Timedelta(hours=1))
        expected = np.minimum.reduce([start["apparent_zenith"], middle["apparent_zenith"], end["apparent_zenith"]]) < 90
        exp_mat[:, h] = expected
        if h in by_h:
            val_h = by_h[h]["valid_daylight"].eq(True).to_numpy()
            val_mat[:, h] = val_h
            kt_mat[val_h, h] = by_h[h]["kt"].to_numpy()[val_h]
        if np.any(expected & ~val_mat[:, h] & (middle["ghi_cs"] > 0)):
            start_states[h] = middle
        start = end

    _apply_daily_gapfill(daily_df, day_ts, exp_mat, val_mat, kt_mat, start_states)
    tmp_d = daily_path.with_suffix(".parquet.tmp")
    daily_df.to_parquet(tmp_d, index=False, compression="zstd")
    tmp_d.rename(daily_path)

    return {
        "day": day,
        "status": "OK",
        "cov_mean": float(daily_df["coverage_pct"].mean()),
        "obs_ghi_mean": float(daily_df.loc[daily_df["in_province"], "observed_ghi_kwh_m2"].mean()),
        "fill_ghi_mean": float(daily_df.loc[daily_df["in_province"], "ghi_kwh_m2"].mean()),
        "time_s": time.time() - t0,
    }


def export_geotiff(grid_df: pd.DataFrame, values: np.ndarray, out_tif: Path, var_name: str, units: str, desc: str, period: str):
    """Rasteriza la grilla canónica 2 km (0.0180°) al formato oficial Cloud-Optimized GeoTIFF."""
    lons = np.sort(grid_df["lon"].unique())
    lats = np.sort(grid_df["lat"].unique())
    d_lon = 0.0180
    d_lat = 0.0180
    nx, ny = len(lons), len(lats)
    raster_transform = from_origin(lons.min() - d_lon / 2.0, lats.max() + d_lat / 2.0, d_lon, d_lat)

    row_idx = np.round((lats.max() - grid_df["lat"].to_numpy()) / d_lat).astype(int)
    col_idx = np.round((grid_df["lon"].to_numpy() - lons.min()) / d_lon).astype(int)
    in_prov = grid_df["in_province"].to_numpy().astype(bool)

    grid_2d = np.full((ny, nx), NODATA_VALUE, dtype=np.float32)
    grid_2d[row_idx[in_prov], col_idx[in_prov]] = values[in_prov].astype(np.float32)
    meta = {
        "PROYECTO": "Atlas Solar de la Provincia de Cordoba (ATLAS II)",
        "INSTITUCION": "FCEFyN - Universidad Nacional de Cordoba / OHMC",
        "RESOLUCION": "2.0 km (0.018 deg)",
        "SISTEMA_COORDENADAS": "EPSG:4326 (WGS 84)",
        "METODO_MODELO": "HybridBDJPT_HGB 3x4 (Estrategia C, BRF kappa0/cosZ)",
        "PERIODO": period,
        "VARIABLE": var_name,
        "UNITS": units,
        "DESCRIPTION": desc,
        "NODATA": str(NODATA_VALUE),
    }
    export_cog(out_tif, grid_2d, raster_transform, meta)


def aggregate_and_plot(daily_dir: Path, out_dir: Path, grid: pd.DataFrame):
    daily_files = sorted(daily_dir.glob("daily_*.parquet"))
    if not daily_files:
        raise RuntimeError("No hay archivos diarios para agregar.")

    print(f"\n📊 Agregando {len(daily_files)} días de 2026...")
    cols_sum = [
        "observed_ghi_kwh_m2",
        "observed_dni_kwh_m2",
        "observed_dhi_kwh_m2",
        "observed_poa_fixed_kwh_m2",
        "observed_poa_tracker_kwh_m2",
        "observed_yf_fixed_kwh_kwp",
        "observed_yf_tracker_kwh_kwp",
        "ghi_kwh_m2",
        "dni_kwh_m2",
        "dhi_kwh_m2",
        "poa_fixed_kwh_m2",
        "poa_tracker_kwh_m2",
        "yf_fixed_kwh_kwp",
        "yf_tracker_kwh_kwp",
        "n_expected_hours",
        "n_valid_hours",
    ]
    accum = None
    days_list = []
    for f in daily_files:
        d = pd.read_parquet(f).sort_values("cell_id").reset_index(drop=True)
        days_list.append(str(d["date"].iloc[0]))
        if accum is None:
            accum = d[cols_sum].astype(np.float64).copy()
        else:
            accum += d[cols_sum].astype(np.float64)

    n_days = len(daily_files)
    summary = grid[["cell_id", "lon", "lat", "region", "in_province"]].copy()
    for c in cols_sum:
        summary[c] = accum[c].to_numpy()
    has_fill = np.isfinite(summary["ghi_kwh_m2"]).all()
    use_prefix = "" if has_fill else "observed_"
    summary["n_days"] = n_days
    summary["coverage_pct"] = 100.0 * summary["n_valid_hours"] / np.maximum(summary["n_expected_hours"], 1.0)
    summary["observed_ghi_diario_medio_kwh_m2"] = summary["observed_ghi_kwh_m2"] / n_days
    summary["ghi_diario_medio_kwh_m2"] = summary[f"{use_prefix}ghi_kwh_m2"] / n_days
    summary["dni_diario_medio_kwh_m2"] = summary[f"{use_prefix}dni_kwh_m2"] / n_days
    summary["dhi_diario_medio_kwh_m2"] = summary[f"{use_prefix}dhi_kwh_m2"] / n_days
    summary["poa_fixed_diario_medio_kwh_m2"] = summary[f"{use_prefix}poa_fixed_kwh_m2"] / n_days
    summary["poa_tracker_diario_medio_kwh_m2"] = summary[f"{use_prefix}poa_tracker_kwh_m2"] / n_days
    summary["yf_fixed_diario_medio_kwh_kwp"] = summary[f"{use_prefix}yf_fixed_kwh_kwp"] / n_days
    summary["yf_tracker_diario_medio_kwh_kwp"] = summary[f"{use_prefix}yf_tracker_kwh_kwp"] / n_days
    summary["cf_fixed_pct"] = 100.0 * summary[f"{use_prefix}yf_fixed_kwh_kwp"] / (n_days * 24.0)
    summary["cf_tracker_pct"] = 100.0 * summary[f"{use_prefix}yf_tracker_kwh_kwp"] / (n_days * 24.0)
    summary["ganancia_tracker_pct"] = 100.0 * (
        summary[f"{use_prefix}yf_tracker_kwh_kwp"] / np.maximum(summary[f"{use_prefix}yf_fixed_kwh_kwp"], 1e-6) - 1.0
    )

    out_pq = out_dir / "atlas_2026_disponible_2km.parquet"
    summary.to_parquet(out_pq, index=False)

    # Exportar GeoTIFFs
    maps_dir = out_dir / "maps"
    period_str = f"{days_list[0]}-{days_list[-1]} ({n_days} dias)"
    for col, fname, var_n, unit, desc in [
        (f"{use_prefix}ghi_kwh_m2", "cordoba_2026_ghi_acumulado_kwh_m2.tif", "GHI_ACUM", "kWh/m2", "GHI acumulada 2026 disponible"),
        ("ghi_diario_medio_kwh_m2", "cordoba_2026_ghi_diario_medio_kwh_m2.tif", "GHI_DIARIO", "kWh/m2/dia", "GHI diario medio 2026 disponible"),
        (f"{use_prefix}dni_kwh_m2", "cordoba_2026_dni_acumulado_kwh_m2.tif", "DNI_ACUM", "kWh/m2", "DNI acumulada 2026 disponible"),
        (f"{use_prefix}yf_fixed_kwh_kwp", "cordoba_2026_yf_fijo_acumulado_kwh_kwp.tif", "YF_FIJO", "kWh/kWp", "Rendimiento especifico fijo acumulado 2026"),
        (f"{use_prefix}yf_tracker_kwh_kwp", "cordoba_2026_yf_tracker_acumulado_kwh_kwp.tif", "YF_TRACKER", "kWh/kWp", "Rendimiento especifico tracker acumulado 2026"),
    ]:
        export_geotiff(summary, summary[col].to_numpy(), maps_dir / fname, var_n, unit, desc, period_str)

    # Figura resumen 2026
    prov_bnd = gpd.read_file(ROOT / "data" / "cordoba_boundary.geojson")
    sub_in = summary[summary["in_province"]]
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.2), dpi=200)
    panels = [
        ("ghi_diario_medio_kwh_m2", "GHI Diario Medio 2026\n(kWh/m²·día)", "YlOrRd"),
        (f"{use_prefix}ghi_kwh_m2", f"GHI Acumulada ({n_days} días)\n(kWh/m²)", "inferno"),
        ("yf_tracker_diario_medio_kwh_kwp", "Rendimiento Tracker 1-Eje\n(kWh/kWp·día)", "viridis"),
    ]
    for ax, (col, title, cmap) in zip(axes, panels):
        sc = ax.scatter(sub_in["lon"], sub_in["lat"], c=sub_in[col], s=1.6, cmap=cmap, marker="s", linewidths=0)
        prov_bnd.boundary.plot(ax=ax, color="#1f2937", linewidth=0.9)
        ax.set_title(title, fontsize=11, weight="bold")
        ax.set_xlabel("Longitud")
        ax.set_ylabel("Latitud")
        ax.set_aspect("equal")
        plt.colorbar(sc, ax=ax, shrink=0.78)

    fig.suptitle(
        f"Atlas Solar Córdoba — 2026 Disponible ({days_list[0]} a {days_list[-1]}, {n_days} días | GOES-19 κ₀/cosZ)",
        fontsize=13,
        weight="bold",
    )
    plt.tight_layout()
    fig_path = ROOT / "reportes" / "figures" / "atlas_2026_disponible_panel.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_path, dpi=200)
    plt.close(fig)

    prov_mask = summary["in_province"].to_numpy()
    meta = {
        "n_days": n_days,
        "first_day": days_list[0],
        "last_day": days_list[-1],
        "gap_filled_complete_days": bool(has_fill),
        "mean_coverage_pct": float(summary.loc[prov_mask, "coverage_pct"].mean()),
        "provincial_mean_ghi_observed_only_kwh_m2": float(summary.loc[prov_mask, "observed_ghi_kwh_m2"].mean()),
        "provincial_mean_ghi_acum_kwh_m2": float(summary.loc[prov_mask, f"{use_prefix}ghi_kwh_m2"].mean()),
        "provincial_mean_ghi_diario_kwh_m2": float(summary.loc[prov_mask, "ghi_diario_medio_kwh_m2"].mean()),
        "provincial_mean_dni_diario_kwh_m2": float(summary.loc[prov_mask, "dni_diario_medio_kwh_m2"].mean()),
        "provincial_mean_yf_fixed_diario": float(summary.loc[prov_mask, "yf_fixed_diario_medio_kwh_kwp"].mean()),
        "provincial_mean_yf_tracker_diario": float(summary.loc[prov_mask, "yf_tracker_diario_medio_kwh_kwp"].mean()),
        "figure": str(fig_path),
    }
    (out_dir / "summary_2026.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"✅ Mapa y resumen 2026 guardados en {out_dir}")
    print(json.dumps(meta, indent=2))


def _init_backfill_worker(grid_path: str):
    global _W_GRID, _W_SOLAR
    _W_GRID = pd.read_parquet(grid_path).sort_values("cell_id").reset_index(drop=True)
    _W_SOLAR = GridSolar(_W_GRID)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=IN_DIR_V2)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--model-dir", type=Path, default=CANDIDATE_DIR)
    parser.add_argument("--b0-file", type=Path, default=B0_FILE)
    parser.add_argument("--mode", default="blended", choices=("blended", "hard"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--save-hourly", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--only-aggregate", action="store_true")
    parser.add_argument("--backfill-daily", action="store_true")
    parser.add_argument("--force-backfill", action="store_true")
    args = parser.parse_args()

    grid_path = READY_DIR / "cordoba_grid_2km_regions.parquet"
    grid = pd.read_parquet(grid_path).sort_values("cell_id").reset_index(drop=True)
    daily_dir = args.out_dir / "daily"
    hourly_dir = args.out_dir / "hourly"
    daily_dir.mkdir(parents=True, exist_ok=True)
    if args.save_hourly:
        hourly_dir.mkdir(parents=True, exist_ok=True)

    if args.backfill_daily:
        daily_files = sorted(daily_dir.glob("daily_*.parquet"))
        tasks = [
            (str(f), str(hourly_dir / f"hourly_{f.stem.replace('daily_', '')}.parquet"), args.force_backfill)
            for f in daily_files
        ]
        t0 = time.time()
        with ProcessPoolExecutor(
            max_workers=min(args.workers, len(tasks)),
            initializer=_init_backfill_worker,
            initargs=(str(grid_path),),
        ) as ex:
            for idx, res in enumerate(ex.map(_backfill_day_worker, tasks), start=1):
                if res["status"] == "OK":
                    print(
                        f"[{idx:3d}/{len(tasks):3d}] {res['day']} | obs={res['obs_ghi_mean']:.2f} -> fill={res['fill_ghi_mean']:.2f} kWh/m² ({res['time_s']:.1f}s)",
                        flush=True,
                    )
                else:
                    print(f"[{idx:3d}/{len(tasks):3d}] {res['day']} | {res['status']}", flush=True)
        print(f"⏱️ Reconstrucción diaria completada en {(time.time() - t0)/60:.2f} min", flush=True)
    elif not args.only_aggregate:
        all_files = sorted(args.input_dir.glob("reflectancia_2026*.parquet"))
        files = []
        for f in all_files:
            prov_f = f.with_suffix(".provenance.json")
            if prov_f.exists():
                prov = json.loads(prov_f.read_text())
                scenes = prov.get("scenes", [])
                if scenes and scenes[0].get("radiometry") == "abi_Rad_mul_kappa0_div_cosZ_unclipped":
                    files.append(f)
                    continue
            print(f"⚠️ Omitiendo {f.name}: no corresponde a extracción radiométrica kappa0/cosZ.", flush=True)
        print(f"📂 Archivos 2026 verificados (kappa0/cosZ) en {args.input_dir}: {len(files)}", flush=True)
        if not files:
            raise RuntimeError(f"No se encontraron archivos 2026 en {args.input_dir}")
        model_path = args.model_dir / "models_regional_seasonal.pkl"
        tasks = [(str(f), str(daily_dir), str(hourly_dir), args.save_hourly, args.mode, args.overwrite) for f in files]
        t0 = time.time()
        with ProcessPoolExecutor(
            max_workers=min(args.workers, len(tasks)),
            initializer=_init_worker,
            initargs=(str(grid_path), str(model_path), str(args.b0_file)),
        ) as ex:
            for idx, res in enumerate(ex.map(_process_day, tasks), start=1):
                if res["status"] == "OK":
                    print(
                        f"[{idx:3d}/{len(tasks):3d}] {res['day']} | cov={res['cov_mean']:.1f}% | "
                        f"GHI_obs={res['obs_ghi_mean']:.2f} kWh/m² ({res['time_s']:.1f}s)",
                        flush=True,
                    )
                else:
                    print(f"[{idx:3d}/{len(tasks):3d}] {res['day']} | {res['status']}", flush=True)
        print(f"⏱️ Inferencia completada en {(time.time() - t0)/60:.2f} min", flush=True)

    aggregate_and_plot(daily_dir, args.out_dir, grid)


if __name__ == "__main__":
    main()
