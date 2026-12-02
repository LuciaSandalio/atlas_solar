#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Descarga, Control de Calidad (QC), Simulación REST2/Solis (ERA5 2026 + Climatología CAMS)
y Calibración Virtual 2026 para las 166 Estaciones Davis Aprobadas.

Uso modular:
  python3 scripts/calibrate_davis_2026.py --step all
  (o pasos individuales: --step download|qc_rest2|calibrate)
"""

import argparse
import glob
import json
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cdsapi
import numpy as np
import pandas as pd
import pvlib
import xarray as xr
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import download_bhdm_series as bhdm
from scripts import get_atm_data as atm_dl

META_FILE = ROOT / "data/raw/aws/resumen_estaciones_sol_todas.csv"
BHDM_2026_DIR = ROOT / "data/raw/aws/bhdm_2026"
ATM_DIR = ROOT / "data/raw/atm"
STATIONS_OUT_DIR = ROOT / "data/processed/stations"
RESULTS_DIR = ROOT / "results"

QC_2026_OUT = STATIONS_OUT_DIR / "davis_qc_hourly_2026.parquet"
REST2_2026_OUT = STATIONS_OUT_DIR / "davis_qc_with_rest2_2026.parquet"
PARAMS_2026_OUT = STATIONS_OUT_DIR / "davis_calibration_params_2026.json"
CALIBRATED_2026_OUT = STATIONS_OUT_DIR / "davis_calibrated_hourly_2026.parquet"
SUMMARY_2026_CSV = RESULTS_DIR / "davis_2026_calibration_summary.csv"

I_SC = 1361.0
DEFAULT_AOD_550 = 0.08
ALPHA = 1.3
HOURLY_MIDPOINT_OFFSET = pd.Timedelta(minutes=25)  # centro de muestras 10-min [HH:00..HH:50]


def load_approved_stations() -> pd.DataFrame:
    meta = pd.read_csv(META_FILE)
    meta["queda_num"] = meta["queda"].astype(str).str.replace(",", ".").astype(float)
    meta["lat"] = meta["lat"].astype(str).str.replace(",", ".").astype(float)
    meta["lon"] = meta["lon"].astype(str).str.replace(",", ".").astype(float)
    approved = meta[meta["queda_num"].isin([1.0, 0.5, 0.7, 0.2])].dropna(subset=["station_id", "lat", "lon"]).copy()
    approved["station_id"] = approved["station_id"].astype(int)
    return approved.drop_duplicates(subset=["estacion"]).reset_index(drop=True)


def step_download_bhdm_2026(approved: pd.DataFrame, start: str, end: str, overwrite: bool = False):
    print("=" * 80)
    print(f"📥 PASO 1: DESCARGA BHDM 2026 ({start} -> {end}) PARA {len(approved)} ESTACIONES")
    print("=" * 80)
    BHDM_2026_DIR.mkdir(parents=True, exist_ok=True)
    session = bhdm.crear_sesion()

    variables = bhdm.buscar_variables(session, variable_name="Radiación Solar", exact_only=True)
    # Quedarnos estrictamente con Radiación Solar (tipo_variable_id == 7 o nombre exacto)
    var_by_station = {}
    for v in variables:
        if str(v.get("nombre", "")).strip().lower() == "radiación solar":
            sid = v.get("station_id")
            if sid is not None:
                var_by_station[int(sid)] = v

    all_stations = {int(s["station_id"]): s for s in bhdm.listar_todas_las_estaciones(session) if s.get("station_id") is not None}

    ok, skipped, empty, errors = 0, 0, 0, []
    for idx, row in approved.iterrows():
        sid = int(row["station_id"])
        est_name = row["estacion"]
        out_path = BHDM_2026_DIR / f"{est_name}_solar_radiation_2026.parquet"
        if out_path.exists() and not overwrite:
            skipped += 1
            continue

        var_def = var_by_station.get(sid)
        if var_def is None:
            errors.append({"estacion": est_name, "station_id": sid, "error": "Sin variable Radiación Solar activa"})
            continue

        station_obj = all_stations.get(sid, {"station_id": sid, "nombre": est_name})
        try:
            regs = bhdm.descargar_mediciones(
                session, sid, var_def["variable_id"], start, end, chunk_months=2, page_limit=5000
            )
            df = bhdm.dataframe_variable(regs, station_obj, var_def, "solar_radiation")
            if df.empty:
                empty += 1
                continue
            df.to_parquet(out_path, index=False)
            ok += 1
            if (idx + 1) % 10 == 0 or ok <= 3:
                print(f"  [{idx+1}/{len(approved)}] {est_name}: {len(df):,} obs 10-min guardadas", flush=True)
        except Exception as exc:
            errors.append({"estacion": est_name, "station_id": sid, "error": str(exc)})
            print(f"  ❌ [{idx+1}/{len(approved)}] {est_name}: {exc}", flush=True)

    print(f"✅ Descarga BHDM 2026 completada: {ok} nuevas | {skipped} ya existentes | {empty} sin datos | {len(errors)} errores")
    if errors:
        (BHDM_2026_DIR / "errores_2026.json").write_text(json.dumps(errors, indent=2, ensure_ascii=False))


def step_qc_and_rest2_2026(approved: pd.DataFrame, start_ym: str, end_ym: str):
    print("=" * 80)
    print("🧪 PASO 2: AGREGACIÓN HORARIA, QC FÍSICO Y DESCARGA/INTERPOLACIÓN ERA5+CAMS 2026")
    print("=" * 80)

    coord_map = approved.set_index("estacion")[["station_id", "lat", "lon", "altitude_m"]].to_dict("index")
    raw_files = sorted(BHDM_2026_DIR.glob("*_solar_radiation_2026.parquet"))
    print(f"📂 Archivos 10-min 2026 encontrados: {len(raw_files)}")

    hourly_parts = []
    utc_audit = []
    for fpath in raw_files:
        est = fpath.name.replace("_solar_radiation_2026.parquet", "")
        if est not in coord_map:
            continue
        meta = coord_map[est]
        df_raw = pd.read_parquet(fpath)
        if df_raw.empty:
            continue

        df_raw["tiempo_utc"] = pd.to_datetime(df_raw["tiempo_utc"], utc=True)
        df_raw["solar_radiation"] = pd.to_numeric(df_raw["solar_radiation"], errors="coerce")
        df_raw = df_raw.dropna(subset=["tiempo_utc", "solar_radiation"]).sort_values("tiempo_utc")
        if df_raw.empty:
            continue

        # Agregación horaria canónica floor('1h') equivalente a resample('1h')
        df_h = df_raw.set_index("tiempo_utc")["solar_radiation"].resample("1h").agg(
            solar_radiation="mean", n_10min_observations="count"
        )
        df_h = df_h.dropna(subset=["solar_radiation"])
        df_h = df_h[df_h.index.year == 2026].copy()
        if df_h.empty:
            continue

        t_eval = df_h.index + HOURLY_MIDPOINT_OFFSET
        solpos = pvlib.solarposition.get_solarposition(t_eval, meta["lat"], meta["lon"])
        zenith = pd.Series(solpos["zenith"].to_numpy(), index=df_h.index)
        cos_z = np.cos(np.radians(zenith))

        # Filtro mensual de sensor invertido/corrupto (fuga nocturna extrema o noche >= día)
        night_mask = zenith > 95.0
        bad_months = set()
        if night_mask.any():
            tmp_n = pd.DataFrame({
                "solar": df_h["solar_radiation"],
                "night": night_mask,
                "day": zenith < 85.0,
                "ym": df_h.index.strftime("%Y%m"),
            })
            for ym_n, grp_n in tmp_n.groupby("ym"):
                n_pts = grp_n.loc[grp_n["night"], "solar"]
                d_pts = grp_n.loc[grp_n["day"], "solar"]
                if len(n_pts) >= 10 and len(d_pts) >= 10:
                    n_med = float(n_pts.median())
                    d_mean = float(d_pts.mean())
                    if n_med > 80.0 or n_med > 0.5 * max(d_mean, 1.0):
                        bad_months.add(ym_n)

        mask_day = zenith < 85.0
        if bad_months:
            mask_day &= ~pd.Series(df_h.index.strftime("%Y%m"), index=df_h.index).isin(bad_months)
        limit_upper = 1.2 * I_SC * np.power(np.maximum(cos_z, 0.0), 1.2) + 50.0
        mask_upper = df_h["solar_radiation"] <= limit_upper
        mask_lower = df_h["solar_radiation"] >= 0.0

        consec_counts = df_h.groupby((df_h["solar_radiation"] != df_h["solar_radiation"].shift()).cumsum())["solar_radiation"].transform("size")
        mask_stuck_general = consec_counts >= 24

        df_diurn_nz = df_h[mask_day & (df_h["solar_radiation"] > 5.0)]
        if len(df_diurn_nz) > 0:
            consec_diurn = df_diurn_nz.groupby((df_diurn_nz["solar_radiation"] != df_diurn_nz["solar_radiation"].shift()).cumsum())["solar_radiation"].transform("size")
            mask_stuck_diurn = df_h.index.isin(df_diurn_nz[consec_diurn >= 4].index)
        else:
            mask_stuck_diurn = False

        df_daytime = df_h[mask_day].copy()
        if len(df_daytime) > 0:
            daily_max = df_daytime.groupby(df_daytime.index.date)["solar_radiation"].transform("max")
            mask_dead = df_h.index.isin(df_daytime[daily_max < 30.0].index)
        else:
            mask_dead = False

        df_qc = df_h[mask_day & mask_upper & mask_lower & ~(mask_stuck_general | mask_stuck_diurn | mask_dead)].copy()
        if df_qc.empty:
            continue

        # Verificar huso horario UTC (pico solar esperado 14-17 UTC en Córdoba)
        peak_h = int(df_qc.groupby(df_qc.index.hour)["solar_radiation"].mean().idxmax())
        utc_audit.append({"estacion": est, "peak_hour_utc": peak_h, "n_valid_hours": len(df_qc)})
        if not (14 <= peak_h <= 17):
            print(f"  ⚠️ Posible desfase horario en {est}: peak_hour_utc={peak_h} (se omite de calibración)")
            continue

        df_qc["estacion"] = est
        df_qc["station_id"] = meta["station_id"]
        df_qc["latitude"] = meta["lat"]
        df_qc["longitude"] = meta["lon"]
        hourly_parts.append(df_qc)

    if not hourly_parts:
        raise RuntimeError("No se obtuvieron horas válidas tras el QC de 2026.")

    df_all_qc = pd.concat(hourly_parts).sort_index()
    STATIONS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_all_qc.to_parquet(QC_2026_OUT, index=True)
    print(f"💾 QC 2026 guardado: {QC_2026_OUT} ({len(df_all_qc):,} horas válidas en {df_all_qc['estacion'].nunique()} estaciones)")

    # Descargar ERA5 2026 faltante desde CDS (en paralelo moderado)
    months = sorted(df_all_qc.index.strftime("%Y%m").unique())
    months = [m for m in months if start_ym <= m <= end_ym]
    ATM_DIR.mkdir(parents=True, exist_ok=True)
    missing_months = [m for m in months if not (ATM_DIR / f"era5_atm_{m}.nc").exists()]
    if missing_months:
        def _dl_era5(ym):
            c_local = cdsapi.Client()
            fpath = ATM_DIR / f"era5_atm_{ym}.nc"
            tmp_fpath = ATM_DIR / f"era5_atm_{ym}.nc.tmp"
            yr, mo = int(ym[:4]), int(ym[4:6])
            print(f"  ⬇️ Descargando ERA5 {yr}-{mo:02d} -> {fpath.name}", flush=True)
            try:
                atm_dl.get_era5_month(c_local, yr, mo, atm_dl.AREA, str(tmp_fpath))
                tmp_fpath.rename(fpath)
            except Exception as exc:
                if tmp_fpath.exists():
                    tmp_fpath.unlink()
                print(f"  ⚠️ Aviso ERA5 {yr}-{mo:02d}: {exc}", flush=True)

        with ThreadPoolExecutor(max_workers=3) as ex:
            list(ex.map(_dl_era5, missing_months))

    # Construir climatología mensual CAMS AOD550 (2020-2025) como fallback físico cuando no existe 2026
    cams_clim = {}
    for m_idx in range(1, 13):
        c_files = sorted(ATM_DIR.glob(f"cams_aod_20*{m_idx:02d}.nc"))
        if c_files:
            arrays = []
            lats_c, lons_c = None, None
            for cf in c_files:
                with xr.open_dataset(cf, engine="h5netcdf") as ds_c:
                    v = [k for k in ["total_aerosol_optical_depth_550nm", "aod550", "omaod550"] if k in ds_c.variables][0]
                    arrays.append(ds_c[v].mean(dim="valid_time" if "valid_time" in ds_c.dims else "time").values)
                    lats_c, lons_c = ds_c.latitude.values, ds_c.longitude.values
            cams_clim[m_idx] = RegularGridInterpolator((lats_c, lons_c), np.mean(arrays, axis=0), bounds_error=False, fill_value=DEFAULT_AOD_550)

    df_all_qc["year_month"] = df_all_qc.index.strftime("%Y%m")
    rest2_parts = []
    for ym in months:
        atm_file = ATM_DIR / f"era5_atm_{ym}.nc"
        if not atm_file.exists():
            print(f"  ⚠️ Falta {atm_file}, omitiendo mes {ym}")
            continue
        with xr.open_dataset(atm_file, engine="h5netcdf") as ds_e:
            t_coord = "valid_time" if "valid_time" in ds_e.coords else "time"
            times_e = ds_e[t_coord].values.astype("float64")
            lats_e = ds_e.latitude.values
            lons_e = ds_e.longitude.values
            interp_sp = RegularGridInterpolator((times_e, lats_e, lons_e), ds_e["sp"].values, bounds_error=False, fill_value=None)
            interp_tcwv = RegularGridInterpolator((times_e, lats_e, lons_e), ds_e["tcwv"].values, bounds_error=False, fill_value=None)

        df_m = df_all_qc[df_all_qc["year_month"] == ym].copy()
        # No extrapolar ERA5 más allá de la última hora disponible (ej. lag de ~5 días en mes en curso)
        t_min_e = pd.to_datetime(times_e.min(), utc=True)
        t_max_e = pd.to_datetime(times_e.max(), utc=True)
        df_m = df_m[(df_m.index >= t_min_e) & (df_m.index <= t_max_e)].copy()
        if df_m.empty:
            continue
        t_mid = df_m.index + HOURLY_MIDPOINT_OFFSET
        pts = np.column_stack((
            np.clip(t_mid.asi8.astype("float64"), times_e.min(), times_e.max()),
            df_m["latitude"].values,
            df_m["longitude"].values,
        ))
        pressure_pa = interp_sp(pts)
        pwv_cm = interp_tcwv(pts) / 10.0

        m_num = int(ym[4:6])
        if m_num in cams_clim:
            aod550 = np.nan_to_num(cams_clim[m_num](pts[:, 1:3]), nan=DEFAULT_AOD_550)
        else:
            aod550 = np.full(len(df_m), DEFAULT_AOD_550)
        aod700 = aod550 * (550.0 / 700.0) ** ALPHA

        solpos = pvlib.solarposition.get_solarposition(t_mid, df_m["latitude"].values, df_m["longitude"].values)
        zen = solpos["zenith"].values
        elev = 90.0 - zen
        cs = pvlib.clearsky.simplified_solis(
            apparent_elevation=elev, precipitable_water=pwv_cm, pressure=pressure_pa, aod700=aod700
        )
        df_m["ghi_cs"] = np.asarray(cs["ghi"])
        df_m["dni_cs"] = np.asarray(cs["dni"])
        df_m["dhi_cs"] = np.asarray(cs["dhi"])
        df_m["zenith"] = zen
        df_m["cosZ"] = np.cos(np.radians(zen))
        rest2_parts.append(df_m.drop(columns=["year_month"]))
        print(f"  ✓ Mes {ym}: {len(df_m):,} registros Solis/REST2 calculados", flush=True)

    df_rest2 = pd.concat(rest2_parts).sort_index()
    df_rest2.to_parquet(REST2_2026_OUT, index=True)
    print(f"💾 Dataset con REST2 2026 guardado: {REST2_2026_OUT}")
    return pd.DataFrame(utc_audit)


def poly_fit_k(cosZ, c0, c1, c2):
    return c0 + c1 * cosZ + c2 * (cosZ ** 2)


def step_calibrate_2026(utc_audit: pd.DataFrame | None = None):
    print("=" * 80)
    print("⚡ PASO 3: AJUSTE DE FACTORES DE CALIBRACIÓN 2026 K(cosZ) Y QC TRIMESTRAL")
    print("=" * 80)

    df = pd.read_parquet(REST2_2026_OUT).sort_index()
    params_out = {}
    calibrated_dfs = []
    summary_rows = []
    peak_map = utc_audit.set_index("estacion")["peak_hour_utc"].to_dict() if utc_audit is not None and not utc_audit.empty else {}

    for est, df_est in df.groupby("estacion"):
        df_est = df_est.copy()
        df_est["k_raw"] = df_est["solar_radiation"] / df_est["ghi_cs"]
        mask_basic = (
            (df_est["ghi_cs"] > 100.0)
            & (df_est["zenith"] < 75.0)
            & (df_est["k_raw"] >= 0.5)
            & (df_est["k_raw"] <= 1.5)
        )
        rolling_std = df_est["k_raw"].rolling("3h", min_periods=3).std()
        df_clear = df_est[mask_basic & (rolling_std <= 0.05)].copy()

        if len(df_clear) >= 30:
            df_clear["K_target"] = df_clear["ghi_cs"] / df_clear["solar_radiation"]
            q1, q3 = df_clear["K_target"].quantile(0.25), df_clear["K_target"].quantile(0.75)
            iqr = q3 - q1
            df_clear = df_clear[(df_clear["K_target"] >= q1 - 1.5 * iqr) & (df_clear["K_target"] <= q3 + 1.5 * iqr)].copy()

        c_vals = [1.0, 0.0, 0.0]
        status = "default_insufficient_clear"
        if len(df_clear) >= 10:
            try:
                popt, _ = curve_fit(
                    poly_fit_k,
                    df_clear["cosZ"].values,
                    df_clear["K_target"].values,
                    p0=[1.0, 0.0, 0.0],
                    bounds=([0.6, -1.5, -1.5], [1.8, 1.5, 1.5]),
                )
                if 0.6 <= poly_fit_k(0.5, *popt) <= 1.8:
                    c_vals = [float(x) for x in popt]
                    status = "calibrated_2026"
            except Exception:
                pass

        df_est["ghi_original"] = df_est["solar_radiation"]
        k_factors = np.clip(poly_fit_k(df_est["cosZ"].values, *c_vals), 0.6, 1.8)
        df_est["solar_radiation"] = df_est["solar_radiation"] * k_factors
        df_est["calibration_factor"] = k_factors

        # QC Trimestral (±25% de P99.9 clear-sky)
        rejected_q = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df_est["quarter"] = df_est.index.tz_convert("America/Argentina/Cordoba").to_period("Q")
        for q, df_q in df_est.groupby("quarter"):
            act_cal = df_q.loc[df_q["solar_radiation"] > 50, "solar_radiation"]
            act_cs = df_q.loc[df_q["ghi_cs"] > 50, "ghi_cs"]
            if len(act_cal) > 50 and len(act_cs) > 50:
                p99_cal, p99_cs = np.percentile(act_cal, 99.9), np.percentile(act_cs, 99.9)
                if p99_cal > p99_cs * 1.25 or p99_cal < p99_cs * 0.75:
                    df_est.loc[df_q.index, "solar_radiation"] = np.nan
                    rejected_q.append(str(q))
        df_est = df_est.drop(columns=["quarter"])

        params_out[est] = {
            "c0": c_vals[0],
            "c1": c_vals[1],
            "c2": c_vals[2],
            "n_clear_points": int(len(df_clear)),
            "status": status,
            "rejected_quarters": rejected_q,
        }
        summary_rows.append({
            "estacion": est,
            "status": status,
            "n_hours_total": int(len(df_est)),
            "n_hours_valid_post_qc": int(df_est["solar_radiation"].notna().sum()),
            "n_clear_points": int(len(df_clear)),
            "c0": c_vals[0],
            "c1": c_vals[1],
            "c2": c_vals[2],
            "factor_cosZ_08": float(np.clip(poly_fit_k(0.8, *c_vals), 0.6, 1.8)),
            "peak_hour_utc": peak_map.get(est),
            "rejected_quarters": ",".join(rejected_q),
        })
        calibrated_dfs.append(df_est)

    PARAMS_2026_OUT.write_text(json.dumps(params_out, indent=2) + "\n")
    df_final = pd.concat(calibrated_dfs).sort_index()
    df_final.to_parquet(CALIBRATED_2026_OUT, index=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(SUMMARY_2026_CSV, index=False)

    n_cal = sum(1 for r in summary_rows if r["status"] == "calibrated_2026")
    print(f"✅ Calibración 2026 finalizada: {n_cal}/{len(summary_rows)} estaciones calibradas con cielo claro.")
    print(f"   • Parámetros : {PARAMS_2026_OUT}")
    print(f"   • Parquet    : {CALIBRATED_2026_OUT} ({len(df_final):,} registros)")
    print(f"   • Resumen CSV: {SUMMARY_2026_CSV}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", default="all", choices=("all", "download", "qc_rest2", "calibrate"))
    parser.add_argument("--start", default="2026-01-01T00:00:00Z")
    parser.add_argument("--end", default="2026-11-26T00:00:00Z")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    approved = load_approved_stations()
    utc_audit = None
    if args.step in ("all", "download"):
        step_download_bhdm_2026(approved, args.start, args.end, overwrite=args.overwrite)
    if args.step in ("all", "qc_rest2"):
        start_ym = pd.to_datetime(args.start).strftime("%Y%m")
        end_ym = pd.to_datetime(args.end).strftime("%Y%m")
        utc_audit = step_qc_and_rest2_2026(approved, start_ym, end_ym)
    if args.step in ("all", "calibrate"):
        step_calibrate_2026(utc_audit)


if __name__ == "__main__":
    main()
