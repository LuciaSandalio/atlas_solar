#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cálculo de Irradiancia Solar Horaria (GHI, DNI, DHI, Kt) a Grilla Nativa 2 km
=============================================================================
Convenio ATLAS II — Provincia de Córdoba (Componente Solar)
FCEFyN / UNC — OHMC

Cadena física canónica:
1. Ineichen Clearsky con turbidez Linke mensual y altimetría topográfica.
2. Modelo de brillo de cielo claro Tarpley B0 y contraste nuboso Fr.
3. Inferencia de Kt mediante HybridBDJPT_HGB (Opción C: mean(t, t+1)).
4. Descomposición radiativa Erbs et al. (1982) -> DNI, DHI.
5. Exportación en streaming Parquet (ZSTD) particionado por día.
"""

import sys
import os
import time
import argparse
from pathlib import Path
from multiprocessing import Pool, cpu_count
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pvlib
import joblib
import pyarrow as pa
import pyarrow.parquet as pq

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))
from models.bdjpt import BDJPTWrapper, HybridBDJPT_HGB

DATA_DIR = ROOT_DIR / "data"
PROCESSED_2KM_DIR = DATA_DIR / "processed_2km"
READY_DIR = DATA_DIR / "ready"
DEFAULT_OUT_DIR = READY_DIR / "ghi_horaria_2km"

# Variables globales para workers multiproceso
g_alt = None
g_pres = None
g_linke = None
g_mod_C = None
g_n_cells = None
g_grid_cells = None
g_in_prov = None


def init_worker():
    global g_alt, g_pres, g_linke, g_mod_C, g_n_cells, g_grid_cells, g_in_prov
    g_alt = np.load(READY_DIR / "altitude_grid_2km.npy")
    g_pres = np.load(READY_DIR / "pressure_grid_2km.npy")
    g_linke = np.load(READY_DIR / "linke_turbidity_grid_2km.npy")
    g_mod_C = joblib.load(READY_DIR / "b0_model" / "model_hybrid_bdjpt_hgb_optionC.pkl")
    g_n_cells = len(g_alt)
    
    grid = pd.read_parquet(READY_DIR / "cordoba_grid_2km_regions.parquet")
    g_grid_cells = grid['cell_id'].values.astype(np.int32)
    g_in_prov = grid['in_province'].values.astype(bool)


def process_day(args_tuple):
    fpath, out_dir = args_tuple
    global g_alt, g_pres, g_linke, g_mod_C, g_n_cells, g_grid_cells, g_in_prov
    
    fpath = Path(fpath)
    fname = fpath.name
    day_str = fname.replace("reflectancia_", "").replace(".parquet", "")
    out_file = Path(out_dir) / f"ghi_horaria_{day_str}.parquet"
    
    if out_file.exists():
        return {"day": day_str, "status": "ALREADY_EXISTS", "rows": 0, "size_mb": out_file.stat().st_size / 1e6}
        
    t0 = time.time()
    try:
        df_day = pd.read_parquet(fpath)
    except Exception as e:
        return {"day": day_str, "status": f"ERROR_READING: {e}", "rows": 0, "size_mb": 0}
        
    if df_day.empty:
        return {"day": day_str, "status": "EMPTY_INPUT", "rows": 0, "size_mb": 0}
        
    df_day['hour'] = df_day['timestamp'].dt.hour
    agg = df_day.groupby(['cell_id', 'hour'])[['reflectance', 'zenith_deg', 'azimuth_deg']].mean().reset_index()
    hours = sorted(agg['hour'].unique())
    if len(hours) == 0:
        return {"day": day_str, "status": "NO_HOURS", "rows": 0, "size_mb": 0}
        
    hour_dict = {}
    for h in hours:
        sub = agg[agg['hour'] == h].sort_values('cell_id')
        hour_dict[h] = {
            'ref': sub['reflectance'].values.astype(np.float64),
            'zen': sub['zenith_deg'].values.astype(np.float64),
            'az': sub['azimuth_deg'].values.astype(np.float64)
        }
        
    dt_day = pd.to_datetime(day_str)
    doy = int(dt_day.dayofyear)
    month_idx = int(dt_day.month) - 1
    
    A, B, C, D = 0.2289, -0.0156, -0.0096, 0.0853
    dni_extra = pvlib.irradiance.get_extra_radiation(doy)
    lt = g_linke[:, month_idx]
    
    records = []
    
    for i, h in enumerate(hours):
        h_data = hour_dict[h]
        if i < len(hours) - 1 and hours[i+1] == h + 1:
            ref_c = 0.5 * (h_data['ref'] + hour_dict[h+1]['ref'])
        else:
            ref_c = h_data['ref']
            
        zen_true = h_data['zen']
        az = h_data['az']
        
        if np.all(zen_true >= 85.0):
            continue
            
        elev = 90.0 - zen_true
        press_mbar = g_pres / 100.0
        delta_e = (press_mbar / 1010.0) * (283.0 / 285.0) * 1.02 / (
            60.0 * np.tan(np.radians(np.maximum(elev, 0.1) + 10.3 / (np.maximum(elev, 0.1) + 5.11)))
        )
        app_zen = np.clip(zen_true - delta_e, 0.0, 90.0)
        
        # Clearsky Ineichen
        am_rel = pvlib.atmosphere.get_relative_airmass(app_zen)
        am_abs = pvlib.atmosphere.get_absolute_airmass(am_rel, g_pres)
        cs = pvlib.clearsky.ineichen(app_zen, am_abs, lt, altitude=g_alt, dni_extra=dni_extra)
        ghi_cs = np.maximum(np.asarray(cs['ghi']), 0.0)
        
        # Tarpley B0 y Contraste Fr
        z_rad = np.radians(zen_true)
        cosZ = np.cos(z_rad)
        sinZ = np.sin(z_rad)
        cosGamma = np.cos(np.radians(az))
        b0 = np.clip(A + B*cosZ + C*sinZ*cosGamma + D*sinZ*(cosGamma**2), 0.01, None)
        fr = np.maximum(ref_c**2 - b0**2, 0.0)
        
        # Inferencia de Kt con HybridBDJPT_HGB (Opción C)
        X = np.column_stack([ref_c, b0, fr, cosZ, np.full(g_n_cells, doy, dtype=np.float64)])
        kt = g_mod_C.predict(X, ghi_cs)
        kt = np.clip(kt, 0.0, 1.15)
        ghi = np.maximum(kt * ghi_cs, 0.0)
        
        # Descomposición Erbs
        t_stamp = pd.Timestamp(f'{day_str[:4]}-{day_str[4:6]}-{day_str[6:8]} {h:02d}:00:00+00:00')
        erbs_res = pvlib.irradiance.erbs(ghi, zen_true, pd.DatetimeIndex([t_stamp] * g_n_cells))
        dni = np.nan_to_num(np.maximum(np.asarray(erbs_res['dni']), 0.0), nan=0.0)
        dhi = np.nan_to_num(np.maximum(np.asarray(erbs_res['dhi']), 0.0), nan=0.0)
        
        # Filtrar solo celdas con radiación significativa o sol sobre el horizonte
        df_hour = pd.DataFrame({
            "cell_id": g_grid_cells,
            "timestamp": t_stamp,
            "hour_utc": np.int8(h),
            "hour_local": np.int8((h - 3) % 24),  # UTC-3 Córdoba
            "zenith_deg": zen_true.astype(np.float32),
            "ghi_cs": ghi_cs.astype(np.float32),
            "kt": kt.astype(np.float32),
            "ghi": ghi.astype(np.float32),
            "dni": dni.astype(np.float32),
            "dhi": dhi.astype(np.float32),
        })
        records.append(df_hour)
        
    if not records:
        return {"day": day_str, "status": "NO_VALID_HOURS", "rows": 0, "size_mb": 0}
        
    df_result = pd.concat(records, ignore_index=True)
    
    # Escribir Parquet comprimido con ZSTD
    tmp_out = out_file.with_suffix(".parquet.tmp")
    df_result.to_parquet(tmp_out, index=False, compression="zstd")
    tmp_out.rename(out_file)
    
    elapsed = time.time() - t0
    size_mb = out_file.stat().st_size / 1e6
    return {
        "day": day_str,
        "status": "OK",
        "rows": len(df_result),
        "hours": len(records),
        "size_mb": size_mb,
        "time_s": elapsed
    }


def main():
    parser = argparse.ArgumentParser(description="Cálculo de Irradiancia Horaria 2 km")
    parser.add_argument("--start", type=str, default="20261001", help="Fecha inicio YYYYMMDD")
    parser.add_argument("--end", type=str, default="20261028", help="Fecha fin YYYYMMDD")
    parser.add_argument("--days", type=str, help="Lista de días separados por coma")
    parser.add_argument("--workers", type=int, default=8, help="Número de workers en paralelo")
    parser.add_argument("--outdir", type=str, default=str(DEFAULT_OUT_DIR), help="Directorio destino")
    args = parser.parse_args()
    
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    if args.days:
        day_list = [d.strip() for d in args.days.split(",") if d.strip()]
    else:
        start_dt = pd.to_datetime(args.start)
        end_dt = pd.to_datetime(args.end)
        cur = start_dt
        day_list = []
        while cur <= end_dt:
            day_list.append(cur.strftime("%Y%m%d"))
            cur += pd.Timedelta(days=1)
            
    # Verificar archivos de reflectancia disponibles
    tasks = []
    for d in day_list:
        fpath = PROCESSED_2KM_DIR / f"reflectancia_{d}.parquet"
        if fpath.exists():
            tasks.append((fpath, out_dir))
            
    print("=" * 80)
    print("☀️ CÁLCULO DE GHI, DNI, DHI Y KT HORARIA A 2 KM (ATLAS SOLAR CÓRDOBA)")
    print(f"   • Días solicitados: {len(day_list)} ({day_list[0]} -> {day_list[-1]})")
    print(f"   • Días con reflectancia lista: {len(tasks)}")
    print(f"   • Directorio destino: {out_dir}")
    print(f"   • Workers concurrentes: {args.workers}")
    print("=" * 80)
    
    if not tasks:
        print("❌ No se encontraron archivos de reflectancia para los días solicitados.")
        return 1
        
    t_start = time.time()
    init_worker()
    
    with Pool(processes=min(args.workers, len(tasks)), initializer=init_worker) as pool:
        for res in pool.imap_unordered(process_day, tasks):
            if res["status"] == "OK":
                print(f"✓ {res['day']} | OK: {res['hours']} horas ({res['rows']:,} registros) | {res['size_mb']:.1f} MB en {res['time_s']:.1f}s")
            elif res["status"] == "ALREADY_EXISTS":
                print(f"• {res['day']} | Ya existe ({res['size_mb']:.1f} MB)")
            else:
                print(f"⚠️ {res['day']} | {res['status']}")
                
    total_time = time.time() - t_start
    print("=" * 80)
    print(f"🎉 Procesamiento finalizado en {total_time:.1f} segundos ({total_time/60:.2f} min).")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(main())

