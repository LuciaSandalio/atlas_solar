#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Exporta datos horarios calibrados y resúmenes diarios (MJ/m²·día, kWh/m²·día)
para calcular evapotranspiración (ET0) en estaciones Davis aprobadas 2026 cercanas
a un punto de interés (por defecto: -31.004837, -62.822419, radio <= 50 km).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
CALIBRATED_2026 = ROOT_DIR / "data/processed/stations/davis_calibrated_hourly_2026.parquet"
META_FILE = ROOT_DIR / "data/raw/aws/resumen_estaciones_sol_todas.csv"
BHDM_CATALOG = ROOT_DIR / "data/raw/aws/estaciones_lat_lon_bhdm.parquet"
RESULTS_DIR = ROOT_DIR / "results"


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(a))


def make_sheet_name(estacion: str, dist_km: float, used: set[str]) -> str:
    parts = estacion.split("_")
    sid = parts[0]
    words = []
    for p in parts[1:]:
        if "bioagro" in p.lower() or p.lower() == "aprhi":
            continue
        words.append(p.capitalize())
    label = f"{sid}_{'_'.join(words[:3])}_{dist_km:.1f}km"[:31]
    while label in used:
        label = (label[:28] + "_2")[:31]
    used.add(label)
    return label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lat", type=float, default=-31.004837021757446)
    parser.add_argument("--lon", type=float, default=-62.822418784911775)
    parser.add_argument("--radius-km", type=float, default=50.0)
    args = parser.parse_args()

    df = pd.read_parquet(CALIBRATED_2026).reset_index()
    df["timestamp_utc"] = pd.to_datetime(df["tiempo_utc"], utc=True)

    meta = pd.read_csv(META_FILE)
    meta["lat_f"] = pd.to_numeric(meta["lat"].astype(str).str.replace(",", "."), errors="coerce")
    meta["lon_f"] = pd.to_numeric(meta["lon"].astype(str).str.replace(",", "."), errors="coerce")
    alt_map = {}
    if BHDM_CATALOG.exists():
        cat = pd.read_parquet(BHDM_CATALOG)
        alt_col = "altitud_m" if "altitud_m" in cat.columns else ("altitude_m" if "altitude_m" in cat.columns else None)
        if "station_id" in cat.columns and alt_col:
            alt_map = cat.dropna(subset=["station_id"]).set_index("station_id")[alt_col].to_dict()

    stns = (
        df[df["solar_radiation"].notna()]
        .groupby(["estacion", "station_id"], as_index=False)
        .agg(lat=("latitude", "first"), lon=("longitude", "first"))
    )
    stns["dist_km"] = haversine_km(args.lat, args.lon, stns["lat"].to_numpy(), stns["lon"].to_numpy())
    stns["altitude_m"] = stns["station_id"].map(alt_map).fillna(np.nan)
    near = stns[stns["dist_km"] <= args.radius_km].sort_values("dist_km").copy()
    if near.empty:
        raise RuntimeError(f"Sin estaciones válidas en radio <= {args.radius_km} km")

    df_near = df[df["solar_radiation"].notna()].merge(
        near[["estacion", "dist_km", "altitude_m"]], on="estacion", how="inner"
    ).sort_values(["dist_km", "timestamp_utc"])

    ts_cba = df_near["timestamp_utc"].dt.tz_convert("America/Argentina/Cordoba")
    hourly_out = pd.DataFrame({
        "estacion": df_near["estacion"],
        "station_id": df_near["station_id"].astype(int),
        "dist_km": df_near["dist_km"].round(2),
        "lat": df_near["latitude"].round(6),
        "lon": df_near["longitude"].round(6),
        "altitude_m": df_near["altitude_m"].round(0).astype("Int64"),
        "timestamp_utc": df_near["timestamp_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "fecha_hora_cba": ts_cba.dt.strftime("%Y-%m-%d %H:%M:%S"),
        "fecha_cba": ts_cba.dt.strftime("%Y-%m-%d"),
        "ghi_calibrada_Wm2": df_near["solar_radiation"].round(3),
        "ghi_calibrada_MJ_m2_h": (df_near["solar_radiation"] * 0.0036).round(5),
        "ghi_original_Wm2": df_near["ghi_original"].round(3),
        "ghi_cielo_claro_rest2_Wm2": df_near["ghi_cs"].round(3),
        "factor_calibracion": df_near["calibration_factor"].round(4),
        "zenith_deg": df_near["zenith"].round(3),
        "cosZ": df_near["cosZ"].round(5),
    })

    daily_out = (
        hourly_out.groupby(["estacion", "station_id", "dist_km", "lat", "lon", "altitude_m", "fecha_cba"], dropna=False)
        .agg(
            rs_MJ_m2_dia=("ghi_calibrada_MJ_m2_h", "sum"),
            rs_cielo_claro_MJ_m2_dia=("ghi_cielo_claro_rest2_Wm2", lambda s: float((s * 0.0036).sum())),
            ghi_media_diurna_Wm2=("ghi_calibrada_Wm2", "mean"),
            ghi_max_Wm2=("ghi_calibrada_Wm2", "max"),
            horas_diurnas_validas=("ghi_calibrada_Wm2", "count"),
        )
        .reset_index()
        .sort_values(["dist_km", "fecha_cba"])
    )
    daily_out["rs_kWh_m2_dia"] = (daily_out["rs_MJ_m2_dia"] / 3.6).round(3)
    for c in ["rs_MJ_m2_dia", "rs_cielo_claro_MJ_m2_dia"]:
        daily_out[c] = daily_out[c].round(3)
    for c in ["ghi_media_diurna_Wm2", "ghi_max_Wm2"]:
        daily_out[c] = daily_out[c].round(2)
    daily_out = daily_out[
        ["estacion", "station_id", "dist_km", "lat", "lon", "altitude_m", "fecha_cba",
         "rs_MJ_m2_dia", "rs_kWh_m2_dia", "rs_cielo_claro_MJ_m2_dia",
         "ghi_media_diurna_Wm2", "ghi_max_Wm2", "horas_diurnas_validas"]
    ]

    summary = (
        daily_out.groupby(["estacion", "station_id", "dist_km", "lat", "lon", "altitude_m"], dropna=False)
        .agg(
            dias_validos=("fecha_cba", "nunique"),
            primera_fecha=("fecha_cba", "min"),
            ultima_fecha=("fecha_cba", "max"),
            rs_media_MJ_m2_dia=("rs_MJ_m2_dia", "mean"),
        )
        .reset_index()
        .sort_values("dist_km")
    )
    summary["rs_media_MJ_m2_dia"] = summary["rs_media_MJ_m2_dia"].round(3)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    h_csv = RESULTS_DIR / "davis_2026_cercanas_horario.csv"
    d_csv = RESULTS_DIR / "davis_2026_cercanas_diario_et0.csv"
    h_xlsx = RESULTS_DIR / "davis_2026_cercanas_horario.xlsx"
    d_xlsx = RESULTS_DIR / "davis_2026_cercanas_diario_et0.xlsx"
    hourly_out.to_csv(h_csv, index=False)
    daily_out.to_csv(d_csv, index=False)

    used_h, used_d = {"Resumen_Estaciones"}, {"Resumen_Estaciones"}
    with pd.ExcelWriter(h_xlsx, engine="openpyxl") as xw_h, pd.ExcelWriter(d_xlsx, engine="openpyxl") as xw_d:
        summary.to_excel(xw_h, sheet_name="Resumen_Estaciones", index=False)
        summary.to_excel(xw_d, sheet_name="Resumen_Estaciones", index=False)
        for _, row in summary.iterrows():
            est = row["estacion"]
            dist = float(row["dist_km"])
            sh_h = make_sheet_name(est, dist, used_h)
            sh_d = make_sheet_name(est, dist, used_d)
            hourly_out[hourly_out["estacion"] == est].to_excel(xw_h, sheet_name=sh_h, index=False)
            daily_out[daily_out["estacion"] == est].to_excel(xw_d, sheet_name=sh_d, index=False)

    print(f"✅ Exportadas {len(summary)} estaciones cercanas (<= {args.radius_km} km):")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
