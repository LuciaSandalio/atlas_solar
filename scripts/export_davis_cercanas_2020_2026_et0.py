#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Exportación Serie Calibrada Completa (2020-2026) — Estaciones Cercanas a Marull
=================================================================================
Combina la serie histórica calibrada aprobada (2020-2025, `davis_calibrated_hourly_final.parquet`)
con la serie calibrada 2026 (`davis_calibrated_hourly_2026.parquet`), filtrando estaciones
dentro del radio objetivo (default <= 50 km alrededor de -31.004837, -62.822419).

Salidas:
- results/davis_cercanas_marull_2020_2026_horario.csv
- results/davis_cercanas_marull_2020_2026_horario.xlsx (Resumen + una pestaña por estación)
- results/davis_cercanas_marull_2020_2026_diario_et0.csv
- results/davis_cercanas_marull_2020_2026_diario_et0.xlsx (Resumen + una pestaña por estación)
- results/davis_cercanas_marull_2020_2026_por_estacion/*.csv (CSVs individuales horario y diario)
"""
import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STATIONS_DIR = ROOT / "data" / "processed" / "stations"
READY_DIR = ROOT / "data" / "ready"
RESULTS_DIR = ROOT / "results"

DEFAULT_LAT = -31.004837021757446
DEFAULT_LON = -62.822418784911775
DEFAULT_MAX_KM = 50.0


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(a))


def load_altitude_lookup() -> dict:
    alt_map = {}
    gpkg = STATIONS_DIR / "davis_solar_clusters.gpkg"
    if gpkg.exists():
        g = gpd.read_file(gpkg)
        if "altitude_m" in g.columns:
            for _, row in g.iterrows():
                if pd.notna(row["altitude_m"]):
                    alt_map[str(row["estacion"])] = int(round(float(row["altitude_m"])))

    s2g = pd.read_parquet(READY_DIR / "station_to_grid_2km.parquet").set_index("station_id")
    alt_grid_path = READY_DIR / "altitude_grid_2km.npy"
    grid_path = READY_DIR / "cordoba_grid_2km_regions.parquet"
    if alt_grid_path.exists() and grid_path.exists():
        alt_arr = np.load(alt_grid_path)
        grid = pd.read_parquet(grid_path, columns=["cell_id"]).sort_values("cell_id").reset_index(drop=True)
        cid_to_alt = dict(zip(grid["cell_id"].astype(int), alt_arr))
        for stn, row in s2g.iterrows():
            if str(stn) not in alt_map and int(row["cell_id_2km"]) in cid_to_alt:
                alt_map[str(stn)] = int(round(float(cid_to_alt[int(row["cell_id_2km"])])))
    return alt_map


def _safe_sheet_name(name: str) -> str:
    invalid = set('[]:*?/\\')
    clean = "".join(c if c not in invalid else "_" for c in str(name))
    return clean[:31]


def write_multitab_excel(df_summary: pd.DataFrame, df_data: pd.DataFrame, out_xlsx: Path, extra_sheets: dict | None = None):
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        df_summary.to_excel(writer, sheet_name="Resumen", index=False)
        if extra_sheets:
            for sname, sdf in extra_sheets.items():
                sdf.to_excel(writer, sheet_name=_safe_sheet_name(sname), index=False)
        for stn, grp in df_data.groupby("estacion", sort=False):
            grp.to_excel(writer, sheet_name=_safe_sheet_name(stn), index=False)


MONTH_ES = {
    1: "Enero", 2: "Febrero", 3: "Marzo", 4: "Abril", 5: "Mayo", 6: "Junio",
    7: "Julio", 8: "Agosto", 9: "Septiembre", 10: "Octubre", 11: "Noviembre", 12: "Diciembre",
}


def export_monthly_products(daily_out: pd.DataFrame, summary_df: pd.DataFrame, per_dir: Path):
    d = daily_out.copy()
    dt = pd.to_datetime(d["fecha_cba"])
    d["anio"] = dt.dt.year
    d["mes"] = dt.dt.month
    d["anio_mes"] = dt.dt.strftime("%Y-%m")
    order_map = {s: i for i, s in enumerate(summary_df["estacion"])}

    monthly_out = (
        d.groupby(["estacion", "anio", "mes", "anio_mes"], as_index=False, dropna=False)
        .agg(
            station_id=("station_id", "last"),
            dist_km=("dist_km", "first"),
            lat=("lat", "last"),
            lon=("lon", "last"),
            altitude_m=("altitude_m", "first"),
            dias_validos=("fecha_cba", "count"),
            rs_media_MJ_m2_dia=("rs_MJ_m2_dia", "mean"),
            rs_std_MJ_m2_dia=("rs_MJ_m2_dia", "std"),
            rs_media_kWh_m2_dia=("rs_kWh_m2_dia", "mean"),
            rs_acumulada_MJ_m2_mes=("rs_MJ_m2_dia", "sum"),
            rs_acumulada_kWh_m2_mes=("rs_kWh_m2_dia", "sum"),
            rs_cielo_claro_media_MJ_m2_dia=("rs_cielo_claro_MJ_m2_dia", "mean"),
            ghi_media_diurna_Wm2=("ghi_media_diurna_Wm2", "mean"),
            ghi_max_Wm2=("ghi_max_Wm2", "max"),
        )
    )
    monthly_out = monthly_out[[
        "estacion", "station_id", "dist_km", "lat", "lon", "altitude_m",
        "anio", "mes", "anio_mes", "dias_validos",
        "rs_media_MJ_m2_dia", "rs_std_MJ_m2_dia", "rs_media_kWh_m2_dia",
        "rs_acumulada_MJ_m2_mes", "rs_acumulada_kWh_m2_mes",
        "rs_cielo_claro_media_MJ_m2_dia", "ghi_media_diurna_Wm2", "ghi_max_Wm2",
    ]].copy()
    for c in ["rs_media_MJ_m2_dia", "rs_std_MJ_m2_dia", "rs_media_kWh_m2_dia", "rs_acumulada_MJ_m2_mes", "rs_acumulada_kWh_m2_mes", "rs_cielo_claro_media_MJ_m2_dia"]:
        monthly_out[c] = monthly_out[c].round(3)
    for c in ["ghi_media_diurna_Wm2", "ghi_max_Wm2"]:
        monthly_out[c] = monthly_out[c].round(2)
    monthly_out["_ord"] = monthly_out["estacion"].map(order_map)
    monthly_out = monthly_out.sort_values(["_ord", "anio", "mes"]).drop(columns="_ord").reset_index(drop=True)

    # Climatología mensual multianual (solo meses con >= 15 días válidos para no sesgar meses truncados)
    m_full = monthly_out[monthly_out["dias_validos"] >= 15].copy()
    clim_out = (
        m_full.groupby(["estacion", "mes"], as_index=False, dropna=False)
        .agg(
            station_id=("station_id", "last"),
            dist_km=("dist_km", "first"),
            altitude_m=("altitude_m", "first"),
            anios_con_datos=("anio", "nunique"),
            dias_totales=("dias_validos", "sum"),
            rs_media_MJ_m2_dia=("rs_media_MJ_m2_dia", "mean"),
            rs_std_interanual_MJ_m2_dia=("rs_media_MJ_m2_dia", "std"),
            rs_media_kWh_m2_dia=("rs_media_kWh_m2_dia", "mean"),
            rs_cielo_claro_media_MJ_m2_dia=("rs_cielo_claro_media_MJ_m2_dia", "mean"),
            ghi_media_diurna_Wm2=("ghi_media_diurna_Wm2", "mean"),
        )
    )
    clim_out["nombre_mes"] = clim_out["mes"].map(MONTH_ES)
    clim_out = clim_out[[
        "estacion", "station_id", "dist_km", "altitude_m",
        "mes", "nombre_mes", "anios_con_datos", "dias_totales",
        "rs_media_MJ_m2_dia", "rs_std_interanual_MJ_m2_dia",
        "rs_media_kWh_m2_dia", "rs_cielo_claro_media_MJ_m2_dia", "ghi_media_diurna_Wm2",
    ]].copy()
    for c in ["rs_media_MJ_m2_dia", "rs_std_interanual_MJ_m2_dia", "rs_media_kWh_m2_dia", "rs_cielo_claro_media_MJ_m2_dia"]:
        clim_out[c] = clim_out[c].round(3)
    clim_out["ghi_media_diurna_Wm2"] = clim_out["ghi_media_diurna_Wm2"].round(2)
    clim_out["_ord"] = clim_out["estacion"].map(order_map)
    clim_out = clim_out.sort_values(["_ord", "mes"]).drop(columns="_ord").reset_index(drop=True)

    p_m_csv = RESULTS_DIR / "davis_cercanas_marull_2020_2026_mensual.csv"
    p_c_csv = RESULTS_DIR / "davis_cercanas_marull_2020_2026_climatologia_mensual.csv"
    p_m_xlsx = RESULTS_DIR / "davis_cercanas_marull_2020_2026_mensual.xlsx"
    monthly_out.to_csv(p_m_csv, index=False)
    clim_out.to_csv(p_c_csv, index=False)
    write_multitab_excel(summary_df, monthly_out, p_m_xlsx, extra_sheets={"Climatologia_Ene_Dic": clim_out})
    per_dir.mkdir(parents=True, exist_ok=True)
    for stn, grp in monthly_out.groupby("estacion", sort=False):
        grp.to_csv(per_dir / f"{stn}_mensual_2020_2026.csv", index=False)
    return monthly_out, clim_out, p_m_csv, p_c_csv, p_m_xlsx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lat", type=float, default=DEFAULT_LAT)
    parser.add_argument("--lon", type=float, default=DEFAULT_LON)
    parser.add_argument("--max-km", type=float, default=DEFAULT_MAX_KM)
    parser.add_argument("--start-year", type=int, default=2020)
    parser.add_argument("--only-monthly", action="store_true")
    args = parser.parse_args()

    per_dir = RESULTS_DIR / "davis_cercanas_marull_2020_2026_por_estacion"
    p_d_csv = RESULTS_DIR / "davis_cercanas_marull_2020_2026_diario_et0.csv"
    if args.only_monthly:
        daily_out = pd.read_csv(p_d_csv)
        summary_df = (
            daily_out.groupby(["estacion"], as_index=False, dropna=False)
            .agg(
                station_id=("station_id", "last"),
                dist_km=("dist_km", "first"),
                lat=("lat", "last"),
                lon=("lon", "last"),
                altitude_m=("altitude_m", "first"),
                primer_dia=("fecha_cba", "min"),
                ultimo_dia=("fecha_cba", "max"),
                dias_validos=("fecha_cba", "count"),
                horas_diurnas_totales=("horas_diurnas_validas", "sum"),
                rs_media_MJ_m2_dia=("rs_MJ_m2_dia", "mean"),
                rs_media_kWh_m2_dia=("rs_kWh_m2_dia", "mean"),
            )
            .sort_values("dist_km")
            .reset_index(drop=True)
        )
        summary_df["rs_media_MJ_m2_dia"] = summary_df["rs_media_MJ_m2_dia"].round(3)
        summary_df["rs_media_kWh_m2_dia"] = summary_df["rs_media_kWh_m2_dia"].round(3)
        monthly_out, clim_out, p_m_csv, p_c_csv, p_m_xlsx = export_monthly_products(daily_out, summary_df, per_dir)
        print(f"✅ Medias mensuales generadas: {len(monthly_out)} filas (Año-Mes) y {len(clim_out)} filas (Climatología).")
        print("\n=== Climatología Mensual (381_marull, MJ/m²/día) ===")
        print(clim_out[clim_out["estacion"] == "381_marull"][["mes", "nombre_mes", "anios_con_datos", "dias_totales", "rs_media_MJ_m2_dia", "rs_std_interanual_MJ_m2_dia", "rs_media_kWh_m2_dia"]].to_string(index=False))
        print(f"\nArchivos mensuales:\n  - {p_m_xlsx}\n  - {p_m_csv}\n  - {p_c_csv}")
        return

    alt_map = load_altitude_lookup()
    common_cols = [
        "tiempo_utc", "estacion", "station_id", "latitude", "longitude",
        "solar_radiation", "ghi_original", "ghi_cs", "calibration_factor", "zenith", "cosZ",
    ]

    d_hist = pd.read_parquet(STATIONS_DIR / "davis_calibrated_hourly_final.parquet").reset_index()
    d_hist["ts"] = pd.to_datetime(d_hist["tiempo_utc"], utc=True)
    d_hist = d_hist[(d_hist["ts"].dt.year >= args.start_year) & (d_hist["ts"].dt.year <= 2025)].copy()

    d_2026 = pd.read_parquet(STATIONS_DIR / "davis_calibrated_hourly_2026.parquet").reset_index()
    d_2026["ts"] = pd.to_datetime(d_2026["tiempo_utc"], utc=True)
    d_2026 = d_2026[d_2026["ts"].dt.year == 2026].copy()

    df = pd.concat([d_hist[common_cols + ["ts"]], d_2026[common_cols + ["ts"]]], ignore_index=True)
    df["estacion"] = df["estacion"].astype(str)
    df = df.dropna(subset=["solar_radiation", "latitude", "longitude"]).copy()
    df = df[df["solar_radiation"] >= 0].copy()

    df = df.sort_values(["estacion", "ts"]).reset_index(drop=True)
    stn_coords = df.groupby("estacion", as_index=False).agg(
        station_id=("station_id", "last"),
        lat=("latitude", "last"),
        lon=("longitude", "last"),
    )
    stn_coords["dist_km"] = haversine_km(args.lat, args.lon, stn_coords["lat"].to_numpy(), stn_coords["lon"].to_numpy())
    nearby = stn_coords[stn_coords["dist_km"] <= args.max_km].sort_values("dist_km").copy()
    if nearby.empty:
        raise RuntimeError(f"Sin estaciones dentro de {args.max_km} km")

    dist_lookup = nearby.set_index("estacion")["dist_km"].to_dict()
    sid_lookup = nearby.set_index("estacion")["station_id"].to_dict()
    df = df[df["estacion"].isin(dist_lookup)].copy()
    df["station_id"] = df["estacion"].map(sid_lookup)
    df["dist_km"] = df["estacion"].map(dist_lookup)
    df["altitude_m"] = df["estacion"].map(lambda s: alt_map.get(s, np.nan))

    ts_cba = df["ts"].dt.tz_convert("America/Argentina/Cordoba")
    df["timestamp_utc"] = df["ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    df["fecha_hora_cba"] = ts_cba.dt.strftime("%Y-%m-%d %H:%M:%S")
    df["fecha_cba"] = ts_cba.dt.strftime("%Y-%m-%d")

    hourly_out = pd.DataFrame({
        "estacion": df["estacion"],
        "station_id": pd.to_numeric(df["station_id"], errors="coerce").astype("Int64"),
        "dist_km": df["dist_km"].round(2),
        "lat": df["latitude"].round(4),
        "lon": df["longitude"].round(4),
        "altitude_m": df["altitude_m"],
        "timestamp_utc": df["timestamp_utc"],
        "fecha_hora_cba": df["fecha_hora_cba"],
        "fecha_cba": df["fecha_cba"],
        "ghi_calibrada_Wm2": df["solar_radiation"].round(3),
        "ghi_calibrada_MJ_m2_h": (df["solar_radiation"] * 0.0036).round(5),
        "ghi_original_Wm2": df["ghi_original"].round(3),
        "ghi_cielo_claro_rest2_Wm2": df["ghi_cs"].round(3),
        "factor_calibracion": df["calibration_factor"].round(4),
        "zenith_deg": df["zenith"].round(3),
        "cosZ": df["cosZ"].round(5),
    })

    order_map = {s: i for i, s in enumerate(nearby["estacion"])}
    hourly_out["_ord"] = hourly_out["estacion"].map(order_map)
    hourly_out = hourly_out.sort_values(["_ord", "timestamp_utc"]).drop(columns="_ord").reset_index(drop=True)
    hourly_out = hourly_out.drop_duplicates(subset=["estacion", "timestamp_utc"]).reset_index(drop=True)

    daytime = hourly_out[hourly_out["ghi_calibrada_Wm2"] > 0].copy()
    daily_out = (
        daytime.groupby(["estacion", "fecha_cba"], as_index=False, dropna=False)
        .agg(
            station_id=("station_id", "last"),
            dist_km=("dist_km", "first"),
            lat=("lat", "last"),
            lon=("lon", "last"),
            altitude_m=("altitude_m", "first"),
            rs_MJ_m2_dia=("ghi_calibrada_MJ_m2_h", "sum"),
            rs_kWh_m2_dia=("ghi_calibrada_Wm2", lambda s: s.sum() / 1000.0),
            rs_cielo_claro_MJ_m2_dia=("ghi_cielo_claro_rest2_Wm2", lambda s: (s * 0.0036).sum()),
            ghi_media_diurna_Wm2=("ghi_calibrada_Wm2", "mean"),
            ghi_max_Wm2=("ghi_calibrada_Wm2", "max"),
            horas_diurnas_validas=("ghi_calibrada_Wm2", "count"),
        )
    )
    col_order_d = [
        "estacion", "station_id", "dist_km", "lat", "lon", "altitude_m", "fecha_cba",
        "rs_MJ_m2_dia", "rs_kWh_m2_dia", "rs_cielo_claro_MJ_m2_dia",
        "ghi_media_diurna_Wm2", "ghi_max_Wm2", "horas_diurnas_validas",
    ]
    daily_out = daily_out[col_order_d].copy()
    daily_out["rs_MJ_m2_dia"] = daily_out["rs_MJ_m2_dia"].round(3)
    daily_out["rs_kWh_m2_dia"] = daily_out["rs_kWh_m2_dia"].round(3)
    daily_out["rs_cielo_claro_MJ_m2_dia"] = daily_out["rs_cielo_claro_MJ_m2_dia"].round(3)
    daily_out["ghi_media_diurna_Wm2"] = daily_out["ghi_media_diurna_Wm2"].round(2)
    daily_out["ghi_max_Wm2"] = daily_out["ghi_max_Wm2"].round(2)
    daily_out["_ord"] = daily_out["estacion"].map(order_map)
    daily_out = daily_out.sort_values(["_ord", "fecha_cba"]).drop(columns="_ord").reset_index(drop=True)

    summary_df = (
        daily_out.groupby(["estacion"], as_index=False, dropna=False)
        .agg(
            station_id=("station_id", "last"),
            dist_km=("dist_km", "first"),
            lat=("lat", "last"),
            lon=("lon", "last"),
            altitude_m=("altitude_m", "first"),
            primer_dia=("fecha_cba", "min"),
            ultimo_dia=("fecha_cba", "max"),
            dias_validos=("fecha_cba", "count"),
            horas_diurnas_totales=("horas_diurnas_validas", "sum"),
            rs_media_MJ_m2_dia=("rs_MJ_m2_dia", "mean"),
            rs_media_kWh_m2_dia=("rs_kWh_m2_dia", "mean"),
        )
    )
    summary_df["_ord"] = summary_df["estacion"].map(order_map)
    summary_df = summary_df.sort_values("_ord").drop(columns="_ord").reset_index(drop=True)
    summary_df["rs_media_MJ_m2_dia"] = summary_df["rs_media_MJ_m2_dia"].round(3)
    summary_df["rs_media_kWh_m2_dia"] = summary_df["rs_media_kWh_m2_dia"].round(3)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    p_h_csv = RESULTS_DIR / "davis_cercanas_marull_2020_2026_horario.csv"
    p_d_csv = RESULTS_DIR / "davis_cercanas_marull_2020_2026_diario_et0.csv"
    p_h_xlsx = RESULTS_DIR / "davis_cercanas_marull_2020_2026_horario.xlsx"
    p_d_xlsx = RESULTS_DIR / "davis_cercanas_marull_2020_2026_diario_et0.xlsx"
    per_dir = RESULTS_DIR / "davis_cercanas_marull_2020_2026_por_estacion"
    per_dir.mkdir(parents=True, exist_ok=True)

    hourly_out.to_csv(p_h_csv, index=False)
    daily_out.to_csv(p_d_csv, index=False)
    write_multitab_excel(summary_df, hourly_out, p_h_xlsx)
    write_multitab_excel(summary_df, daily_out, p_d_xlsx)

    for stn, grp in hourly_out.groupby("estacion", sort=False):
        grp.to_csv(per_dir / f"{stn}_horario_2020_2026.csv", index=False)
    for stn, grp in daily_out.groupby("estacion", sort=False):
        grp.to_csv(per_dir / f"{stn}_diario_et0_2020_2026.csv", index=False)

    _, _, p_m_csv, p_c_csv, p_m_xlsx = export_monthly_products(daily_out, summary_df, per_dir)

    print(f"✅ Exportadas {len(summary_df)} estaciones cercanas (<={args.max_km} km, periodo {args.start_year}-2026):")
    print(summary_df.to_string(index=False))
    print(f"Archivos principales:\n  - {p_h_csv}\n  - {p_h_xlsx}\n  - {p_d_csv}\n  - {p_d_xlsx}\n  - {p_m_csv}\n  - {p_c_csv}\n  - {p_m_xlsx}\n  - {per_dir}/")


if __name__ == "__main__":
    main()
