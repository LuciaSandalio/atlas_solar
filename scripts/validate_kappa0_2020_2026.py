#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Validación Horaria y Espacial Integral del Atlas Solar (2020-2025 y 2026, κ₀/cosZ C1)
====================================================================================
Evalúa las salidas generadas por `run_atlas_2020_2025_kappa0.py` y `run_atlas_2026_kappa0.py`
contra:
1. Estación independiente de referencia PILAR_CMP21 (2020-2025).
2. Red provincial Davis calibrada histórica (166 estaciones aprobadas, 2020 train vs 2021-2025 holdout).
3. Red provincial Davis 2026 calibrada (estaciones aprobadas 2026 con centro HH:25 y fix UTC -3h).
4. Consistencia de los rásters GeoTIFF COG resultantes.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

ROOT = Path(__file__).resolve().parents[1]
READY = ROOT / "data" / "ready"
STATIONS_DIR = ROOT / "data" / "processed" / "stations"
RESULTS = ROOT / "results"


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt = np.asarray(y_true[mask], dtype=np.float64)
    yp = np.asarray(y_pred[mask], dtype=np.float64)
    n = int(len(yt))
    if n < 2:
        return {"n": n, "r2": None, "rmse": None, "mae": None, "mbe": None, "mean_obs": None, "rrmse_pct": None, "rmbe_pct": None}
    err = yp - yt
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    mbe = float(np.mean(err))
    mean_obs = float(np.mean(yt))
    return {
        "n": n,
        "r2": round(float(r2), 4),
        "rmse": round(rmse, 2),
        "mae": round(mae, 2),
        "mbe": round(mbe, 2),
        "mean_obs": round(mean_obs, 2),
        "rrmse_pct": round(100.0 * rmse / mean_obs, 2) if mean_obs > 0 else None,
        "rmbe_pct": round(100.0 * mbe / mean_obs, 2) if mean_obs > 0 else None,
    }


def _season(m: int) -> str:
    return {12: "Verano", 1: "Verano", 2: "Verano", 3: "Otono", 4: "Otono", 5: "Otono", 6: "Invierno", 7: "Invierno", 8: "Invierno", 9: "Primavera", 10: "Primavera", 11: "Primavera"}[int(m)]


def validate_2026(atlas_2026_dir: Path, grid: pd.DataFrame, s2g_map: dict):
    summary_json = json.loads((atlas_2026_dir / "summary_2026.json").read_text())
    cog_stats = {}
    for tif in sorted((atlas_2026_dir / "maps").glob("*.tif")):
        with rasterio.open(tif) as src:
            arr = src.read(1)
            valid = arr[arr != src.nodata]
            cog_stats[tif.name] = {
                "shape": [src.height, src.width],
                "crs": str(src.crs),
                "n_valid_pixels": int(len(valid)),
                "min": round(float(valid.min()), 2),
                "mean": round(float(valid.mean()), 2),
                "max": round(float(valid.max()), 2),
            }

    davis = pd.read_parquet(STATIONS_DIR / "davis_calibrated_hourly_2026.parquet").reset_index()
    davis["ts"] = pd.to_datetime(davis["tiempo_utc"], utc=True)
    davis["cell_id"] = davis["estacion"].astype(str).map(s2g_map)
    davis = davis[davis["cell_id"].notna() & davis["solar_radiation"].notna()].copy()
    davis["cell_id"] = davis["cell_id"].astype(int)
    davis = davis.merge(grid[["cell_id", "region"]].drop_duplicates(), on="cell_id", how="left")
    target_set = set(davis["cell_id"].unique().tolist())

    sat_parts = []
    for f in sorted((atlas_2026_dir / "hourly").glob("hourly_2026*.parquet")):
        d = pd.read_parquet(f, columns=["cell_id", "timestamp", "zenith_deg", "ghi"])
        d = d[d["cell_id"].isin(target_set) & d["ghi"].notna()]
        if not d.empty:
            sat_parts.append(d)
    sat = pd.concat(sat_parts, ignore_index=True)
    sat["ts"] = pd.to_datetime(sat["timestamp"], utc=True)

    merged = davis.merge(sat, on=["cell_id", "ts"], how="inner")
    merged = merged[merged["solar_radiation"] >= 0].copy()
    merged["month"] = merged["ts"].dt.strftime("%Y-%m")
    merged["season"] = merged["ts"].dt.month.map(_season)
    merged["is_am"] = merged["ts"].dt.hour < 16

    rows = []
    m_all = compute_metrics(merged["solar_radiation"].to_numpy(), merged["ghi"].to_numpy())
    m_all.update({"group": "overall", "subgroup": "all_2026", "n_stations": int(merged["estacion"].nunique())})
    rows.append(m_all)
    for col, gname in [("region", "region"), ("month", "month"), ("season", "season")]:
        for key, grp in merged.groupby(col):
            m = compute_metrics(grp["solar_radiation"].to_numpy(), grp["ghi"].to_numpy())
            label = f"R{int(key)}" if gname == "region" else str(key)
            m.update({"group": gname, "subgroup": label, "n_stations": int(grp["estacion"].nunique())})
            rows.append(m)
    for label, sub in [("morning_utc_lt16", merged[merged["is_am"]]), ("afternoon_utc_ge16", merged[~merged["is_am"]])]:
        m = compute_metrics(sub["solar_radiation"].to_numpy(), sub["ghi"].to_numpy())
        m.update({"group": "diurnal", "subgroup": label, "n_stations": int(sub["estacion"].nunique())})
        rows.append(m)

    df_val = pd.DataFrame(rows)
    df_val.to_csv(RESULTS / "validation_2026_kappa0_vs_davis.csv", index=False)

    stn_rows = []
    for stn, grp in merged.groupby("estacion"):
        m = compute_metrics(grp["solar_radiation"].to_numpy(), grp["ghi"].to_numpy())
        stn_rows.append({
            "estacion": stn,
            "region": int(grp["region"].iloc[0]),
            "cal_factor_mean": round(float(grp["calibration_factor"].mean()), 3),
            **m,
        })
    df_stn = pd.DataFrame(stn_rows).sort_values("r2", ascending=False)
    df_stn.to_csv(RESULTS / "validation_2026_kappa0_by_station.csv", index=False)

    report = {
        "summary_2026": summary_json,
        "cog_stats": cog_stats,
        "validation_overall": m_all,
        "validation_regions": [r for r in rows if r["group"] == "region"],
        "validation_diurnal": [r for r in rows if r["group"] == "diurnal"],
        "station_medians": {
            "n_stations": int(len(df_stn)),
            "median_r2": round(float(df_stn["r2"].median()), 4),
            "median_rmse": round(float(df_stn["rmse"].median()), 2),
            "median_mae": round(float(df_stn["mae"].median()), 2),
            "median_mbe": round(float(df_stn["mbe"].median()), 2),
        },
    }
    (RESULTS / "validation_2026_kappa0_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("\n=== VALIDACIÓN 2026 (C1 + HH:25 + Fix -3h) ===")
    print(df_val[df_val["group"].isin(["overall", "region", "diurnal"])].to_string(index=False))
    print(f"Mediana por estación ({len(df_stn)} est.): R2={report['station_medians']['median_r2']}, RMSE={report['station_medians']['median_rmse']}, MBE={report['station_medians']['median_mbe']}")


def validate_2020_2025(atlas_dir: Path, grid: pd.DataFrame, s2g_map: dict):
    hr_dir = atlas_dir / "hourly_stations"
    sat_parts = []
    for f in sorted(hr_dir.glob("hourly_*.parquet")):
        d = pd.read_parquet(f, columns=["cell_id", "timestamp", "zenith_deg", "ghi"])
        d = d[d["ghi"].notna()]
        if not d.empty:
            sat_parts.append(d)
    sat = pd.concat(sat_parts, ignore_index=True)
    sat["ts"] = pd.to_datetime(sat["timestamp"], utc=True)

    # 1. PILAR_CMP21 (independiente)
    pilar = pd.read_parquet(STATIONS_DIR / "pilar_cmp21_hourly.parquet")
    pilar["ts"] = pd.to_datetime(pilar["timestamp"], utc=True)
    pilar = pilar[pilar["GHI"].notna() & (pilar["GHI"] >= 0)].copy()
    pilar["cell_id"] = int(s2g_map["PILAR_CMP21"])
    mp = pilar.merge(sat, on=["cell_id", "ts"], how="inner")
    mp["year"] = mp["ts"].dt.year
    mp["season"] = mp["ts"].dt.month.map(_season)
    mp["is_am"] = mp["ts"].dt.hour < 16

    p_rows = []
    p_all = compute_metrics(mp["GHI"].to_numpy(), mp["ghi"].to_numpy())
    p_all.update({"group": "overall", "subgroup": "PILAR_2020_2025"})
    p_rows.append(p_all)
    for y, grp in mp.groupby("year"):
        m = compute_metrics(grp["GHI"].to_numpy(), grp["ghi"].to_numpy())
        m.update({"group": "year", "subgroup": str(int(y))})
        p_rows.append(m)
    for s, grp in mp.groupby("season"):
        m = compute_metrics(grp["GHI"].to_numpy(), grp["ghi"].to_numpy())
        m.update({"group": "season", "subgroup": s})
        p_rows.append(m)
    for label, sub in [("morning_utc_lt16", mp[mp["is_am"]]), ("afternoon_utc_ge16", mp[~mp["is_am"]])]:
        m = compute_metrics(sub["GHI"].to_numpy(), sub["ghi"].to_numpy())
        m.update({"group": "diurnal", "subgroup": label})
        p_rows.append(m)
    df_pilar = pd.DataFrame(p_rows)
    df_pilar.to_csv(RESULTS / "validation_2020_2025_kappa0_pilar.csv", index=False)

    # 2. Davis 166 estaciones aprobadas (2020 train vs 2021-2025 holdout)
    davis = pd.read_parquet(STATIONS_DIR / "davis_calibrated_hourly_final.parquet")
    if "tiempo_utc" in davis.index.names:
        davis = davis.reset_index()
    davis["ts"] = pd.to_datetime(davis["tiempo_utc"], utc=True)
    davis["cell_id"] = davis["estacion"].astype(str).map(s2g_map)
    davis = davis[davis["cell_id"].notna() & davis["solar_radiation"].notna() & (davis["solar_radiation"] >= 0)].copy()
    davis["cell_id"] = davis["cell_id"].astype(int)
    davis = davis.merge(grid[["cell_id", "region"]].drop_duplicates(), on="cell_id", how="left")

    md = davis.merge(sat, on=["cell_id", "ts"], how="inner")
    md["year"] = md["ts"].dt.year
    md["season"] = md["ts"].dt.month.map(_season)
    md["split"] = np.where(md["year"] == 2020, "train_2020", "holdout_2021_2025")

    d_rows = []
    for label, grp in [
        ("all_2020_2025", md),
        ("train_2020", md[md["year"] == 2020]),
        ("holdout_2021_2025", md[md["year"] >= 2021]),
    ]:
        m = compute_metrics(grp["solar_radiation"].to_numpy(), grp["ghi"].to_numpy())
        m.update({"group": "overall", "subgroup": label, "n_stations": int(grp["estacion"].nunique())})
        d_rows.append(m)

    for y, grp in md.groupby("year"):
        m = compute_metrics(grp["solar_radiation"].to_numpy(), grp["ghi"].to_numpy())
        m.update({"group": "year", "subgroup": str(int(y)), "n_stations": int(grp["estacion"].nunique())})
        d_rows.append(m)

    ho = md[md["year"] >= 2021]
    for r, grp in ho.groupby("region"):
        m = compute_metrics(grp["solar_radiation"].to_numpy(), grp["ghi"].to_numpy())
        m.update({"group": "holdout_region", "subgroup": f"R{int(r)}", "n_stations": int(grp["estacion"].nunique())})
        d_rows.append(m)
    for s, grp in ho.groupby("season"):
        m = compute_metrics(grp["solar_radiation"].to_numpy(), grp["ghi"].to_numpy())
        m.update({"group": "holdout_season", "subgroup": s, "n_stations": int(grp["estacion"].nunique())})
        d_rows.append(m)

    df_davis = pd.DataFrame(d_rows)
    df_davis.to_csv(RESULTS / "validation_2020_2025_kappa0_davis.csv", index=False)

    stn_rows = []
    for stn, grp in md.groupby("estacion"):
        m = compute_metrics(grp["solar_radiation"].to_numpy(), grp["ghi"].to_numpy())
        stn_rows.append({"estacion": stn, "region": int(grp["region"].iloc[0]), **m})
    df_stn = pd.DataFrame(stn_rows).sort_values("r2", ascending=False)
    df_stn.to_csv(RESULTS / "validation_2020_2025_kappa0_by_station.csv", index=False)

    rep = {
        "pilar_overall": p_all,
        "pilar_by_year": [r for r in p_rows if r["group"] == "year"],
        "pilar_diurnal": [r for r in p_rows if r["group"] == "diurnal"],
        "davis_splits": [r for r in d_rows if r["group"] == "overall"],
        "davis_by_year": [r for r in d_rows if r["group"] == "year"],
        "davis_holdout_regions": [r for r in d_rows if r["group"] == "holdout_region"],
        "davis_station_medians": {
            "n_stations": int(len(df_stn)),
            "median_r2": round(float(df_stn["r2"].median()), 4),
            "median_rmse": round(float(df_stn["rmse"].median()), 2),
            "median_mae": round(float(df_stn["mae"].median()), 2),
            "median_mbe": round(float(df_stn["mbe"].median()), 2),
        },
    }
    (RESULTS / "validation_2020_2025_kappa0_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    print("\n=== VALIDACIÓN PILAR_CMP21 (2020-2025, INDEPENDIENTE) ===")
    print(df_pilar[df_pilar["group"].isin(["overall", "year", "diurnal"])].to_string(index=False))
    print("\n=== VALIDACIÓN DAVIS 166 ESTACIONES (2020-2025) ===")
    print(df_davis[df_davis["group"].isin(["overall", "year", "holdout_region"])].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-2026", action="store_true")
    parser.add_argument("--skip-2020-2025", action="store_true")
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    grid = pd.read_parquet(READY / "cordoba_grid_2km_regions.parquet")
    s2g = pd.read_parquet(READY / "station_to_grid_2km.parquet")
    s2g_map = s2g.set_index("station_id")["cell_id_2km"].to_dict()

    if not args.skip_2026:
        validate_2026(READY / "atlas_2026_kappa0", grid, s2g_map)
    if not args.skip_2020_2025:
        validate_2020_2025(READY / "atlas_2020_2025_kappa0", grid, s2g_map)


if __name__ == "__main__":
    main()
