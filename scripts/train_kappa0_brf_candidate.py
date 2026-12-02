#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Entrena y guarda el modelo candidato 3×4 (HybridBDJPT_HGB + Tarpley B0) calibrado
con la reflectancia física corregida BRF = (L * kappa0) / cos(theta_s) sin recorte 1.2.

Salidas:
- data/ready/b0_model/B0_params_kappa0_brf.json
- data/ready/atlas_candidate_kappa0_brf/models_regional_seasonal.pkl
- data/ready/atlas_candidate_kappa0_brf/metrics.csv
- data/ready/atlas_candidate_kappa0_brf/contract.json
"""
import argparse
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import pvlib
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.atlas_contract import ALIGNMENT, FEATURES, SEASONS, align_option_c, season, sha256, validate_models
from models.bdjpt import HybridBDJPT_HGB

PROCESSED_2KM = ROOT / "data" / "processed_2km"
PROCESSED_2KM_V2 = ROOT / "data" / "processed_2km_v2"
READY_DIR = ROOT / "data" / "ready"

ESUN_G16 = 1631.3350830078125
ESUN_G19 = 1622.087890625
GOES19_START = pd.Timestamp("2025-04-08", tz="UTC")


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


def b0_model(X, A, B, C, D):
    cosZ, sinZ, cosGamma = X
    return A + B * cosZ + C * sinZ * cosGamma + D * sinZ * (cosGamma ** 2)


def read_station_day_brf(args):
    fpath, cell_ids = args
    prov_f = fpath.with_suffix(".provenance.json")
    use_precomputed = False
    if prov_f.exists():
        try:
            prov = json.loads(prov_f.read_text())
            scenes = prov.get("scenes", [])
            if scenes and scenes[0].get("radiometry") == "abi_Rad_mul_kappa0_div_cosZ_unclipped":
                use_precomputed = True
        except Exception:
            use_precomputed = False

    if use_precomputed:
        df = pd.read_parquet(
            fpath,
            columns=["cell_id", "zenith_deg", "azimuth_deg", "reflectance", "timestamp"],
            filters=[("cell_id", "in", cell_ids)],
        )
        if df.empty:
            return None
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        return df[["cell_id", "timestamp", "zenith_deg", "azimuth_deg", "reflectance"]]

    df = pd.read_parquet(
        fpath,
        columns=["cell_id", "radiance", "zenith_deg", "azimuth_deg", "timestamp"],
        filters=[("cell_id", "in", cell_ids)],
    )
    if df.empty:
        return None
    ts = pd.to_datetime(df["timestamp"], utc=True)
    df["timestamp"] = ts
    doy = ts.dt.dayofyear.to_numpy(dtype=np.float64)
    d2 = spencer_d2(doy)
    esun = np.where(ts >= GOES19_START, ESUN_G19, ESUN_G16)
    kappa0 = np.pi * d2 / esun

    rad = df["radiance"].to_numpy(dtype=np.float64)
    zen = df["zenith_deg"].to_numpy(dtype=np.float64)
    cosz = np.cos(np.radians(zen))
    brf = np.where((cosz > 0.05) & np.isfinite(rad) & (rad >= 0.0), (rad * kappa0) / cosz, np.nan)
    df["reflectance"] = np.where(np.isfinite(brf), np.maximum(brf, 0.0), np.nan)
    return df[["cell_id", "timestamp", "zenith_deg", "azimuth_deg", "reflectance"]]


def fit_b0_brf(sat_df: pd.DataFrame) -> dict:
    sub = sat_df.dropna(subset=["reflectance"]).copy()
    z_rad = np.radians(sub["zenith_deg"].to_numpy())
    sub["cosZ"] = np.cos(z_rad)
    sub["sinZ"] = np.sin(z_rad)
    sub["cosGamma"] = np.cos(np.radians(sub["azimuth_deg"].to_numpy()))
    sub = sub[sub["cosZ"] > 0.1].copy()
    sub["hour"] = sub["timestamp"].dt.hour

    days = sorted(sub["timestamp"].dt.normalize().unique())
    rng = random.Random(42)
    chosen = set(rng.sample(days, min(72, len(days))))
    sub = sub[sub["timestamp"].dt.normalize().isin(chosen)].copy()

    q15 = sub.groupby(["cell_id", "hour"])["reflectance"].transform(lambda s: s.quantile(0.15))
    clear = sub[sub["reflectance"] <= q15]
    X = (clear["cosZ"].to_numpy(), clear["sinZ"].to_numpy(), clear["cosGamma"].to_numpy())
    Y = clear["reflectance"].to_numpy()
    popt, _ = curve_fit(b0_model, X, Y, p0=[0.1, 0.01, 0.0, 0.0])
    mse = float(np.mean((b0_model(X, *popt) - Y) ** 2))
    return {
        "A": float(popt[0]),
        "B": float(popt[1]),
        "C": float(popt[2]),
        "D": float(popt[3]),
        "MSE": mse,
        "n_clear": int(len(clear)),
    }


def metrics(actual, predicted):
    if len(actual) < 2:
        return {"n_pairs": int(len(actual)), "R2": None, "RMSE": None, "MAE": None, "MBE": None}
    delta = np.asarray(predicted) - np.asarray(actual)
    return {
        "n_pairs": int(len(delta)),
        "R2": float(r2_score(actual, predicted)),
        "RMSE": float(np.sqrt(np.mean(delta ** 2))),
        "MAE": float(np.abs(delta).mean()),
        "MBE": float(delta.mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=PROCESSED_2KM_V2)
    parser.add_argument("--output", type=Path, default=READY_DIR / "atlas_candidate_kappa0_brf")
    parser.add_argument("--b0-out", type=Path, default=READY_DIR / "b0_model" / "B0_params_kappa0_brf.json")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    t0 = time.time()
    grid = pd.read_parquet(READY_DIR / "cordoba_grid_2km_regions.parquet").set_index("cell_id")
    mapping = pd.read_parquet(READY_DIR / "station_to_grid_2km.parquet").set_index("station_id")
    clusters = gpd.read_file(ROOT / "data/processed/stations/davis_solar_clusters.gpkg").set_index("estacion")["cluster"]
    station_cells = sorted(set(mapping["cell_id_2km"].astype(int).tolist()))

    in_dir = args.input_dir if args.input_dir.exists() else PROCESSED_2KM
    files = sorted(f for y in (2020, 2021) for f in in_dir.glob(f"reflectancia_{y}*.parquet"))
    print(f"Leyendo {len(files)} días (2020-2021) desde {in_dir} para entrenar modelo BRF kappa0/cosZ...", flush=True)

    parts = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(read_station_day_brf, [(f, station_cells) for f in files]):
            if res is not None:
                parts.append(res)
    sat_df = pd.concat(parts, ignore_index=True).sort_values(["cell_id", "timestamp"]).reset_index(drop=True)
    print(f"Registros satelitales cargados: {len(sat_df):,} en {time.time() - t0:.1f}s", flush=True)

    b0 = fit_b0_brf(sat_df)
    args.b0_out.parent.mkdir(parents=True, exist_ok=True)
    args.b0_out.write_text(json.dumps(b0, indent=2) + "\n")
    print(f"B0 guardado en {args.b0_out}: {b0}", flush=True)

    z_rad = np.radians(sat_df["zenith_deg"].to_numpy())
    cg = np.cos(np.radians(sat_df["azimuth_deg"].to_numpy()))
    sat_df["cosZ"] = np.cos(z_rad)
    sat_df["B0"] = np.maximum(
        b0["A"] + b0["B"] * np.cos(z_rad) + b0["C"] * np.sin(z_rad) * cg + b0["D"] * np.sin(z_rad) * (cg ** 2),
        0.01,
    )
    aligned = align_option_c(sat_df, "timestamp")

    davis = pd.read_parquet(ROOT / "data/processed/stations/davis_calibrated_hourly_final.parquet")
    if "tiempo_utc" in davis.index.names:
        davis = davis.reset_index()
    davis["station_id"] = davis["estacion"].astype(str)
    davis["timestamp"] = pd.to_datetime(davis["tiempo_utc"], utc=True)
    davis["target_GHI"] = davis["solar_radiation"]

    pilar = pd.read_parquet(ROOT / "data/processed/stations/pilar_cmp21_hourly.parquet")
    pilar["station_id"] = "PILAR_CMP21"
    pilar["timestamp"] = pd.to_datetime(pilar["timestamp"], utc=True)
    pilar["target_GHI"] = pilar["GHI"]

    ground = pd.concat(
        [davis[["station_id", "timestamp", "target_GHI"]], pilar[["station_id", "timestamp", "target_GHI"]]],
        ignore_index=True,
    )
    ground = ground[ground["timestamp"].dt.year.isin([2020, 2021])].dropna(subset=["target_GHI"]).copy()
    ground = ground[ground["target_GHI"] >= 0].copy()
    ground["cell_id"] = ground["station_id"].map(mapping["cell_id_2km"])
    ground["region"] = ground["station_id"].map(clusters)
    is_pilar = ground["station_id"] == "PILAR_CMP21"
    ground.loc[is_pilar, "region"] = int(grid.loc[mapping.loc["PILAR_CMP21", "cell_id_2km"], "region"])
    ground = ground.dropna(subset=["cell_id", "region"]).copy()
    ground["cell_id"] = ground["cell_id"].astype(int)
    ground["region"] = ground["region"].astype(int)

    data = ground.merge(aligned, on=["cell_id", "timestamp"], validate="many_to_one")
    data["ghi_cs"] = np.nan
    for cid, idxs in data.groupby("cell_id").groups.items():
        cell = grid.loc[cid]
        times = pd.DatetimeIndex(data.loc[idxs, "timestamp"]) + pd.Timedelta(minutes=30)
        loc = pvlib.location.Location(float(cell.lat), float(cell.lon))
        data.loc[idxs, "ghi_cs"] = loc.get_clearsky(times, model="ineichen")["ghi"].to_numpy()
    data = data[np.isfinite(data["ghi_cs"]) & (data["ghi_cs"] > 20)].copy()
    data["y_kt"] = (data["target_GHI"] / data["ghi_cs"]).clip(0.0, 1.15)
    data["season"] = data["timestamp"].dt.month.map(season)

    models = {r: {} for r in range(3)}
    scores = []
    training = data[(data["timestamp"].dt.year == 2020) & (data["station_id"] != "PILAR_CMP21")]

    with threadpool_limits(limits=2):
        for r in range(3):
            for s in SEASONS:
                tr = training[(training["region"] == r) & (training["season"] == s)].reset_index(drop=True)
                cv = GroupKFold(n_splits=3)
                oof = np.full(len(tr), np.nan)
                for _, (tri, tei) in enumerate(cv.split(tr, groups=tr["station_id"])):
                    m = HybridBDJPT_HGB(max_iter=100, max_depth=12, random_state=42).fit(
                        tr.iloc[tri][FEATURES].to_numpy(),
                        tr.iloc[tri]["y_kt"].to_numpy(),
                        tr.iloc[tri]["target_GHI"].to_numpy(),
                        tr.iloc[tri]["ghi_cs"].to_numpy(),
                    )
                    oof[tei] = m.predict(tr.iloc[tei][FEATURES].to_numpy(), tr.iloc[tei]["ghi_cs"].to_numpy()) * tr.iloc[tei]["ghi_cs"].to_numpy()
                model = HybridBDJPT_HGB(max_iter=100, max_depth=12, random_state=42).fit(
                    tr[FEATURES].to_numpy(),
                    tr["y_kt"].to_numpy(),
                    tr["target_GHI"].to_numpy(),
                    tr["ghi_cs"].to_numpy(),
                )
                models[r][s] = {"hybrid": model}
                scores.append({"region": r, "season": s, "evaluation": "spatial_oof_2020", "n_stations": tr["station_id"].nunique(), **metrics(tr["target_GHI"], oof)})
                for label, mask in [
                    ("temporal_holdout_2021", (data["timestamp"].dt.year == 2021) & (data["station_id"] != "PILAR_CMP21")),
                    ("pilar_independent", data["station_id"] == "PILAR_CMP21"),
                ]:
                    te = data[mask & (data["region"] == r) & (data["season"] == s)]
                    pred = model.predict(te[FEATURES].to_numpy(), te["ghi_cs"].to_numpy()) * te["ghi_cs"].to_numpy() if len(te) else np.array([])
                    scores.append({"region": r, "season": s, "evaluation": label, "n_stations": te["station_id"].nunique(), **metrics(te["target_GHI"], pred)})
                print(f"  R{r}/{s}: n={len(tr):,}, spatial R2={scores[-3]['R2']:.4f}", flush=True)

    validate_models(models)
    args.output.mkdir(parents=True, exist_ok=True)
    model_file = args.output / "models_regional_seasonal.pkl"
    joblib.dump(models, model_file)
    pd.DataFrame(scores).to_csv(args.output / "metrics.csv", index=False)

    contract = {
        "status": "CANDIDATE_KAPPA0_BRF",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_layout": "regional_seasonal_3x4",
        "radiometry": "abi_Rad_mul_kappa0_div_cosZ_unclipped",
        "b0_params_path": str(args.b0_out.relative_to(ROOT)),
        "b0_sha256": sha256(args.b0_out),
        "features": FEATURES,
        "temporal_alignment": ALIGNMENT,
        "clearsky_midpoint_offset_min": 30,
        "models_sha256": sha256(model_file),
        "training_year": 2020,
        "temporal_holdout_year": 2021,
        "versions": {
            "python": sys.version,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pvlib": pvlib.__version__,
            "sklearn": __import__("sklearn").__version__,
        },
    }
    (args.output / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    print(f"✅ Modelo candidato kappa0/cosZ guardado en {args.output} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
