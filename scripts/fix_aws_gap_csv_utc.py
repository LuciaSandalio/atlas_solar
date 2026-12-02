#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Corrige de forma idempotente el desfase horario (-3 h, Hora Local Argentina guardada
como UTC) en las filas rellenadas desde CSV (`filled_from_gap_csv == True`) dentro
de `data/raw/aws/hourly_parquet/*_solar_radiation.parquet`.

Precedencia ante solapamientos: `filled_from_gap_csv == False` (modern_api / UTC
nativo) siempre prevalece sobre las filas desplazadas de relleno.
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_AWS_DIR = ROOT_DIR / "data" / "raw" / "aws" / "hourly_parquet"


def fix_file(fpath: Path) -> dict:
    est = fpath.stem.replace("_solar_radiation", "")
    df = pd.read_parquet(fpath).reset_index()
    tcol = "tiempo_utc" if "tiempo_utc" in df.columns else df.columns[0]
    df[tcol] = pd.to_datetime(df[tcol], utc=True)

    if "filled_from_gap_csv" not in df.columns:
        return {"estacion": est, "status": "no_gap_col", "shifted_rows": 0}

    fg = df["filled_from_gap_csv"].fillna(False).astype(bool)
    if not fg.any():
        return {"estacion": est, "status": "no_gap_rows", "shifted_rows": 0}

    already_fixed = (
        df["gap_csv_utc_fixed"].fillna(False).astype(bool)
        if "gap_csv_utc_fixed" in df.columns
        else pd.Series(False, index=df.index)
    )
    to_shift = fg & (~already_fixed)
    if not to_shift.any():
        return {"estacion": est, "status": "already_fixed", "shifted_rows": 0}

    df.loc[to_shift, tcol] = df.loc[to_shift, tcol] + pd.Timedelta(hours=3)
    if "gap_csv_utc_fixed" not in df.columns:
        df["gap_csv_utc_fixed"] = False
    df.loc[to_shift, "gap_csv_utc_fixed"] = True

    # Precedencia estricta: nativo (~fg) antes que relleno (fg)
    df["_prio"] = fg.astype(int)
    df = df.sort_values([tcol, "_prio"]).drop_duplicates(subset=[tcol], keep="first").drop(columns=["_prio"])
    df = df.sort_values(tcol).set_index(tcol)
    df.index.name = "tiempo_utc"

    tmp = fpath.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=True)
    tmp.rename(fpath)
    return {"estacion": est, "status": "fixed", "shifted_rows": int(to_shift.sum())}


def main() -> None:
    files = sorted(RAW_AWS_DIR.glob("*_solar_radiation.parquet"))
    print(f"🔧 Auditando y corrigiendo {len(files)} archivos en {RAW_AWS_DIR}...")
    stats = {"fixed": 0, "already_fixed": 0, "no_gap_col": 0, "no_gap_rows": 0, "total_shifted": 0}
    for f in files:
        res = fix_file(f)
        stats[res["status"]] += 1
        stats["total_shifted"] += res["shifted_rows"]

    # Verificación posterior de pico solar UTC por año para filas de relleno
    peaks_fg = {}
    for f in files:
        df = pd.read_parquet(f).reset_index()
        if "filled_from_gap_csv" not in df.columns:
            continue
        fg = df["filled_from_gap_csv"].fillna(False).astype(bool)
        sub = df[fg & df["solar_radiation"].notna() & (df["solar_radiation"] >= 0) & (df["solar_radiation"] < 1400)].copy()
        if len(sub) < 50:
            continue
        tcol = "tiempo_utc" if "tiempo_utc" in sub.columns else sub.columns[0]
        sub[tcol] = pd.to_datetime(sub[tcol], utc=True)
        for yr, g in sub.groupby(sub[tcol].dt.year):
            if len(g) >= 50:
                pk = int(g.groupby(g[tcol].dt.hour)["solar_radiation"].mean().idxmax())
                peaks_fg[(int(yr), pk)] = peaks_fg.get((int(yr), pk), 0) + 1

    print(f"✅ Resumen: {stats}")
    print(f"📊 Distribución post-fix de peak_hour_utc en bloques filled_from_gap_csv==True: {peaks_fg}")


if __name__ == "__main__":
    main()
