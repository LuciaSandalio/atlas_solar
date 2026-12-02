#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Comparación Cuantitativa del Atlas Solar Final: Antes vs Después de las Correcciones
====================================================================================
Compara las versiones previas (ESUN=663.274, clip 1.2, HH:00, sin fix -3h en gap CSV)
con la versión corregida definitiva (BRF κ₀/cosZ sin clip, HH:25/C1 +30 min, fix UTC -3h):

1. Climatología sexenal 2020-2025 (48.645 celdas provinciales interiores).
2. Series anuales individuales 2020..2025 y ciclo mensual medio.
3. Regionalización solar k=3 (R0 Sierras Altas, R1 Transición, R2 Llanura).
4. Mapa 2026 disponible (pre-C1 vs C1+HH:25) y métricas de validación horaria.

Salidas:
- results/comparacion_atlas_antes_vs_despues_resumen.csv
- results/comparacion_atlas_antes_vs_despues_anual.csv
- results/comparacion_atlas_antes_vs_despues.json
- reportes/figures/comparacion_atlas_antes_vs_despues.png
"""
import argparse
import json
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
READY_DIR = ROOT / "data" / "ready"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "reportes" / "figures"

MONTH_NAMES = [
    "Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio",
    "Julio", "Agosto", "Septiembre", "Octubre", "Noviembre", "Diciembre",
]


def _find_latest_archive() -> Path:
    cands = sorted(READY_DIR.glob("archive_pre_kappa0_*"))
    if not cands:
        raise FileNotFoundError("No se encontró directorio de respaldo archive_pre_kappa0_* en data/ready/")
    return cands[-1]


def _delta_row(category: str, metric: str, unit: str, old_vals: np.ndarray, new_vals: np.ndarray) -> dict:
    o = np.asarray(old_vals, dtype=np.float64)
    n = np.asarray(new_vals, dtype=np.float64)
    d = n - o
    o_m = float(np.nanmean(o))
    n_m = float(np.nanmean(n))
    d_m = float(np.nanmean(d))
    pct = 100.0 * d_m / o_m if abs(o_m) > 1e-9 else np.nan
    return {
        "category": category,
        "metric": metric,
        "unit": unit,
        "antes_mean": round(o_m, 2),
        "despues_mean": round(n_m, 2),
        "delta_mean": round(d_m, 2),
        "delta_pct": round(pct, 2) if np.isfinite(pct) else None,
        "delta_p10": round(float(np.nanpercentile(d, 10)), 2),
        "delta_median": round(float(np.nanmedian(d)), 2),
        "delta_p90": round(float(np.nanpercentile(d, 90)), 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-dir", type=Path, default=None)
    parser.add_argument("--new-dir", type=Path, default=READY_DIR / "atlas_definitivo_2km")
    args = parser.parse_args()

    old_dir = args.old_dir if args.old_dir is not None else _find_latest_archive()
    new_dir = args.new_dir
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df_old = pd.read_parquet(old_dir / "atlas_anual_2020_2025_medio.parquet").sort_values("cell_id").reset_index(drop=True)
    df_new = pd.read_parquet(new_dir / "atlas_anual_2020_2025_medio.parquet").sort_values("cell_id").reset_index(drop=True)
    c_old = pd.read_parquet(old_dir / "atlas_convergencia_temporal_6years.parquet").sort_values("cell_id").reset_index(drop=True)
    c_new = pd.read_parquet(new_dir / "atlas_convergencia_temporal_6years.parquet").sort_values("cell_id").reset_index(drop=True)
    prov = df_new["in_province"].to_numpy(dtype=bool)
    reg = df_new["region"].to_numpy()

    vars_6y = [
        ("ghi_anual_kwh_m2", "GHI Anual Medio (2020-2025)", "kWh/m²/año"),
        ("dni_anual_kwh_m2", "DNI Anual Medio (2020-2025)", "kWh/m²/año"),
        ("dhi_anual_kwh_m2", "DHI Anual Medio (2020-2025)", "kWh/m²/año"),
        ("poa_fijo_anual_kwh_m2", "POA Fijo 30° (2020-2025)", "kWh/m²/año"),
        ("poa_tracker_anual_kwh_m2", "POA Seguidor 1-Eje (2020-2025)", "kWh/m²/año"),
        ("yf_fixed_kwh_kwp", "Rendimiento Fijo Yf (2020-2025)", "kWh/kWp/año"),
        ("yf_tracker_kwh_kwp", "Rendimiento Seguidor Yf (2020-2025)", "kWh/kWp/año"),
    ]
    rows_summary = []
    for col, label, unit in vars_6y:
        if col in df_old.columns and col in df_new.columns:
            rows_summary.append(_delta_row("climatologia_6y", label, unit, df_old.loc[prov, col].to_numpy(), df_new.loc[prov, col].to_numpy()))
    rows_summary.append(_delta_row("climatologia_6y", "CV Interanual GHI (2020-2025)", "%", c_old.loc[prov, "cv_interanual_pct"].to_numpy(), c_new.loc[prov, "cv_interanual_pct"].to_numpy()))

    reg_names = {0: "R0 Sierras Altas", 1: "R1 Transicion/Piedemonte", 2: "R2 Llanura Pampeana"}
    for r_id, r_name in reg_names.items():
        m = prov & (reg == r_id)
        for col, prefix in [("ghi_anual_kwh_m2", "GHI"), ("dni_anual_kwh_m2", "DNI"), ("yf_tracker_kwh_kwp", "Yf_Tracker")]:
            rows_summary.append(_delta_row("region", f"{r_name} — {prefix}", "kWh/año", df_old.loc[m, col].to_numpy(), df_new.loc[m, col].to_numpy()))

    m_old = pd.read_parquet(old_dir / "atlas_promedios_mensuales_sexenal.parquet").sort_values("cell_id").reset_index(drop=True)
    m_new = pd.read_parquet(new_dir / "atlas_promedios_mensuales_sexenal.parquet").sort_values("cell_id").reset_index(drop=True)
    for m_name in MONTH_NAMES:
        rows_summary.append(_delta_row("ciclo_mensual_ghi", m_name, "kWh/m²/mes", m_old.loc[prov, m_name].to_numpy(), m_new.loc[prov, m_name].to_numpy()))

    annual_rows = []
    for y in range(2020, 2026):
        yo = pd.read_parquet(old_dir / f"atlas_anual_{y}.parquet").sort_values("cell_id").reset_index(drop=True)
        yn = pd.read_parquet(new_dir / f"atlas_anual_{y}.parquet").sort_values("cell_id").reset_index(drop=True)
        for col, label in [("ghi_kwh_m2", "GHI Anual"), ("dni_kwh_m2", "DNI Anual"), ("yf_tracker_kwh_kwp", "Yf Tracker Anual")]:
            r = _delta_row(f"anual_{y}", f"{y} — {label}", "kWh/año", yo.loc[prov, col].to_numpy(), yn.loc[prov, col].to_numpy())
            r["year"] = y
            annual_rows.append(r)

    # 2026 comparison (pre-fix vs post-fix C1+HH:25)
    pre26_path = RESULTS_DIR / "validation_2026_kappa0_report_pre_fix.json"
    post26_path = RESULTS_DIR / "validation_2026_kappa0_report.json"
    comp_2026 = {}
    if pre26_path.exists() and post26_path.exists():
        p_pre = json.loads(pre26_path.read_text())
        p_post = json.loads(post26_path.read_text())
        s_pre, s_post = p_pre.get("summary_2026", {}), p_post.get("summary_2026", {})
        for k, label, unit in [
            ("provincial_mean_ghi_acum_kwh_m2", "2026 GHI Acumulado (328d)", "kWh/m²"),
            ("provincial_mean_ghi_diario_kwh_m2", "2026 GHI Diario Medio", "kWh/m²/d"),
            ("provincial_mean_dni_diario_kwh_m2", "2026 DNI Diario Medio", "kWh/m²/d"),
            ("provincial_mean_yf_tracker_diario", "2026 Yf Tracker Diario", "kWh/kWp/d"),
        ]:
            if k in s_pre and k in s_post:
                rows_summary.append({
                    "category": "atlas_2026",
                    "metric": label,
                    "unit": unit,
                    "antes_mean": round(float(s_pre[k]), 3),
                    "despues_mean": round(float(s_post[k]), 3),
                    "delta_mean": round(float(s_post[k] - s_pre[k]), 3),
                    "delta_pct": round(100.0 * (s_post[k] - s_pre[k]) / s_pre[k], 2) if s_pre[k] else None,
                    "delta_p10": None, "delta_median": None, "delta_p90": None,
                })
        comp_2026 = {"pre_fix_summary": s_pre, "post_fix_summary": s_post, "pre_fix_val": p_pre.get("validation_overall"), "post_fix_val": p_post.get("validation_overall")}

    df_sum = pd.DataFrame(rows_summary)
    df_ann = pd.DataFrame(annual_rows)
    df_sum.to_csv(RESULTS_DIR / "comparacion_atlas_antes_vs_despues_resumen.csv", index=False)
    df_ann.to_csv(RESULTS_DIR / "comparacion_atlas_antes_vs_despues_anual.csv", index=False)

    val_hist_path = RESULTS_DIR / "validation_2020_2025_kappa0_report.json"
    val_hist = json.loads(val_hist_path.read_text()) if val_hist_path.exists() else {}
    out_json = {
        "old_archive": str(old_dir),
        "new_dir": str(new_dir),
        "summary_tables": rows_summary,
        "annual_tables": annual_rows,
        "comparison_2026": comp_2026,
        "validation_2020_2025_post_fix": val_hist,
    }
    (RESULTS_DIR / "comparacion_atlas_antes_vs_despues.json").write_text(json.dumps(out_json, indent=2) + "\n")

    # Figura comparativa de 4 paneles
    prov_bnd = gpd.read_file(ROOT / "data" / "cordoba_boundary.geojson")
    lons = df_new.loc[prov, "lon"].to_numpy()
    lats = df_new.loc[prov, "lat"].to_numpy()
    d_ghi = df_new.loc[prov, "ghi_anual_kwh_m2"].to_numpy() - df_old.loc[prov, "ghi_anual_kwh_m2"].to_numpy()
    d_dni = df_new.loc[prov, "dni_anual_kwh_m2"].to_numpy() - df_old.loc[prov, "dni_anual_kwh_m2"].to_numpy()

    fig, axes = plt.subplots(2, 2, figsize=(15, 11.5), dpi=200)
    lim_g = max(abs(np.nanpercentile(d_ghi, 2)), abs(np.nanpercentile(d_ghi, 98)), 50.0)
    sc0 = axes[0, 0].scatter(lons, lats, c=d_ghi, s=1.5, cmap="RdBu_r", vmin=-lim_g, vmax=lim_g, marker="s", linewidths=0)
    prov_bnd.boundary.plot(ax=axes[0, 0], color="#1f2937", linewidth=0.9)
    axes[0, 0].set_title(f"ΔGHI Anual Medio (Después − Antes)\nMedia Prov: {d_ghi.mean():+.1f} kWh/m²/año ({100*d_ghi.mean()/df_old.loc[prov, 'ghi_anual_kwh_m2'].mean():+.2f}%)", fontweight="bold")
    axes[0, 0].set_aspect("equal")
    plt.colorbar(sc0, ax=axes[0, 0], shrink=0.8)

    lim_d = max(abs(np.nanpercentile(d_dni, 2)), abs(np.nanpercentile(d_dni, 98)), 80.0)
    sc1 = axes[0, 1].scatter(lons, lats, c=d_dni, s=1.5, cmap="RdBu_r", vmin=-lim_d, vmax=lim_d, marker="s", linewidths=0)
    prov_bnd.boundary.plot(ax=axes[0, 1], color="#1f2937", linewidth=0.9)
    axes[0, 1].set_title(f"ΔDNI Anual Medio (Después − Antes)\nMedia Prov: {d_dni.mean():+.1f} kWh/m²/año ({100*d_dni.mean()/df_old.loc[prov, 'dni_anual_kwh_m2'].mean():+.2f}%)", fontweight="bold")
    axes[0, 1].set_aspect("equal")
    plt.colorbar(sc1, ax=axes[0, 1], shrink=0.8)

    # Panel 3: Ciclo mensual Before vs After
    mo_old = [m_old.loc[prov, m].mean() for m in MONTH_NAMES]
    mo_new = [m_new.loc[prov, m].mean() for m in MONTH_NAMES]
    x_m = np.arange(12)
    axes[1, 0].plot(x_m, mo_old, "o--", color="#64748b", label="Antes (ESUN=663 / HH:00)", linewidth=2)
    axes[1, 0].plot(x_m, mo_new, "s-", color="#dc2626", label="Después (κ₀/cosZ + HH:25 C1)", linewidth=2.2)
    axes[1, 0].set_xticks(x_m)
    axes[1, 0].set_xticklabels([m[:3] for m in MONTH_NAMES])
    axes[1, 0].set_ylabel("GHI Mensual (kWh/m²/mes)")
    axes[1, 0].set_title("Ciclo Mensual Provincial 2020–2025", fontweight="bold")
    axes[1, 0].grid(alpha=0.25)
    axes[1, 0].legend()

    # Panel 4: Series Anuales GHI Before vs After
    ann_ghi = df_ann[df_ann["metric"].str.contains("GHI Anual")].sort_values("year")
    x_y = np.arange(len(ann_ghi))
    w = 0.36
    axes[1, 1].bar(x_y - w / 2, ann_ghi["antes_mean"], width=w, color="#94a3b8", label="Antes")
    axes[1, 1].bar(x_y + w / 2, ann_ghi["despues_mean"], width=w, color="#ea580c", label="Después")
    axes[1, 1].set_xticks(x_y)
    axes[1, 1].set_xticklabels(ann_ghi["year"].astype(str))
    axes[1, 1].set_ylim(min(ann_ghi["antes_mean"].min(), ann_ghi["despues_mean"].min()) * 0.9, max(ann_ghi["antes_mean"].max(), ann_ghi["despues_mean"].max()) * 1.05)
    axes[1, 1].set_ylabel("GHI Anual Medio (kWh/m²/año)")
    axes[1, 1].set_title("Serie Interanual Provincial (2020–2025)", fontweight="bold")
    axes[1, 1].grid(axis="y", alpha=0.25)
    axes[1, 1].legend()

    fig.suptitle("Impacto de las Correcciones Radiométricas y Temporales (κ₀/cosZ + HH:25 + Fix -3h UTC)", fontsize=14, weight="bold")
    plt.tight_layout()
    fig_path = FIG_DIR / "comparacion_atlas_antes_vs_despues.png"
    plt.savefig(fig_path, dpi=200)
    plt.close(fig)

    print("\n=== COMPARACIÓN CLIMATOLOGÍA 2020-2025 (ANTES vs DESPUÉS) ===")
    print(df_sum[df_sum["category"].isin(["climatologia_6y", "region", "atlas_2026"])].to_string(index=False))
    print("\n=== COMPARACIÓN ANUAL (2020-2025) ===")
    print(df_ann[df_ann["metric"].str.contains("GHI Anual")].to_string(index=False))
    print(f"\n✅ Figura y reportes guardados:\n  - {fig_path}\n  - {RESULTS_DIR / 'comparacion_atlas_antes_vs_despues_resumen.csv'}")


if __name__ == "__main__":
    main()
