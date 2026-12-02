#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Descarga el catálogo de estaciones desde la API BHDM y genera un CSV/Parquet
con nombre, latitud, longitud y altitud (elevación), leyendo credenciales
desde ~/.config/ohmc/credenciales.env.
"""

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

CREDENTIALS_FILE = Path(os.getenv("BHDM_SECRETS_FILE", str(Path.home() / ".config/ohmc/credenciales.env")))
load_dotenv(dotenv_path=CREDENTIALS_FILE, override=False)

import pandas as pd
import requests


BASE_URL = os.getenv("BHDM_BASE_URL", "https://estaciones-beta.ohmc.com.ar/api/v1").rstrip("/")
API_KEY = os.getenv("BHDM_API_KEY", "")
EMAIL = os.getenv("BHDM_EMAIL", "")
PASSWORD = os.getenv("BHDM_PASSWORD", "")

PAGE_SIZE = 200
FILTROS = {}


def obtener_headers_auth(session: requests.Session) -> dict:
    """Devuelve los headers de autenticación, usando API Key o login JWT."""
    if EMAIL and PASSWORD:
        resp = session.post(
            f"{BASE_URL}/auth/login",
            json={"email": EMAIL, "password": PASSWORD},
            timeout=30,
        )
        resp.raise_for_status()
        token = resp.json()["access_token"]
        return {"Authorization": f"Bearer {token}"}

    if API_KEY:
        return {"X-API-Key": API_KEY}

    raise RuntimeError(
        "Faltan credenciales en ~/.config/ohmc/credenciales.env: agregá BHDM_EMAIL y BHDM_PASSWORD, o BHDM_API_KEY."
    )


def descargar_todas_las_estaciones() -> list[dict]:
    """Recorre la paginación de /estaciones y devuelve todos los registros."""
    session = requests.Session()
    headers = obtener_headers_auth(session)
    session.headers.update(headers)

    todas = []
    page = 1

    while True:
        params = {"page": page, "page_size": PAGE_SIZE, **FILTROS}
        resp = session.get(f"{BASE_URL}/estaciones", params=params, timeout=30)
        resp.raise_for_status()
        payload = resp.json()

        registros = payload.get("data", [])
        if not registros:
            break

        todas.extend(registros)
        print(f"Página {page}: {len(registros)} estaciones (acumulado: {len(todas)})")

        if len(registros) < PAGE_SIZE:
            break

        page += 1

    return todas


def construir_tabla(estaciones: list[dict]) -> pd.DataFrame:
    """Extrae nombre, latitud, longitud y altitud de cada estación."""
    filas = []
    for est in estaciones:
        geom = est.get("geom") or {}
        coords = geom.get("coordinates") or [None, None]
        lon, lat = (coords + [None, None])[:2]

        filas.append(
            {
                "station_id": est.get("station_id"),
                "uid": est.get("uid"),
                "nombre": est.get("nombre"),
                "latitud": lat,
                "longitud": lon,
                "altitud_m": est.get("altitud_m"),
            }
        )

    return pd.DataFrame(filas)


def guardar(df: pd.DataFrame, output_basename: Path, output_format: str) -> None:
    output_basename.parent.mkdir(parents=True, exist_ok=True)
    if output_format in ("csv", "both"):
        ruta_csv = output_basename.with_suffix(".csv")
        df.to_csv(ruta_csv, index=False, encoding="utf-8-sig")
        print(f"CSV guardado en: {ruta_csv}")

    if output_format in ("parquet", "both"):
        ruta_pq = output_basename.with_suffix(".parquet")
        df.to_parquet(ruta_pq, index=False)
        print(f"Parquet guardado en: {ruta_pq}")


def main():
    parser = argparse.ArgumentParser(description="Descarga el catálogo de estaciones BHDM.")
    parser.add_argument("--output-basename", default="data/raw/aws/estaciones_lat_lon_bhdm", help="Ruta base sin extensión.")
    parser.add_argument("--format", default="both", choices=("csv", "parquet", "both"))
    args = parser.parse_args()

    if not API_KEY and not (EMAIL and PASSWORD):
        print(
            "ERROR: faltan credenciales en ~/.config/ohmc/credenciales.env (BHDM_EMAIL y BHDM_PASSWORD, o BHDM_API_KEY).",
            file=sys.stderr,
        )
        sys.exit(1)

    estaciones = descargar_todas_las_estaciones()
    print(f"\nTotal de estaciones descargadas: {len(estaciones)}")

    df = construir_tabla(estaciones)
    print(df.head())

    guardar(df, Path(args.output_basename), args.format)


if __name__ == "__main__":
    main()
