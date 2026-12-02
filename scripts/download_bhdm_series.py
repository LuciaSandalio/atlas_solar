#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Descarga series temporales desde la API BHDM (OHMC) leyendo credenciales desde
~/.config/ohmc/credenciales.env (o BHDM_SECRETS_FILE).
"""

import argparse
import json
import os
import pickle
import re
import time
import unicodedata
from pathlib import Path

from dotenv import load_dotenv

# Credenciales fuera del proyecto; nunca guardar claves dentro del código.
CREDENTIALS_FILE = Path(os.getenv("BHDM_SECRETS_FILE", str(Path.home() / ".config/ohmc/credenciales.env")))
load_dotenv(dotenv_path=CREDENTIALS_FILE, override=False)

import pandas as pd
import requests


# ============== CONFIGURACION ==============
BASE_URL = os.getenv("BHDM_BASE_URL", "https://estaciones-beta.ohmc.com.ar/api/v1").rstrip("/")
OPENAPI_SPEC = Path(os.getenv("BHDM_OPENAPI_SPEC", "descarga_estaciones_beta.json"))
OUTPUT_DIR = Path(os.getenv("BHDM_OUTPUT_DIR", "data/raw/aws/bhdm_2026"))
AVAILABILITY_CSV = Path(os.getenv("BHDM_AVAILABILITY_CSV", "station_first_last_dates.csv"))

DEFAULT_START = os.getenv("BHDM_START_DATE")
DEFAULT_END = os.getenv("BHDM_END_DATE")
PAGE_LIMIT = int(os.getenv("BHDM_PAGE_LIMIT", "5000"))
CHUNK_MONTHS = int(os.getenv("BHDM_CHUNK_MONTHS", "2"))
REQUEST_PAUSE_SECONDS = float(os.getenv("BHDM_REQUEST_PAUSE_SECONDS", "0.1"))
MAX_REINTENTOS = int(os.getenv("BHDM_MAX_REINTENTOS", "5"))
RETRY_STATUS_CODES = {404, 429, 502, 503, 504}

API_KEY = os.getenv("BHDM_API_KEY", "")
CREDENTIALS = {
    "email": os.getenv("BHDM_EMAIL", ""),
    "password": os.getenv("BHDM_PASSWORD", ""),
}


# ============== UTILIDADES ==============
def slugify(value):
    value = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii")
    value = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()
    return value or "sin_nombre"


def normalize_text(value):
    value = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def to_iso_utc(value):
    ts = pd.to_datetime(value, utc=True)
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def generar_rangos(inicio, fin, months=1):
    current = pd.to_datetime(inicio, utc=True)
    end = pd.to_datetime(fin, utc=True)

    while current < end:
        next_date = current + pd.DateOffset(months=months)
        yield current, min(next_date, end)
        current = next_date


def cargar_openapi_spec(path=OPENAPI_SPEC):
    if not path.exists():
        print(f"  Aviso: no se encontro {path}; continuo sin validar el contrato local.")
        return None

    with path.open(encoding="utf-8") as f:
        spec = json.load(f)

    required_paths = {
        "/api/v1/auth/login",
        "/api/v1/variables",
        "/api/v1/estaciones",
        "/api/v1/mediciones",
        "/api/v1/exportaciones/rango-disponible",
    }
    missing = required_paths - set(spec.get("paths", {}))
    if missing:
        raise RuntimeError(f"El OpenAPI beta no contiene endpoints esperados: {sorted(missing)}")

    return spec


def cargar_rangos_disponibilidad(path=AVAILABILITY_CSV):
    if not path.exists():
        print(f"  Aviso: no se encontro {path}; usare el rango global de la API.")
        return {}

    df = pd.read_csv(path)
    df = df[df["Station name"].astype(str).str.strip() != "---"].copy()
    df["station_name_key"] = df["Station name"].map(normalize_text)
    df["station_name_exact"] = df["Station name"].astype(str).str.strip()
    df["First date"] = pd.to_datetime(df["First date"], utc=True, errors="coerce")
    df["Last date"] = pd.to_datetime(df["Last date"], utc=True, errors="coerce")
    df = df.dropna(subset=["station_name_key", "First date", "Last date"])

    exact = {}
    normalized = {}
    for _, row in df.iterrows():
        rango = (row["First date"], row["Last date"])
        exact[row["station_name_exact"]] = rango
        normalized.setdefault(row["station_name_key"], []).append(
            (row["station_name_exact"], rango)
        )

    return {"exact": exact, "normalized": normalized}


def buscar_rango_estacion(station, rangos_disponibilidad):
    station_name = str(station.get("nombre", "")).strip()
    exact = rangos_disponibilidad.get("exact", {})
    normalized = rangos_disponibilidad.get("normalized", {})

    if station_name in exact:
        return exact[station_name]

    station_key = normalize_text(station_name)
    matches = normalized.get(station_key, [])
    if len(matches) == 1:
        return matches[0][1]
    if len(matches) > 1:
        print(
            f"  Aviso: hay {len(matches)} rangos posibles para {station_name}; "
            "uso el que termina mas tarde."
        )
        return max(matches, key=lambda item: item[1][1])[1]

    for available_key, available_matches in normalized.items():
        if station_key and (station_key in available_key or available_key in station_key):
            return max(available_matches, key=lambda item: item[1][1])[1]

    return None


def response_data(payload):
    if isinstance(payload, dict):
        return payload.get("data", [])
    if isinstance(payload, list):
        return payload
    return []


def check_response(response, context):
    if response.status_code < 400:
        return

    detail = response.text[:500]
    raise RuntimeError(f"{context}: HTTP {response.status_code} - {detail}")


# ============== CLIENTE API BETA ==============
def crear_sesion():
    session = requests.Session()

    if CREDENTIALS["email"] and CREDENTIALS["password"]:
        print("  Autenticando con /auth/login...")
        response = session.post(f"{BASE_URL}/auth/login", json=CREDENTIALS, timeout=60)
        check_response(response, "Autenticacion beta")
        token = response.json()["access_token"]
        session.headers.update({"Authorization": f"Bearer {token}"})
        print("  Token Bearer obtenido.")
    elif API_KEY:
        session.headers.update({"X-API-Key": API_KEY})
        print("  Usando X-API-Key.")
    else:
        raise RuntimeError(
            "Faltan credenciales en ~/.config/ohmc/credenciales.env "
            "(BHDM_EMAIL/BHDM_PASSWORD o BHDM_API_KEY)."
        )

    session.headers.update({"Accept": "application/json"})
    return session


def get_json(session, path, params=None, max_reintentos=MAX_REINTENTOS):
    url = f"{BASE_URL}{path}"

    for intento in range(max_reintentos):
        response = session.get(url, params=params, timeout=90)

        if response.status_code in RETRY_STATUS_CODES and intento < max_reintentos - 1:
            wait_time = min(60, (intento + 1) * 10)
            print(f"    HTTP {response.status_code}; reintento en {wait_time}s...")
            time.sleep(wait_time)
            continue

        check_response(response, f"GET {path}")
        return response.json()

    raise RuntimeError(f"No se pudo completar GET {path}")


# ============== CATALOGOS ==============
def listar_todas_las_estaciones(session, page_size=200):
    estaciones = []
    page = 1

    while True:
        payload = get_json(session, "/estaciones", params={"page": page, "page_size": page_size})
        data = response_data(payload)
        estaciones.extend(data)

        total = int(payload.get("count", len(estaciones))) if isinstance(payload, dict) else len(estaciones)
        if len(estaciones) >= total or not data:
            break
        page += 1

    return estaciones


def buscar_variables(session, variable_name=None, variable_id=None, exact_only=False):
    payload = get_json(session, "/variables", params={"activa": "true"})
    variables = response_data(payload)

    if variable_id is not None:
        return [
            v for v in variables
            if str(v.get("variable_id")) == str(variable_id)
        ]

    if variable_name is None:
        return variables

    query = normalize_text(variable_name)
    exact_matches = []
    partial_matches = []

    for variable in variables:
        campos_nombre = [
            variable.get("nombre"),
            variable.get("tipo_variable_nombre"),
            variable.get("descripcion"),
        ]
        normalizados = [normalize_text(campo) for campo in campos_nombre if campo]

        if any(campo == query for campo in normalizados):
            exact_matches.append(variable)
        elif not exact_only and any(query in campo or campo in query for campo in normalizados):
            partial_matches.append(variable)

    if exact_matches:
        return exact_matches
    return partial_matches


def listar_variables(session, variable_name=None, variable_id=None):
    return buscar_variables(session, variable_name=variable_name, variable_id=variable_id)


def rango_disponible(session):
    if DEFAULT_START and DEFAULT_END:
        return DEFAULT_START, DEFAULT_END

    payload = get_json(session, "/exportaciones/rango-disponible")
    start = DEFAULT_START or payload["min"]
    end = DEFAULT_END or payload["max"]
    return start, end


# ============== DESCARGA Y DATAFRAMES ==============
def descargar_mediciones(session, station_id, variable_id, inicio, fin, chunk_months=CHUNK_MONTHS, page_limit=PAGE_LIMIT):
    registros = []

    for chunk_start, chunk_end in generar_rangos(inicio, fin, months=chunk_months):
        cursor = None

        while True:
            params = {
                "start": to_iso_utc(chunk_start),
                "end": to_iso_utc(chunk_end),
                "station_id": station_id,
                "variable_id": variable_id,
                "limit": page_limit,
            }
            if cursor:
                params["cursor"] = cursor

            payload = get_json(session, "/mediciones", params=params)
            data = response_data(payload)
            registros.extend(data)

            meta = payload.get("meta", {}) if isinstance(payload, dict) else {}
            if not meta.get("has_more"):
                break

            cursor = meta.get("next_cursor")
            if not cursor:
                break

            time.sleep(REQUEST_PAUSE_SECONDS)

        print(
            f"    {chunk_start:%Y-%m-%d} -> {chunk_end:%Y-%m-%d}: "
            f"{len(registros)} registros acumulados"
        )
        time.sleep(REQUEST_PAUSE_SECONDS)

    return registros


def dataframe_variable(registros, station, variable, variable_name=None):
    variable_label = variable_name
    if not variable_label and isinstance(variable, dict):
        variable_label = (
            variable.get("nombre")
            or variable.get("tipo_variable_nombre")
            or variable.get("descripcion")
            or variable.get("variable_id")
        )
    column_name = slugify(variable_label or "valor")

    if not registros:
        return pd.DataFrame(
            columns=[
                "tiempo_utc",
                column_name,
                "station_id",
                "station_uid",
                "station_name",
                "variable_id",
                "variable_nombre",
                "unidades",
            ]
        )

    df = pd.DataFrame(registros)

    timestamp_col = "tiempo_utc" if "tiempo_utc" in df.columns else "valida_en"
    value_col = "valor" if "valor" in df.columns else "valor_escalar"

    salida = pd.DataFrame(
        {
            "tiempo_utc": pd.to_datetime(df[timestamp_col], utc=True),
            column_name: pd.to_numeric(df[value_col], errors="coerce"),
            "station_id": station["station_id"],
            "station_uid": station.get("uid"),
            "station_name": station.get("nombre"),
            "variable_id": variable["variable_id"],
            "variable_nombre": variable.get("nombre"),
            "unidades": variable.get("unidades") or variable.get("unidad"),
        }
    )
    salida = salida.dropna(subset=["tiempo_utc"]).sort_values("tiempo_utc")
    salida = salida.drop_duplicates(subset=["tiempo_utc", "station_id", "variable_id"])
    return salida.reset_index(drop=True)


def parquet_path(station, output_dir=OUTPUT_DIR, variable_name=None):
    output_dir = Path(output_dir)
    station_id = station["station_id"]
    station_name = slugify(station.get("nombre", station_id))
    return output_dir / f"{station_id}_{station_name}_{slugify(variable_name or 'variable')}.parquet"


def guardar_dataframe(df, station, output_dir=OUTPUT_DIR, variable_name=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    archivo = parquet_path(station, output_dir=output_dir, variable_name=variable_name)
    df.to_parquet(archivo, index=False)
    return archivo


def guardar_parquet(df, station, output_dir=OUTPUT_DIR, variable_name=None):
    return guardar_dataframe(df, station, output_dir=output_dir, variable_name=variable_name)


def parse_station_ids(station_ids):
    if not station_ids:
        return []

    parsed_ids = []
    for raw_value in str(station_ids).split(","):
        value = raw_value.strip()
        if not value:
            continue
        try:
            parsed_ids.append(int(value))
        except ValueError:
            parsed_ids.append(value)
    return parsed_ids


def load_station_ids_from_file(stations_file):
    if not stations_file:
        return []

    path = Path(stations_file)
    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo de estaciones: {path}")

    df = pd.read_csv(path)

    station_column = None
    for candidate in ["station_id", "stationid", "id", "ID", "estacion_id", "estacion"]:
        if candidate in df.columns:
            station_column = candidate
            break

    if station_column is None:
        raise ValueError(f"El archivo {path} no contiene ninguna columna de station_id reconocida")

    return [
        int(value) if str(value).strip().isdigit() else str(value).strip()
        for value in df[station_column].dropna()
    ]


def buscar_estaciones(
    session,
    variable_name=None,
    variable_id=None,
    station_ids=None,
    stations_file=None,
):
    estaciones = listar_todas_las_estaciones(session)
    estaciones_por_id = {
        estacion["station_id"]: estacion
        for estacion in estaciones
        if estacion.get("station_id") is not None
    }

    variables = buscar_variables(
        session,
        variable_name=variable_name,
        variable_id=variable_id,
    )
    variables_por_estacion = {}
    for variable in variables:
        station_id = variable.get("station_id")
        if station_id is None:
            continue
        variables_por_estacion.setdefault(station_id, []).append(variable)

    if station_ids or stations_file:
        selected_ids = []
        if station_ids:
            selected_ids.extend(station_ids)
        if stations_file:
            selected_ids.extend(load_station_ids_from_file(stations_file))

        estaciones_seleccionadas = []
        for station_id in selected_ids:
            if station_id in variables_por_estacion:
                estaciones_seleccionadas.append(
                    estaciones_por_id.get(station_id, {"station_id": station_id, "nombre": f"station_{station_id}"})
                )
            else:
                print(f"  Aviso: la estacion {station_id} no tiene la variable {variable_name}; se omite.")
        return estaciones_seleccionadas, variables_por_estacion

    estaciones_filtradas = [
        estaciones_por_id.get(station_id, {"station_id": station_id, "nombre": f"station_{station_id}"})
        for station_id in sorted(variables_por_estacion)
    ]
    return estaciones_filtradas, variables_por_estacion


def descargar_todo(
    start=None,
    end=None,
    output_dir=OUTPUT_DIR,
    limit_stations=None,
    availability_csv=AVAILABILITY_CSV,
    overwrite=False,
    variable=None,
    station_ids=None,
    stations_file=None,
    chunk_months=CHUNK_MONTHS,
    page_limit=PAGE_LIMIT,
    pickle=False,
):
    return descargar_series(
        variable=variable,
        station_ids=station_ids,
        start=start,
        end=end,
        output_dir=output_dir,
        overwrite=overwrite,
        stations_file=stations_file,
        availability_csv=availability_csv,
        chunk_months=chunk_months,
        page_limit=page_limit,
        pickle=pickle,
        station_limit=limit_stations,
    )


def descargar_series(
    variable=None,
    variable_id=None,
    station_ids=None,
    start=None,
    end=None,
    output_dir=OUTPUT_DIR,
    overwrite=False,
    stations_file=None,
    availability_csv=AVAILABILITY_CSV,
    chunk_months=CHUNK_MONTHS,
    page_limit=PAGE_LIMIT,
    pickle=False,
    station_limit=None,
):
    output_dir = Path(output_dir)
    availability_csv = Path(availability_csv)

    variable_label = variable or (f"variable_id={variable_id}" if variable_id is not None else "variable")

    print("=" * 72)
    print(f"DESCARGA AUTOMATICA BHDM BETA - {variable_label}")
    print("=" * 72)

    print("\n[1/5] Validando contrato beta local...")
    cargar_openapi_spec()

    print("\n[2/5] Preparando sesion...")
    session = crear_sesion()

    print(f"\n[3/5] Buscando variables {variable_label}...")
    variables = buscar_variables(
        session,
        variable_name=variable,
        variable_id=variable_id,
    )
    print(f"  Variables encontradas: {len(variables)}")
    if not variables:
        raise RuntimeError(f"No encontre variables compatibles con {variable_label}.")

    print("\n[4/5] Buscando estaciones...")
    estaciones, variables_por_estacion = buscar_estaciones(
        session,
        variable_name=variable,
        variable_id=variable_id,
        station_ids=station_ids,
        stations_file=stations_file,
    )
    if station_limit is not None and station_limit > 0:
        estaciones = estaciones[:station_limit]
    print(f"  Estaciones para {variable_label}: {len(estaciones)}")

    print("\n[5/5] Definiendo rangos temporales...")
    inicio_global, fin_global = start or DEFAULT_START, end or DEFAULT_END
    usar_rango_por_estacion = not inicio_global and not fin_global
    rangos_disponibilidad = {}

    if usar_rango_por_estacion:
        rangos_disponibilidad = cargar_rangos_disponibilidad(availability_csv)
        rangos_count = len(rangos_disponibilidad.get("exact", {}))
        print(f"  Rangos por estacion cargados: {rangos_count}")
        if not rangos_disponibilidad:
            inicio_global, fin_global = rango_disponible(session)
            print(f"  Rango global API: {inicio_global} -> {fin_global}")
    else:
        if not inicio_global or not fin_global:
            inicio_global, fin_global = rango_disponible(session)
        print(f"  Rango global solicitado: {inicio_global} -> {fin_global}")

    print("\n[6/6] Descargando series y guardando parquet...")
    archivos = []
    errores = []
    output_variable_name = variable or "variable"

    for i, station in enumerate(estaciones, start=1):
        station_id = station["station_id"]
        nombre = station.get("nombre", f"station_{station_id}")
        variable_def = variables_por_estacion.get(station_id, [None])[0]
        if variable_def is None:
            print(f"  Omitiendo {nombre}; no tiene la variable {variable_label}")
            continue

        output_variable_name = variable or variable_def.get("nombre") or f"variable_id_{variable_id}"
        archivo = parquet_path(station, output_dir=output_dir, variable_name=output_variable_name)
        print(f"\n[{i}/{len(estaciones)}] {nombre} | station_id={station_id} | variable_id={variable_def['variable_id']}")
        if archivo.exists() and not overwrite:
            archivos.append(archivo)
            print(f"  Ya existe, salteo: {archivo}")
            continue

        try:
            inicio, fin = inicio_global, fin_global
            if usar_rango_por_estacion and rangos_disponibilidad:
                rango_estacion = buscar_rango_estacion(station, rangos_disponibilidad)
                if not rango_estacion:
                    raise RuntimeError(f"No encontre rango de disponibilidad para {nombre}")
                inicio, fin = rango_estacion

            print(f"  Rango estacion: {to_iso_utc(inicio)} -> {to_iso_utc(fin)}")
            registros = descargar_mediciones(
                session,
                station_id,
                variable_def["variable_id"],
                inicio,
                fin,
                chunk_months=chunk_months,
                page_limit=page_limit,
            )
            df = dataframe_variable(registros, station, variable_def, output_variable_name)

            if df.empty:
                print("  Sin datos para este rango.")
                continue

            archivo = guardar_dataframe(df, station, output_dir=output_dir, variable_name=output_variable_name)
            archivos.append(archivo)
            print(f"  OK: {len(df)} filas -> {archivo}")
        except Exception as exc:
            errores.append({"station_id": station_id, "nombre": nombre, "error": str(exc)})
            print(f"  ERROR: {exc}")

    print("\n" + "=" * 72)
    print("RESUMEN")
    print("=" * 72)
    print(f"Parquets generados: {len(archivos)}")
    print(f"Errores: {len(errores)}")
    print(f"Directorio: {output_dir}")

    if errores:
        errores_path = output_dir / f"errores_descarga_{slugify(variable_label)}.json"
        output_dir.mkdir(parents=True, exist_ok=True)
        errores_path.write_text(json.dumps(errores, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Detalle de errores: {errores_path}")

    if pickle:
        pickle_file = guardar_diccionario_pickle(output_dir, variable_name=output_variable_name)
        print(f"Pickle generado: {pickle_file}")

    return archivos, errores


# ============== PICKLE FUTURO ==============
def cargar_series_parquet(output_dir=OUTPUT_DIR, variable_name=None):
    output_dir = Path(output_dir)
    series = {}
    pattern = f"*_{slugify(variable_name)}.parquet" if variable_name else "*.parquet"
    for path in sorted(output_dir.glob(pattern)):
        station_id = path.name.split("_", 1)[0]
        series[station_id] = pd.read_parquet(path)
    return series


def guardar_diccionario_pickle(output_dir=OUTPUT_DIR, pickle_path=None, variable_name=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pickle_path = Path(pickle_path or output_dir / f"series_{slugify(variable_name or 'variable')}.pickle")

    series = cargar_series_parquet(output_dir, variable_name=variable_name)
    with pickle_path.open("wb") as f:
        pickle.dump(series, f, protocol=pickle.HIGHEST_PROTOCOL)

    return pickle_path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Descarga series temporales desde BHDM beta y guarda un parquet por estacion.")
    parser.add_argument("--variable", default=os.getenv("BHDM_VARIABLE_NAME"), help="Variable a descargar desde la API.")
    parser.add_argument("--station-ids", help="IDs de estaciones separados por comas. Ej: 10,25,87")
    parser.add_argument("--stations-file", help="CSV con una columna station_id")
    parser.add_argument("--start", help="Inicio ISO 8601. Ej: 2024-01-01T00:00:00Z")
    parser.add_argument("--end", help="Fin ISO 8601. Ej: 2025-01-01T00:00:00Z")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR), help="Directorio de salida parquet.")
    parser.add_argument(
        "--availability-csv",
        default=str(AVAILABILITY_CSV),
        help="CSV con Station name, First date y Last date para rangos dinamicos por estacion.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Redescarga estaciones aunque el parquet de salida ya exista.")
    parser.add_argument("--pickle", action="store_true", help="Ademas arma un diccionario station_id -> DataFrame y lo guarda en pickle.")
    parser.add_argument("--chunk-months", type=int, default=CHUNK_MONTHS, help="Tamanio de cada chunk en meses.")
    parser.add_argument("--page-limit", type=int, default=PAGE_LIMIT, help="Limite de resultados por pagina.")
    parser.add_argument("--limit-stations", type=int, help="Limita estaciones para pruebas (compatibilidad).")
    parser.add_argument("--variable-id", type=int, help="ID de la variable a descargar.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out_dir = Path(args.output_dir)
    station_ids = parse_station_ids(args.station_ids)
    descargar_series(
        variable=args.variable,
        variable_id=args.variable_id,
        station_ids=station_ids,
        start=args.start,
        end=args.end,
        output_dir=out_dir,
        overwrite=args.overwrite,
        stations_file=args.stations_file,
        availability_csv=args.availability_csv,
        chunk_months=args.chunk_months,
        page_limit=args.page_limit,
        pickle=args.pickle,
        station_limit=args.limit_stations,
    )


if __name__ == "__main__":
    main()
