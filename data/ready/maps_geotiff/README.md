# Catálogo Cartográfico Oficial de Rásters GeoTIFF (COG)
## Atlas Solar de la Provincia de Córdoba (Convenio ATLAS II)

**Instituciones ejecutoras:** Facultad de Ciencias Exactas, Físicas y Naturales (FCEFyN — UNC) y Observatorio Hidro-Meteorológico de Córdoba (OHMC).

**Periodo Climatológico:** 2020–2025 (Sexenal, 6 años completos).
**Resolución Espacial:** 2,0 km × 2,0 km (0.018° × 0.018° angular, 48.645 celdas provinciales interiores).
**Sistema de Referencia Espacial:** EPSG:4326 (WGS 84).
**Formato de Almacenamiento:** Cloud-Optimized GeoTIFF (COG) con compresión interna DEFLATE sin pérdida, teselas (*tiles*) de 128×128 píxeles y pirámides multinivel (*overviews*) de 2, 4 y 8.
**Valor de No-Dato (*NoData*):** `-9999.0`.

---

## Organización de Carpetas Temáticas

Para facilitar la búsqueda y uso por parte de usuarios externos (organismos públicos, desarrolladores de proyectos fotovoltaicos, consultoras y la comunidad científica), los productos ráster están organizados en las siguientes carpetas estructuradas:

```
maps_geotiff/
│
├── 01_recurso_solar_multianual/          -> GHI, DNI, DHI anual medio y Horas Sol Pico (HSP)
├── 02_potencial_fotovoltaico_multianual/ -> POA Fijo 30°, POA Seguidor 1-eje, Yf, CF y Ganancia Tracker
├── 03_ciclo_mensual_multianual/         -> 12 capas mensuales (Enero a Diciembre) en kWh/m²/mes
├── 04_series_anuales_individuales/      -> Series completas año por año (2020 a 2025) en subcarpetas
├── 05_variabilidad_y_convergencia/      -> Coeficiente de variación CV (%) y sensibilidades Delta_2 a Delta_6
├── 06_regionalizacion_y_zonas_homogeneas/ -> Clasificación de zonas solares homogéneas (k=3)
└── 00_archivo_historico_previo/         -> Respaldo de versiones intermedias y preliminares históricas
```

## Resumen Rápido de Variables Principales (Climatología Sexenal 2020–2025)

| Variable | Unidad | Media Prov. | Rango Min – Max | Ruta Relativa |
| :--- | :--- | :--- | :--- | :--- |
| **GHI Anual** | kWh/m²/año | 1788.4 | 1178.1 – 1962.9 | `01_recurso_solar_multianual/cordoba_ghi_anual_medio_2020_2025_2km_cog.tif` |
| **DNI Anual** | kWh/m²/año | 1707.3 | 428.2 – 2038.2 | `01_recurso_solar_multianual/cordoba_dni_anual_medio_2020_2025_2km_cog.tif` |
| **DHI Anual** | kWh/m²/año | 665.1 | 616.5 – 935.9 | `01_recurso_solar_multianual/cordoba_dhi_anual_medio_2020_2025_2km_cog.tif` |
| **HSP Diaria** | HSP/día | 4.90 | 3.23 – 5.37 | `01_recurso_solar_multianual/cordoba_psh_anual_medio_2020_2025_2km_cog.tif` |
| **POA Fijo 30°** | kWh/m²/año | 2006.6 | 1157.7 – 2204.2 | `02_potencial_fotovoltaico_multianual/cordoba_poa_fijo_anual_medio_2020_2025_2km_cog.tif` |
| **POA Seguidor** | kWh/m²/año | 2263.9 | 1285.3 – 2524.9 | `02_potencial_fotovoltaico_multianual/cordoba_poa_tracker_anual_medio_2020_2025_2km_cog.tif` |
| **$Y_f$ Fijo** | kWh/kWp/año | 1636.0 | 961.9 – 1791.3 | `02_potencial_fotovoltaico_multianual/cordoba_yf_fijo_anual_medio_2020_2025_2km_cog.tif` |
| **$Y_f$ Seguidor** | kWh/kWp/año | 1832.5 | 1061.5 – 2035.1 | `02_potencial_fotovoltaico_multianual/cordoba_yf_tracker_anual_medio_2020_2025_2km_cog.tif` |
| **CF Fijo** | % | 18.66% | 10.97% – 20.43% | `02_potencial_fotovoltaico_multianual/cordoba_cf_fijo_anual_medio_2020_2025_2km_cog.tif` |
| **CF Seguidor** | % | 20.90% | 12.11% – 23.22% | `02_potencial_fotovoltaico_multianual/cordoba_cf_tracker_anual_medio_2020_2025_2km_cog.tif` |
| **Ganancia Seguidor** | % | 11.99% | 7.75% – 15.28% | `02_potencial_fotovoltaico_multianual/cordoba_ganancia_tracker_anual_medio_2020_2025_2km_cog.tif` |
| **CV Interanual** | % | 2.32% | 0.34% – 12.30% | `05_variabilidad_y_convergencia/cordoba_cv_interanual_2020_2025_2km_cog.tif` |

## Uso en Software SIG (QGIS, ArcGIS, Python, R)
Todos los archivos son rásters georreferenciados estándar EPSG:4326. Pueden arrastrarse directamente a la vista de QGIS o ArcGIS. Debido a las pirámides COG internas, el renderizado es instantáneo incluso con zoom interactivo.
