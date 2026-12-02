# 01 — Recurso Solar Multianual (2020–2025)

Contiene los mapas ráster en formato Cloud-Optimized GeoTIFF (COG) de los componentes fundamentales de la radiación solar incidente en la Provincia de Córdoba, promediados sobre el sexenio 2020–2025.

## Archivos y Especificaciones

| Archivo | Variable | Unidad | Rango Prov. Típico | Descripción |
| :--- | :--- | :--- | :--- | :--- |
| `cordoba_ghi_anual_medio_2020_2025_2km_cog.tif` | GHI | kWh/m²/año | 1.178,1 – 1.962,9 | Irradiancia Global Horizontal Anual Media (Media Prov: 1.788,4 kWh/m²/año) |
| `cordoba_dni_anual_medio_2020_2025_2km_cog.tif` | DNI | kWh/m²/año | 428,2 – 2.038,2 | Irradiancia Directa Normal Anual Media (Media Prov: 1.707,3 kWh/m²/año) |
| `cordoba_dhi_anual_medio_2020_2025_2km_cog.tif` | DHI | kWh/m²/año | 616,5 – 935,9 | Irradiancia Difusa Horizontal Anual Media (Media Prov: 665,2 kWh/m²/año) |
| `cordoba_psh_anual_medio_2020_2025_2km_cog.tif` | PSH / HSP | HSP/día | 3,23 – 5,37 | Horas Sol Pico promedio diario equivalente (Media Prov: 4,90 HSP/día) |

## Parámetros Técnicos Comunes
- **Sistema de Coordenadas:** EPSG:4326 (WGS 84).
- **Resolución Espacial:** 0.018° x 0.018° (~2,0 km).
- **Valor NoData:** `-9999.0`.
- **Estructura Interna:** Cloud-Optimized GeoTIFF (COG), Tiles 128x128, Overviews 2, 4, 8, Compresión DEFLATE.
