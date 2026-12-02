# 02 — Potencial Fotovoltaico Multianual (2020–2025)

Contiene los mapas ráster COG de rendimiento y producción fotovoltaica simulada a escala de utilidad (utility-scale) bajo estándares internacionales (IEC 61724, PVWatts v5 y modelo térmico NOCT), para configuración en plano fijo inclinado (30° Norte) y seguidor a un eje horizontal N-S con backtracking.

## Archivos y Especificaciones

| Archivo | Variable | Unidad | Rango Prov. Típico | Descripción |
| :--- | :--- | :--- | :--- | :--- |
| `cordoba_poa_fijo_anual_medio_2020_2025_2km_cog.tif` | POA Fijo 30°N | kWh/m²/año | 1.157,7 – 2.204,2 | Irradiancia en plano fijo 30° N (Media Prov: 2.006,6 kWh/m²/año) |
| `cordoba_poa_tracker_anual_medio_2020_2025_2km_cog.tif` | POA Seguidor 1-eje | kWh/m²/año | 1.285,3 – 2.524,9 | Irradiancia con seguimiento solar 1-eje (Media Prov: 2.263,9 kWh/m²/año) |
| `cordoba_yf_fijo_anual_medio_2020_2025_2km_cog.tif` | Rendimiento Fijo ($Y_f$) | kWh/kWp/año | 961,9 – 1.791,3 | Producción específica sistema fijo (Media Prov: 1.636,0 kWh/kWp/año) |
| `cordoba_yf_tracker_anual_medio_2020_2025_2km_cog.tif` | Rendimiento Seguidor ($Y_f$) | kWh/kWp/año | 1.061,5 – 2.035,1 | Producción específica sistema seguidor (Media Prov: 1.832,5 kWh/kWp/año) |
| `cordoba_cf_fijo_anual_medio_2020_2025_2km_cog.tif` | Factor de Capacidad Fijo | % | 10,98% – 20,45% | Factor de planta anual fijo (Media Prov: 18,68%) |
| `cordoba_cf_tracker_anual_medio_2020_2025_2km_cog.tif` | Factor de Capacidad Seguidor | % | 12,12% – 23,23% | Factor de planta anual seguidor (Media Prov: 20,92%) |
| `cordoba_ganancia_tracker_anual_medio_2020_2025_2km_cog.tif` | Ganancia de Seguimiento | % | 7,75% – 15,28% | Incremento porcentual de generación del seguidor (Media Prov: +11,99%) |
