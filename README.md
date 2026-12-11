# Monitor Forense SAR + Óptico de Minería Ilegal en el Perú

Pipeline **Open Source (MIT)** de teledetección forense reproducible, diseñado para ejecutarse a **costo \$0** en una laptop con GPU (ej. **RTX 5060 8 GB VRAM + 24 GB RAM**) y desplegado en **[mineria.dariomorales.com](https://mineria.dariomorales.com)**.

Cubre **dos biomas con motores físicos independientes** a lo largo de **20 corredores críticos del Perú**:
- **Motor Amazónico (`src/gpu_detectors.py`) — 12 cuencas:** Huánuco (Yuyapichis/Pachitea), Ucayali (Aguaytía/Curimaná), Amazonas (Condorcanqui/Cenepa y Río Santiago/Galilea), Loreto (Nanay, Putumayo/Yaguas, Tigre), Madre de Dios (La Pampa/Malinowski, Huepetuhe/Pukiri y Pariamanu/Amarakaeri), Pasco (Palcazú) y Cusco/Puno (Camanti/San Gabán).
- **Motor Paralelo Andino / Árido (`src/arid_detector.py`) — 8 corredores:** Puno (Ananea/La Rinconada), La Libertad (Pataz/Parcoy y Huamachuco/Cerro El Toro), Cajamarca (Cajabamba/Algamarca), Piura (Suyo/Las Lomas), Arequipa/Ayacucho (Secocha/Camaná y Chala/Relave/Calpa) e Ica/Ayacucho (Nasca/Ingenio).

---

## Arquitectura física y capas de validación

1. **Bloqueo de órbita SAR y emparejamiento estacional (`src/sar_io.py`):** consulta Sentinel-1 RTC en Microsoft Planetary Computer fijando una única `sat:relative_orbit` y empareja cada pasada actual con la pasada baseline más cercana en **día del año** (`±2–12 días`) mediante descargas paralelas `WarpedVRT` a **10 m métricos UTM**.
2. **Motor Amazónico en GPU (`src/gpu_detectors.py`, tiles `1024×1024`):**
   - **Pozas y tala aluvial persistente:** filtro de speckle **Lee** + normalización radiométrica relativa por pasada + caída `ΔVH <= -3.0 dB` confirmada en `>= 3` pasadas sobre bosque cerrado (`VH base >= -15.5 dB`).
   - **Máscaras anti-falsos-positivos:** excluye cauces/barras fluviales históricas (**JRC Global Surface Water 1984–2021**), cultivos/pastizales/zonas urbanas preexistentes (**ESA WorldCover 10 m 2021**) y laderas escarpadas (`>= 24°`) derivadas de **Copernicus DEM 30 m (`cop-dem-glo-30`)** para eliminar layover SAR y deslizamientos en selva alta.
   - **Dragas fluviales:** detector **2D CA-CFAR** en pasadas individuales `VV` restringido a agua estable erosionada (captura blancos metálicos en movimiento que las medianas temporales borran) + filtro de proximidad a puertos/poblados (`src/geo_context.py`).
3. **Motor Paralelo Andino / Árido (`src/arid_detector.py`):**
   - **Infraestructura, plantas y desmontes:** aumento persistente positivo **`ΔVV >= +3.8 dB`** corroborado ópticamente (`|ΔRGB| >= 0.025` o `|ΔBSI| >= 0.030`, o salto metálico fuerte `>= 6.0 dB` para suprimir rocío/garúa costera en arena virgen), excluyendo paredes de cañón escarpadas (`>= 30°`, Copernicus DEM 30 m), cultivos (`ESA WorldCover=40`) y floración estacional de **lomas costeras** (`ΔNDVI >= +0.06` / `ΔBSI <= -0.05`).
   - **Relaveras y pozas de cianuración nuevas:** aumento óptico Sentinel-2 **`ΔNDWI >= +0.14`** y remoción de tierra **`ΔBSI >= +0.10`**, enmascarando nieve/glaciares (`NDSI >= 0.30`), lagunas históricas (`JRC-GSW`) y áreas urbanas (`ESA WorldCover`).
4. **Confirmación óptica antes/después (`S2 2024` vs `S2 2026`), CNN MIT y Fusión SWIR (`src/s2_confirm.py`, `src/mining_cnn.py`, `src/fusion_classifier.py`):**
   - Genera compuestos medianos libres de nubes (**SCL**) tanto de **2024** como de **2026** en los 20 corredores (Amazonía y Andes/Costa) para inspección visual antes/después en las fichas de 4 paneles.
   - **Clasificador CNN Earthrise / Amazon Mining Watch (`44px_v2.6_rgb_ir`, licencia MIT):** portado a PyTorch puro (`src/mining_cnn.py`) con 4-rotation TTA en RTX 5060 CUDA (`12/12` recall en minas confirmadas).
   - **Clasificador Multimodal Fusión `SAR + S2 SWIR/NIR + DEM + Geometría + CNN` (`src/fusion_classifier.py`):** recupera SWIR (`B11`) y NIR (`B08`) algebraicamente desde los compuestos cacheados y clasifica en NumPy puro (`src/fusion_weights.json`, licencia MIT), validado mediante *Leave-One-Basin-Out Spatial CV* en 5 cuencas (`Precision = 0.984`, `Recall = 0.988`, `F1 = 0.986`).
5. **Cruce legal, estado catastral, REINFO, topografía y novedad (`src/legal_overlay.py`):**
   - Registra elevación (`m`), pendiente (`°`), puntaje compuesto de confianza (`0–100`), probabilidad CNN y probabilidad Fusión SWIR en cada polígono.
   - Cruce espacial contra capas oficiales del Estado peruano: **SERNANP** (ANP Nacionales, Zonas Reservadas, ACR, ACP, Zonas de Amortiguamiento, Ecosistemas Frágiles, Bosques Protectores), **Comunidades Nativas**, **Reservas Indígenas/PIACI**, **Catastro Minero INGEMMET** (distinguiendo `TITULADO`, `EN_TRAMITE`, `EXTINGUIDO` y `PLANTA_BENEFICIO`), **padrón georreferenciado REINFO** (agregados ≤ 500 m + tipo de actividad `EXPLOTACION`/`BENEFICIO`, sin datos personales, con enlace al buscador oficial de vigencia del MINEM), **Corredor Minero de Madre de Dios (D.L. 1100)**, **Pasivos Ambientales Mineros**, **Concesiones Forestales (SERFOR)**, **Qhapaq Ñan** y **SIGDA**.
   - **Cruce de novedad y pistas clandestinas (Amazon Mining Watch):** contrasta cada alerta amazónica 2026 con los polígonos históricos abiertos de Amazon Mining Watch (`POSIBLE_FOCO_NUEVO_2026` vs `FOCO_CONOCIDO_EN_EXPANSION`) y proximidad a pistas clandestinas registradas.
6. **Jueces deterministas en ambos biomas (`src/eval_benchmark.py`):**
   - **Amazonía (`pilot_panguana`, 5+5):** **`Recall = 1.0`, `FPR = 0.0`**.
   - **Andes / Costa Árida (`evaluate_arid_benchmark`, 6+6 en Ananea, Secocha, Chala y Nasca):** **`Recall = 0.833`, `FPR = 0.0`** (3/3 Lomas de Chala, cultivos irrigados, ciudad y glaciar rechazados).
7. **Monitoreo trimestral y visor estático (`run_quarterly.py`, `src/dossier_builder.py`, `docs/`):** incluye CLI trimestral (`python run_quarterly.py --baseline 2025-Q3 --current 2026-Q3 --all`) y visor Leaflet con fichas WebP antes/después, filtros avanzados (`Fusión SWIR`, `CNN`, `REINFO`) y exportación CSV.

---

## Instalación rápida (Windows / Linux / WSL2)

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / WSL2:       source .venv/bin/activate

pip install --upgrade pip
# Para GPUs NVIDIA RTX serie 50 (Blackwell sm_120) usar cu128; para RTX 30/40 sirve cu124 o cu128:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pytest -v
```

---

## Ejecución paso a paso

```bash
# 1. Piloto de calibración obligatoria (ACP Panguana / Yuyapichis)
python run_pipeline.py --zone pilot_panguana --step all

# 2. Escalar a cualquier cuenca amazónica o corredor andino/árido definido en config.py
python run_pipeline.py --zone basin_huanuco --step all
python run_pipeline.py --zone basin_nanay --step all
python run_pipeline.py --zone basin_lapampa --step all
python run_pipeline.py --zone arid_ananea --step all

# 3. Corrida trimestral / actualización periódica (uno o los 20 corredores)
python run_quarterly.py --baseline 2025-Q3 --current 2026-Q3 --zones basin_lapampa arid_ananea

# 4. Auditoría forense escéptica (opcional, requiere Claude Code CLI)
python -m src.claude_audit

# 5. Empaquetar GeoJSON y fichas 4-panel en docs/
python -m src.dossier_builder

# 6. Previsualizar localmente
python -m http.server 8080 -d docs
```

---

## Límites físicos y nota metodológica (transparencia)

- **Carácter indicativo:** las detecciones son **alertas satelitales indicativas de teledetección** para priorizar verificación técnica, periodística o en campo. No constituyen prueba judicial definitiva ni imputación legal contra personas, comunidades o titulares mineros.
- **Superposición legal:** el cruce con Catastro Minero INGEMMET es referencial (no sustituye la verificación registral de vigencia/REINFO ni autorizaciones de inicio de actividades).
- **Dragas pequeñas de madera:** a 10 m de resolución Sentinel-1, CA-CFAR detecta bien dragas medianas/grandes con casco o techo metálico y agrupaciones de balsas, pero puede omitir embarcaciones artesanales pequeñas de madera o pegadas al follaje ribereño.
- **Minería subterránea árida:** el módulo Andino/Árido detecta **relaveras, pozas de cianuración, desmontes, plantas de beneficio y campamentos nuevos**; las bocaminas subterráneas pequeñas (<10 m) sin remoción superficial no son visibles desde sensores de 10 m.
- **Por qué `44px_v2.6_rgb_ir` y no `48px_v4.22-CNN800kc` todavía:** se evaluó empíricamente `48px_v4.22-CNN800kc` (mayo 2026, 13 bandas Sentinel-2 **L1C**) portado a PyTorch sobre las 12 bandas gratuitas de `sentinel-2-l2a` en Planetary Computer (+ `B10` sintético). Sus 9 capas `BatchNormalization` están calibradas estrictamente a reflectancia TOA (`COPERNICUS/S2_HARMONIZED` en GEE) y colapsaron a `0.000` por *domain shift* `L1C → L2A`; por otro lado, `sentinel-2-l1c` en AWS es *Requester Pays* y CDSE/GEE exigen credenciales OAuth, lo cual rompería la ejecución reproducible a costo \$0 sin API keys. En cambio, `44px_v2.6_rgb_ir` corre en <1 s/cuenca sobre los compuestos L2A ya cacheados y obtuvo **12/12 recall** en frentes mineros confirmados. **Para integrar `v4.22` en v1.3+** se requiere o bien un conector opcional a `S2 L1C` (Copernicus Data Space / GEE con credenciales del usuario) o re-calibración (*BatchNorm adaptation / fine-tuning*) de `v4.22` sobre `sentinel-2-l2a`.

---

## Cómo contribuir (Licencia MIT)

¡Las contribuciones de la comunidad GIS, teledetección, ciencia de datos y periodismo ambiental son bienvenidas!
- **Agregar una nueva cuenca o zona:** añade una entrada `ZoneConfig` en `config.py` (`bbox_wgs84`, `utm_crs`, `biome`) y abre un Pull Request.
- **Ampliar verdad de campo:** agrega coordenadas verificadas (positivos y negativos difíciles) en `src/eval_benchmark.py`.
- **Reportar falsos positivos o verificaciones en campo:** abre un Issue indicando el `alert_id` y la evidencia óptica/geográfica.
- **Integrar `48px_v4.22-CNN800kc` (13 bandas L1C):** PRs bienvenidos para un conector opcional a Sentinel-2 L1C (CDSE/GEE) o adaptación de *BatchNorm* sobre L2A en `src/mining_cnn.py`.

---

## Fuentes de datos y créditos

- **Sentinel-1 RTC, Sentinel-2 L2A, Copernicus DEM 30 m (`cop-dem-glo-30`), JRC Global Surface Water y ESA WorldCover 10 m:** Copernicus / ESA / EC JRC vía [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/).
- **Catálogo histórico y pesos CNN (MIT):** [Amazon Mining Watch](https://amazonminingwatch.org/) y [`earthrise-media/mining-detector`](https://github.com/earthrise-media/mining-detector) (Earth Genome / Pulitzer Center / Amazon Conservation).
- **Inspiración de enmascaramiento topográfico SAR:** [`SERVIR-Amazonia/rami-peru`](https://github.com/SERVIR-Amazonia/rami-peru).
- **Capas oficiales del Perú:** SERNANP (ANP, ACR, ACP, Zonas de Amortiguamiento, Comunidades Nativas, Reservas Indígenas, Qhapaq Ñan, Ecosistemas Frágiles), INGEMMET / GEOCATMIN (Catastro Minero, padrón REINFO, Pasivos Ambientales Mineros, Corredor Minero de Madre de Dios D.L. 1100), SERFOR (Concesiones Forestales) y Ministerio de Cultura (SIGDA — Monumentos Arqueológicos).
- **Verificación opcional a 3 m (`src/planet_*.py`, `run_weekly_forensics.py`):** módulos opcionales bajo licencia MIT que consumen una `PL_API_KEY` local del usuario (excluida de Git). Cualquier imagen o figura ilustrativa obtenida con una cuenta **Planet Education & Research** queda excluida de MIT, sujeta a uso estrictamente **no comercial de investigación** y atribución obligatoria **`© Planet Labs PBC`**.

Publicado bajo licencia **[MIT](LICENSE)** (código fuente) — Proyecto mantenido por [Dario Morales](https://dariomorales.com).
