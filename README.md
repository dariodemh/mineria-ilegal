# Monitor Forense SAR + Óptico de Minería Ilegal en el Perú

Pipeline **Open Source (MIT)** de teledetección forense reproducible, diseñado para ejecutarse a **costo \$0** en una laptop con GPU (ej. **RTX 5060 8 GB VRAM + 24 GB RAM**) y desplegado en **[mineria.dariomorales.com](https://mineria.dariomorales.com)**.

Cubre **dos biomas con motores físicos independientes** a lo largo de **14 corredores críticos del Perú**:
- **Motor Amazónico (`src/gpu_detectors.py`) — 10 cuencas:** Huánuco (Yuyapichis/Pachitea), Ucayali (Aguaytía/Curimaná), Amazonas (Condorcanqui/Cenepa), Loreto (Nanay, Putumayo/Yaguas, Tigre), Madre de Dios (La Pampa/Malinowski, Pariamanu/Amarakaeri), Pasco (Palcazú) y Cusco/Puno (Camanti/San Gabán).
- **Motor Paralelo Andino / Árido (`src/arid_detector.py`) — 4 corredores:** Puno (Ananea/La Rinconada), La Libertad (Pataz/Parcoy), Arequipa (Secocha/Camaná) e Ica/Ayacucho (Nasca/Ingenio).

---

## Arquitectura física y capas de validación

1. **Bloqueo de órbita SAR y emparejamiento estacional (`src/sar_io.py`):** consulta Sentinel-1 RTC en Microsoft Planetary Computer fijando una única `sat:relative_orbit` y empareja cada pasada actual con la pasada baseline más cercana en **día del año** (`±2–12 días`) mediante descargas paralelas `WarpedVRT` a **10 m métricos UTM**.
2. **Motor Amazónico en GPU (`src/gpu_detectors.py`, tiles `1024×1024`):**
   - **Pozas y tala aluvial persistente:** filtro de speckle **Lee** + normalización radiométrica relativa por pasada + caída `ΔVH <= -3.0 dB` confirmada en `>= 3` pasadas sobre bosque cerrado (`VH base >= -15.5 dB`).
   - **Máscaras anti-falsos-positivos:** excluye cauces/barras fluviales históricas (**JRC Global Surface Water 1984–2021**), cultivos/pastizales/zonas urbanas preexistentes (**ESA WorldCover 10 m 2021**) y laderas escarpadas (`>= 24°`) derivadas de **Copernicus DEM 30 m (`cop-dem-glo-30`)** para eliminar layover SAR y deslizamientos en selva alta.
   - **Dragas fluviales:** detector **2D CA-CFAR** en pasadas individuales `VV` restringido a agua estable erosionada (captura blancos metálicos en movimiento que las medianas temporales borran) + filtro de proximidad a puertos/poblados (`src/geo_context.py`).
3. **Motor Paralelo Andino / Árido (`src/arid_detector.py`):**
   - **Infraestructura, plantas y desmontes:** aumento persistente positivo **`ΔVV >= +3.8 dB`** (doble rebote de techos metálicos, campamentos, maquinaria y taludes frescos en roca/desierto), excluyendo paredes de cañón escarpadas (`>= 30°`, Copernicus DEM 30 m).
   - **Relaveras y pozas de cianuración nuevas:** aumento óptico Sentinel-2 **`ΔNDWI >= +0.14`** y remoción de tierra **`ΔBSI >= +0.10`**, enmascarando nieve/glaciares (`NDSI >= 0.30`), lagunas históricas (`JRC-GSW`) y áreas urbanas (`ESA WorldCover`).
4. **Confirmación óptica Sentinel-2 multi-tesela y CNN local en GPU (`src/s2_confirm.py`, `src/mining_cnn.py`):**
   - Selecciona escenas balanceadas por tesela MGRS con máscara oficial **SCL**, calcula la mediana en CUDA (`torch.nanmedian`) y genera 7 bandas (`R, G, B, BSI, NDTI, NDWI, NDSI`).
   - **Clasificador CNN Earthrise / Amazon Mining Watch (`44px_v2.6_rgb_ir`, licencia MIT):** portado a PyTorch puro (`src/mining_cnn.py`, sin dependencia de TensorFlow) con aumentación de 4 rotaciones (TTA) en RTX 5060 CUDA. Recupera el canal NIR desde `NDWI` y evalúa cada alerta amazónica (`cnn_mining_prob`, `0–1`) para degradar automáticamente chacras y palma aceitera seca mientras preserva el 100% de los frentes mineros validados.
5. **Cruce legal, patrimonio, topografía y novedad (`src/legal_overlay.py`):**
   - Registra elevación (`m`), pendiente (`°`), puntaje compuesto de confianza (`0–100`) y probabilidad CNN en cada polígono.
   - Cruce espacial contra capas oficiales del Estado peruano en `data/legal/`: **SERNANP** (ANP Nacionales, Zonas Reservadas, ACR, ACP, Zonas de Amortiguamiento, Ecosistemas Frágiles, Bosques Protectores), **Comunidades Nativas**, **Reservas Indígenas/PIACI**, **Catastro Minero INGEMMET (Zonas 17S/18S/19S)**, **Qhapaq Ñan** y **Monumentos Arqueológicos SIGDA (Ministerio de Cultura)**.
   - **Cruce de novedad contra Amazon Mining Watch:** contrasta cada alerta amazónica 2026 con los polígonos históricos abiertos de Earth Genome / Amazon Mining Watch (`data/reference/`) para etiquetar `POSIBLE_FOCO_NUEVO_2026` vs `FOCO_CONOCIDO_EN_EXPANSION`.
6. **Juez determinista (`src/eval_benchmark.py`):** bloquea el escalado hasta que el piloto en **ACP Panguana / Río Yuyapichis** (verdad de campo independiente 5+5 verificada en Sentinel-2 2024 vs 2026) alcance `Recall >= 0.85` y `FPR <= 0.05` (resultado actual: **`Recall = 1.0`, `FPR = 0.0`**).
7. **Auditoría escéptica y visor estático (`src/claude_audit.py`, `src/dossier_builder.py`, `docs/`):** genera fichas visuales 4-panel WebP para todas las alertas y el visor interactivo Leaflet (`docs/index.html`) con filtro por probabilidad CNN y exportación CSV filtrada.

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

# 3. Auditoría forense escéptica (opcional, requiere Claude Code CLI)
python -m src.claude_audit

# 4. Empaquetar GeoJSON y fichas 4-panel en docs/
python -m src.dossier_builder

# 5. Previsualizar localmente
python -m http.server 8080 -d docs
```

---

## Límites físicos y nota metodológica (transparencia)

- **Carácter indicativo:** las detecciones son **alertas satelitales indicativas de teledetección** para priorizar verificación técnica, periodística o en campo. No constituyen prueba judicial definitiva ni imputación legal contra personas, comunidades o titulares mineros.
- **Superposición legal:** el cruce con Catastro Minero INGEMMET es referencial (no sustituye la verificación registral de vigencia/REINFO ni autorizaciones de inicio de actividades).
- **Dragas pequeñas de madera:** a 10 m de resolución Sentinel-1, CA-CFAR detecta bien dragas medianas/grandes con casco o techo metálico y agrupaciones de balsas, pero puede omitir embarcaciones artesanales pequeñas de madera o pegadas al follaje ribereño.
- **Minería subterránea árida:** el módulo Andino/Árido detecta **relaveras, pozas de cianuración, desmontes, plantas de beneficio y campamentos nuevos**; las bocaminas subterráneas pequeñas (<10 m) sin remoción superficial no son visibles desde sensores de 10 m.

---

## Cómo contribuir (Licencia MIT)

¡Las contribuciones de la comunidad GIS, teledetección, ciencia de datos y periodismo ambiental son bienvenidas!
- **Agregar una nueva cuenca o zona:** añade una entrada `ZoneConfig` en `config.py` (`bbox_wgs84`, `utm_crs`, `biome`) y abre un Pull Request.
- **Ampliar verdad de campo:** agrega coordenadas verificadas (positivos y negativos difíciles) en `src/eval_benchmark.py`.
- **Reportar falsos positivos o verificaciones en campo:** abre un Issue indicando el `alert_id` y la evidencia óptica/geográfica.

---

## Fuentes de datos y créditos

- **Sentinel-1 RTC, Sentinel-2 L2A, Copernicus DEM 30 m (`cop-dem-glo-30`), JRC Global Surface Water y ESA WorldCover 10 m:** Copernicus / ESA / EC JRC vía [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/).
- **Catálogo histórico y pesos CNN (MIT):** [Amazon Mining Watch](https://amazonminingwatch.org/) y [`earthrise-media/mining-detector`](https://github.com/earthrise-media/mining-detector) (Earth Genome / Pulitzer Center / Amazon Conservation).
- **Inspiración de enmascaramiento topográfico SAR:** [`SERVIR-Amazonia/rami-peru`](https://github.com/SERVIR-Amazonia/rami-peru).
- **Capas oficiales del Perú:** SERNANP (ANP, ACR, ACP, Zonas de Amortiguamiento, Comunidades Nativas, Reservas Indígenas, Qhapaq Ñan, Ecosistemas Frágiles), INGEMMET (Catastro Minero) y Ministerio de Cultura (SIGDA — Monumentos Arqueológicos).

Publicado bajo licencia **[MIT](LICENSE)** — Proyecto mantenido por [Dario Morales](https://dariomorales.com).
