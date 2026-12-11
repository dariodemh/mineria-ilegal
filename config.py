from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
LEGAL_DIR = DATA_DIR / "legal"
REF_DIR = DATA_DIR / "reference"
MODELS_DIR = DATA_DIR / "models"
OUT_DIR = BASE_DIR / "outputs"
DOCS_DIR = BASE_DIR / "docs"
DOCS_DATA_DIR = DOCS_DIR / "data"
DOCS_PATCHES_DIR = DOCS_DIR / "patches"
STATE_FILE = BASE_DIR / "pipeline_state.json"

for d in (RAW_DIR, PROC_DIR, LEGAL_DIR, REF_DIR, MODELS_DIR, OUT_DIR, DOCS_DATA_DIR, DOCS_PATCHES_DIR):
    d.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class ZoneConfig:
    zone_id: str
    display_name: str
    bbox_wgs84: tuple[float, float, float, float]  # min_lon, min_lat, max_lon, max_lat
    utm_crs: str
    pixel_size_m: float = 10.0
    biome: str = "amazonia"  # "amazonia" | "arid_andean"


ZONES: dict[str, ZoneConfig] = {
    # --- Piloto determinista de calibración (Amazonía) ---
    "pilot_panguana": ZoneConfig(
        zone_id="pilot_panguana",
        display_name="Piloto ACP Panguana / Río Yuyapichis (Huánuco)",
        bbox_wgs84=(-74.9900, -9.6700, -74.8800, -9.5600),
        utm_crs="EPSG:32718",
        biome="amazonia",
    ),
    # --- 10 Cuencas Amazónicas y Selva Alta del Perú ---
    "basin_huanuco": ZoneConfig(
        zone_id="basin_huanuco",
        display_name="Huánuco — Puerto Inca (Yuyapichis / Pachitea)",
        bbox_wgs84=(-75.0800, -9.7500, -74.7800, -9.4500),
        utm_crs="EPSG:32718",
        biome="amazonia",
    ),
    "basin_ucayali": ZoneConfig(
        zone_id="basin_ucayali",
        display_name="Ucayali — Río Aguaytía / Curimaná",
        bbox_wgs84=(-75.3200, -8.5800, -75.0000, -8.2800),
        utm_crs="EPSG:32718",
        biome="amazonia",
    ),
    "basin_condorcanqui": ZoneConfig(
        zone_id="basin_condorcanqui",
        display_name="Amazonas — Condorcanqui (Cenepa / Nieva / Marañón)",
        bbox_wgs84=(-78.2800, -4.6500, -77.7800, -4.2500),
        utm_crs="EPSG:32717",
        biome="amazonia",
    ),
    "basin_nanay": ZoneConfig(
        zone_id="basin_nanay",
        display_name="Loreto — Alto y Medio Río Nanay (Iquitos)",
        bbox_wgs84=(-74.0500, -4.0500, -73.4500, -3.6500),
        utm_crs="EPSG:32718",
        biome="amazonia",
    ),
    "basin_putumayo": ZoneConfig(
        zone_id="basin_putumayo",
        display_name="Loreto — Río Putumayo / P.N. Yaguas",
        bbox_wgs84=(-71.8500, -2.9500, -71.3500, -2.5500),
        utm_crs="EPSG:32719",
        biome="amazonia",
    ),
    "basin_tigre": ZoneConfig(
        zone_id="basin_tigre",
        display_name="Loreto — Río Tigre / Corrientes",
        bbox_wgs84=(-75.1500, -3.9500, -74.6500, -3.5500),
        utm_crs="EPSG:32718",
        biome="amazonia",
    ),
    "basin_lapampa": ZoneConfig(
        zone_id="basin_lapampa",
        display_name="Madre de Dios — La Pampa / Malinowski (Z.A. Tambopata)",
        bbox_wgs84=(-70.1800, -13.0800, -69.7800, -12.7800),
        utm_crs="EPSG:32719",
        biome="amazonia",
    ),
    "basin_pariamanu": ZoneConfig(
        zone_id="basin_pariamanu",
        display_name="Madre de Dios — Pariamanu / Amarakaeri",
        bbox_wgs84=(-70.5500, -12.6500, -70.1500, -12.3000),
        utm_crs="EPSG:32719",
        biome="amazonia",
    ),
    "basin_palcazu": ZoneConfig(
        zone_id="basin_palcazu",
        display_name="Pasco — Río Palcazú / Oxapampa (Z.A. Yanachaga)",
        bbox_wgs84=(-75.3500, -10.3000, -75.0000, -9.9500),
        utm_crs="EPSG:32718",
        biome="amazonia",
    ),
    "basin_camanti": ZoneConfig(
        zone_id="basin_camanti",
        display_name="Cusco / Puno — Camanti / San Gabán (Inambari)",
        bbox_wgs84=(-70.9500, -13.4000, -70.5500, -13.0500),
        utm_crs="EPSG:32719",
        biome="amazonia",
    ),
    "basin_huepetuhe": ZoneConfig(
        zone_id="basin_huepetuhe",
        display_name="Madre de Dios — Huepetuhe / Pukiri / Caychive",
        bbox_wgs84=(-70.6500, -13.0500, -70.2000, -12.6600),
        utm_crs="EPSG:32719",
        biome="amazonia",
    ),
    "basin_santiago": ZoneConfig(
        zone_id="basin_santiago",
        display_name="Amazonas — Río Santiago / Galilea (Territorio Wampis)",
        bbox_wgs84=(-77.9800, -4.2400, -77.5500, -3.8200),
        utm_crs="EPSG:32717",
        biome="amazonia",
    ),
    # --- 8 Corredores Andinos / Áridos (Motor paralelo ΔVV+ + DEM 30m + S2 relaveras/desmontes) ---
    "arid_ananea": ZoneConfig(
        zone_id="arid_ananea",
        display_name="Puno — Ananea / La Rinconada (Puna Altiplánica)",
        bbox_wgs84=(-69.6200, -14.7800, -69.3500, -14.5500),
        utm_crs="EPSG:32719",
        biome="arid_andean",
    ),
    "arid_pataz": ZoneConfig(
        zone_id="arid_pataz",
        display_name="La Libertad — Pataz / Parcoy (Sierra Norte)",
        bbox_wgs84=(-77.7200, -8.1500, -77.4800, -7.8500),
        utm_crs="EPSG:32718",
        biome="arid_andean",
    ),
    "arid_huamachuco": ZoneConfig(
        zone_id="arid_huamachuco",
        display_name="La Libertad — Huamachuco / Cerro El Toro / Quiruvilca",
        bbox_wgs84=(-78.3200, -8.0400, -77.9200, -7.7500),
        utm_crs="EPSG:32718",
        biome="arid_andean",
    ),
    "arid_algamarca": ZoneConfig(
        zone_id="arid_algamarca",
        display_name="Cajamarca — Cajabamba / Algamarca",
        bbox_wgs84=(-78.3000, -7.7000, -78.0000, -7.4500),
        utm_crs="EPSG:32717",
        biome="arid_andean",
    ),
    "arid_suyo": ZoneConfig(
        zone_id="arid_suyo",
        display_name="Piura — Suyo / Las Lomas / Sapillica",
        bbox_wgs84=(-80.2800, -4.7600, -79.9200, -4.4400),
        utm_crs="EPSG:32717",
        biome="arid_andean",
    ),
    "arid_secocha": ZoneConfig(
        zone_id="arid_secocha",
        display_name="Arequipa — Secocha / Camaná (Desierto Sur)",
        bbox_wgs84=(-73.2800, -16.0800, -73.0200, -15.8500),
        utm_crs="EPSG:32718",
        biome="arid_andean",
    ),
    "arid_chala": ZoneConfig(
        zone_id="arid_chala",
        display_name="Arequipa / Ayacucho — Chala / Relave / Calpa",
        bbox_wgs84=(-74.4500, -16.1200, -73.8500, -15.6200),
        utm_crs="EPSG:32718",
        biome="arid_andean",
    ),
    "arid_nasca": ZoneConfig(
        zone_id="arid_nasca",
        display_name="Ica / Ayacucho — Corredor Nasca / Ingenio (Desierto + Patrimonio)",
        bbox_wgs84=(-75.1800, -14.9800, -74.8200, -14.7200),
        utm_crs="EPSG:32718",
        biome="arid_andean",
    ),
}

# Ventanas estacionales homólogas para reducir falsos positivos por crecidas fluviales
BASELINE_DATES = "2024-06-01/2024-12-15"
CURRENT_DATES = "2026-06-01/2026-11-30"
S2_BASELINE_DATES = "2024-06-01/2024-11-30"
S2_CURRENT_DATES = "2026-06-01/2026-11-30"
MAX_SAR_PASSES = 4

# Procesamiento por ventanas seguro para RTX 5060 Laptop (8 GB VRAM) + 24 GB RAM
TILE_SIZE = 1024
TILE_OVERLAP = 64
DOWNLOAD_WORKERS = 4

# Parámetros físicos calibrados — Motor Amazónico (validado con eval_benchmark.py)
VH_DROP_DB = -3.0
PERSISTENCE_MIN_PASSES = 3
FOREST_VH_MIN_DB = -15.5  # dosel cerrado: VH base inferior no es bosque (arena, agua, suelo desnudo)
WATER_VV_MAX_DB = -16.5
CFAR_GUARD_RADIUS = 2
CFAR_BG_RADIUS = 8
CFAR_Z_THRESHOLD = 4.2
CFAR_MIN_VV_DB = -11.5
MIN_PIT_AREA_HA = 0.20
MIN_DREDGE_AREA_M2 = 200.0
MAX_DREDGE_AREA_M2 = 15000.0

# Parámetros físicos — Motor Paralelo Andino / Árido (puna, sierra y desierto)
ARID_VV_GAIN_DB = 3.8         # aumento persistente fuerte de VV (campamentos, plantas, desmontes; evita humedad estacional)
ARID_S2_NDWI_GAIN = 0.14      # nuevas pozas de cianuración / relaveras inundadas
ARID_S2_BSI_GAIN = 0.10       # remoción masiva fresca de tierra/desmonte en terreno árido
ARID_NDSI_SNOW_MAX = 0.30     # enmascara nieve y glaciares (Ananea / Cordillera Apolobamba)
ARID_LOMAS_NDVI_GAIN = 0.06   # enmascara reverdecimiento estacional / lomas costeras (Chala / Atico / Suyo)
ARID_LOMAS_NDVI_MIN = 0.14
ARID_LOMAS_BSI_DROP = -0.05
ARID_MIN_AREA_HA = 0.40

# Filtros anti-falsos-positivos de producción (JRC-GSW + ESA WorldCover + Copernicus DEM 30 m + CNN AMW + puertos)
JRC_RIVER_OCCURRENCE_MIN = 10
RIVER_MEANDER_BUFFER_PX = 4     # radio 40 m (+20 m sobre v2.0) alrededor del cauce JRC/base para suprimir meandros dinámicos
SLOPE_MAX_DEG_AMAZONIA = 18.0   # excluye laderas escarpadas / layover SAR / deslizamientos en selva alta (calibrado con auditoría 3 m)
SLOPE_MAX_DEG_ARID = 30.0       # excluye paredes de cañón con layover SAR en Pataz / Secocha / Ananea
CNN_MINING_HIGH_PROB = 0.65     # umbral alto de confirmación CNN (Earthrise / AMW v2.6_rgb_ir MIT)
CNN_MINING_LOW_PROB = 0.25      # umbral bajo para degradar claros agrícolas secos en Amazonía
PORT_BUFFER_M = 650.0
AGRO_RECTANGULARITY_MIN = 0.68
AMW_KNOWN_BUFFER_M = 250.0

# Modelos CLI por defecto
CLAUDE_HAIKU_MODEL = "claude-haiku-5-5"
CLAUDE_OPUS_MODEL = "claude-opus-5-5"
