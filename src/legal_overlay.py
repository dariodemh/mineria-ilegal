"""
Vectorize SAR + Optical alerts in metric hectares for BOTH biomes ("amazonia" & "arid_andean"),
enrich each polygon with physical/optical/geometric signatures (ΔVH/ΔVV, BSI, NDTI, NDWI,
rectangularity, distance to JRC river, distance to OSM port), spatially join with official
SERNANP / Indigenous / INGEMMET / Archaeology layers, and tag novelty against Amazon Mining Watch.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize, shapes
from scipy.ndimage import distance_transform_edt
from shapely.geometry import shape

from config import (
    AGRO_RECTANGULARITY_MIN,
    AMW_KNOWN_BUFFER_M,
    ARID_MIN_AREA_HA,
    CNN_MINING_HIGH_PROB,
    CNN_MINING_LOW_PROB,
    LEGAL_DIR,
    MAX_DREDGE_AREA_M2,
    MIN_DREDGE_AREA_M2,
    MIN_PIT_AREA_HA,
    PORT_BUFFER_M,
    REF_DIR,
    ZoneConfig,
)
from src.fusion_classifier import score_amazonia_fusion
from src.mining_cnn import score_utm_centroids_cnn

HIGH_PROTECTION_KEYS = (
    "anp_nacional",
    "acp_privada",
    "acr_regional",
    "zona_reservada",
    "reservas_indigenas",
    "comunidades_nativas",
    "sigda_monumentos_arqueologicos",
    "qhapaq_nan",
    "ecosistemas_fragiles",
    "bosques_protectores",
)

_LEGAL_CACHE: dict[str, list[tuple[str, gpd.GeoDataFrame]]] = {}
_AMW_CACHE: dict[str, gpd.GeoDataFrame | None] = {}
_REF_POINTS_CACHE: dict[tuple[str, str], gpd.GeoDataFrame | None] = {}


def _load_ref_points(filename: str, target_crs: str) -> gpd.GeoDataFrame | None:
    """Load and cache optional point reference GeoJSONs from data/reference/ (REINFO, Pasivos, Airstrips)."""
    key = (filename, target_crs)
    if key in _REF_POINTS_CACHE:
        return _REF_POINTS_CACHE[key]
    path = REF_DIR / filename
    if not path.exists():
        _REF_POINTS_CACHE[key] = None
        return None
    try:
        gdf = gpd.read_file(path)
        if gdf.empty:
            _REF_POINTS_CACHE[key] = None
            return None
        if gdf.crs is None:
            gdf = gdf.set_crs("EPSG:4326")
        gdf_utm = gdf.to_crs(target_crs)
        _REF_POINTS_CACHE[key] = gdf_utm
        return gdf_utm
    except Exception as exc:
        print(f"[legal_overlay] Aviso: no se pudo leer {filename}: {exc}")
        _REF_POINTS_CACHE[key] = None
        return None


def _load_legal_layers(target_crs: str) -> list[tuple[str, gpd.GeoDataFrame]]:
    """Load and cache all official SERNANP / Indigenous / INGEMMET / Archaeology layers from data/legal/."""
    if target_crs in _LEGAL_CACHE:
        return _LEGAL_CACHE[target_crs]
    layers = []
    for ext in ("*.shp", "*.geojson", "*.gpkg"):
        for path in sorted(LEGAL_DIR.glob(ext)):
            try:
                gdf = gpd.read_file(path)
                if gdf.empty:
                    continue
                if gdf.crs is None:
                    gdf = gdf.set_crs("EPSG:4326")
                layers.append((path.stem, gdf.to_crs(target_crs)))
            except Exception as exc:
                print(f"[legal_overlay] Aviso: no se pudo leer {path.name}: {exc}")
    _LEGAL_CACHE[target_crs] = layers
    return layers


def _load_amw_reference(target_crs: str) -> gpd.GeoDataFrame | None:
    """Load and cache Amazon Mining Watch Peru historical catalog for novelty tagging."""
    if target_crs in _AMW_CACHE:
        return _AMW_CACHE[target_crs]
    amw_path = REF_DIR / "amazon_mining_watch_peru.geojson"
    if not amw_path.exists():
        _AMW_CACHE[target_crs] = None
        return None
    try:
        gdf = gpd.read_file(amw_path)
        if gdf.empty:
            _AMW_CACHE[target_crs] = None
            return None
        if gdf.crs is None:
            gdf = gdf.set_crs("EPSG:4326")
        gdf_utm = gdf.to_crs(target_crs)
        _AMW_CACHE[target_crs] = gdf_utm
        return gdf_utm
    except Exception as exc:
        print(f"[legal_overlay] Aviso: no se pudo leer AMW reference: {exc}")
        _AMW_CACHE[target_crs] = None
        return None


def _load_ports_utm(osm_ports_geojson: Path | None, target_crs: str) -> gpd.GeoDataFrame | None:
    if osm_ports_geojson is None or not osm_ports_geojson.exists():
        return None
    try:
        gdf = gpd.read_file(osm_ports_geojson)
        if gdf.empty:
            return None
        if gdf.crs is None:
            gdf = gdf.set_crs("EPSG:4326")
        return gdf.to_crs(target_crs)
    except Exception:
        return None


def _poly_stats(
    poly: Any,
    transform: Any,
    H: int,
    W: int,
    delta_sar: np.ndarray,
    s2_bsi: np.ndarray | None,
    s2_ndti: np.ndarray | None,
    s2_ndwi: np.ndarray | None,
    dist_river_m: np.ndarray | None,
    dem_elev: np.ndarray | None = None,
    dem_slope: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fast windowed raster stats inside one UTM polygon."""
    minx, miny, maxx, maxy = poly.bounds
    inv = ~transform
    c0f, r0f = inv * (minx, maxy)
    c1f, r1f = inv * (maxx, miny)
    c0 = max(0, int(np.floor(min(c0f, c1f))))
    c1 = min(W, int(np.ceil(max(c0f, c1f))) + 1)
    r0 = max(0, int(np.floor(min(r0f, r1f))))
    r1 = min(H, int(np.ceil(max(r0f, r1f))) + 1)
    if r1 <= r0 or c1 <= c0:
        return {}

    sub_h, sub_w = r1 - r0, c1 - c0
    sub_tf = transform * rasterio.Affine.translation(c0, r0)
    mask = rasterize([(poly, 1)], out_shape=(sub_h, sub_w), transform=sub_tf, fill=0, dtype="uint8").astype(bool)
    if not np.any(mask):
        mask[sub_h // 2, sub_w // 2] = True

    out: dict[str, Any] = {}
    sar_vals = delta_sar[r0:r1, c0:c1][mask]
    sar_fin = sar_vals[np.isfinite(sar_vals)]
    out["delta_vh_db"] = round(float(np.median(sar_fin)), 2) if len(sar_fin) else None

    if s2_bsi is not None and s2_ndti is not None:
        bsi_vals = s2_bsi[r0:r1, c0:c1][mask]
        ndti_vals = s2_ndti[r0:r1, c0:c1][mask]
        valid = np.isfinite(bsi_vals) & np.isfinite(ndti_vals)
        out["s2_valid_pct"] = round(float(valid.mean() * 100.0), 1)
        if np.any(valid):
            out["s2_bsi"] = round(float(np.median(bsi_vals[valid])), 3)
            out["s2_ndti"] = round(float(np.median(ndti_vals[valid])), 3)
        else:
            out["s2_bsi"] = None
            out["s2_ndti"] = None

        if s2_ndwi is not None:
            ndwi_vals = s2_ndwi[r0:r1, c0:c1][mask]
            w_fin = ndwi_vals[np.isfinite(ndwi_vals)]
            out["s2_ndwi_p90"] = round(float(np.percentile(w_fin, 90)), 3) if len(w_fin) else None
        else:
            out["s2_ndwi_p90"] = None
    else:
        out["s2_valid_pct"] = 0.0
        out["s2_bsi"] = None
        out["s2_ndti"] = None
        out["s2_ndwi_p90"] = None

    if dist_river_m is not None:
        dr_vals = dist_river_m[r0:r1, c0:c1][mask]
        out["dist_to_river_m"] = round(float(np.min(dr_vals)), 1)
    else:
        out["dist_to_river_m"] = None

    if dem_elev is not None:
        el_vals = dem_elev[r0:r1, c0:c1][mask]
        el_fin = el_vals[np.isfinite(el_vals)]
        out["elevation_m"] = round(float(np.median(el_fin)), 1) if len(el_fin) else None
    else:
        out["elevation_m"] = None

    if dem_slope is not None:
        sl_vals = dem_slope[r0:r1, c0:c1][mask]
        sl_fin = sl_vals[np.isfinite(sl_vals)]
        out["slope_deg"] = round(float(np.median(sl_fin)), 1) if len(sl_fin) else None
    else:
        out["slope_deg"] = None

    return out


def _valid_num(v: Any) -> float | None:
    if v is None:
        return None
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return None
    return fv if np.isfinite(fv) else None


def _classify_pre_triage(rec: dict[str, Any]) -> str:
    """Deterministic physical + optical + geometric + CNN pre-triage class for Amazonia and Arid/Andean biomes."""
    atype = rec.get("alert_type", "")
    biome = rec.get("biome", "amazonia")
    leg = str(rec.get("legal_status", "")).lower()
    in_protected = any(k in leg for k in HIGH_PROTECTION_KEYS)

    # --- Arid / Andean biome ---
    if biome == "arid_andean":
        if atype == "posible_relavera_o_poza_arida":
            return "RELAVERA_O_POZA_ANDINA_CANDIDATA"
        if in_protected:
            return "EXPANSION_ARIDA_EN_PATRIMONIO_O_ANP"
        d_vv = _valid_num(rec.get("delta_vh_db"))  # stores ΔVV for arid biome
        bsi = _valid_num(rec.get("s2_bsi"))
        if d_vv is not None and d_vv >= 3.8:
            return "INFRAESTRUCTURA_MINERA_ARIDA"
        if bsi is not None and bsi >= 0.10:
            return "DESMONTE_O_EXCAVACION_ARIDA"
        return "CAMBIO_ARIDO_POR_VERIFICAR"

    # --- Amazonia biome ---
    if atype == "posible_draga_cfar":
        if rec.get("near_port"):
            return "CERCA_DE_PUERTO_URBANO"
        return "POSIBLE_DRAGA_AISLADA"

    bsi = _valid_num(rec.get("s2_bsi"))
    ndti = _valid_num(rec.get("s2_ndti"))
    ndwi_p90 = _valid_num(rec.get("s2_ndwi_p90"))
    s2_pct = _valid_num(rec.get("s2_valid_pct")) or 0.0
    rect = _valid_num(rec.get("rectangularity")) or 0.0
    dist_r = _valid_num(rec.get("dist_to_river_m"))
    dvh = _valid_num(rec.get("delta_vh_db"))
    cnn_p = _valid_num(rec.get("cnn_mining_prob"))
    fus_p = _valid_num(rec.get("fusion_mining_prob"))

    # Strong lateral riverbank erosion / meander migration directly into active river channel (post-2021)
    if dist_r is not None and (
        (dist_r <= 85.0 and dvh is not None and dvh <= -7.0 and (bsi is None or bsi <= 0.025))
        or (dist_r <= 45.0 and (bsi is None or bsi <= 0.03) and (fus_p is None or fus_p < 0.55))
    ):
        return "EROSION_O_MARGEN_FLUVIAL"

    # Strong alluvial mining physical + CNN + SWIR-fusion signature
    is_mining_optical = (
        s2_pct >= 25.0
        and bsi is not None
        and rect < AGRO_RECTANGULARITY_MIN
        and (dist_r is None or dist_r <= 2500.0)
        and (fus_p is None or fus_p >= 0.40)
        and (
            (
                bsi >= 0.03
                and ((ndti is not None and ndti >= 0.03) or (ndwi_p90 is not None and ndwi_p90 >= -0.05))
                and (cnn_p is None or cnn_p >= CNN_MINING_LOW_PROB)
            )
            or (
                cnn_p is not None
                and cnn_p >= CNN_MINING_HIGH_PROB
                and (fus_p is None or fus_p >= 0.65)
                and bsi >= 0.01
                and ((ndti is not None and ndti >= 0.02) or (ndwi_p90 is not None and ndwi_p90 >= -0.08))
            )
        )
    )
    if is_mining_optical:
        return "MINERIA_ALUVIAL_CANDIDATA"

    if in_protected:
        return "TALA_EN_ANP_O_INDIGENA"

    if rect >= AGRO_RECTANGULARITY_MIN and (dist_r is None or dist_r > 300.0):
        return "PROBABLE_AGRICULTURA_O_PALMA"

    # AMW CNN or Multimodal SWIR-Fusion strongly rejects as non-mining on dry/inland patch
    if (
        s2_pct >= 25.0
        and (dist_r is None or dist_r > 250.0)
        and (
            (cnn_p is not None and cnn_p < CNN_MINING_LOW_PROB)
            or (fus_p is not None and fus_p < 0.25)
        )
    ):
        return "PROBABLE_AGRICULTURA_O_PALMA"

    if s2_pct >= 25.0 and bsi is not None and bsi < -0.05 and dvh is not None and dvh <= -3.5:
        return "DEFORESTACION_RECIENTE_POST_S2"

    if (
        s2_pct >= 25.0
        and bsi is not None
        and bsi < 0.02
        and (ndti is None or ndti < 0.015)
        and (dist_r is not None and dist_r > 800.0)
    ):
        return "PROBABLE_AGRICULTURA_O_PALMA"

    return "CAMBIO_COBERTURA_POR_VERIFICAR"


def _compute_confidence_score(rec: dict[str, Any]) -> int:
    """
    Deterministic multi-evidence forensic confidence score (0-100) combining SAR intensity,
    Sentinel-2 spectral indices, Earthrise/AMW CNN probability, topography, and geometry.
    """
    biome = rec.get("biome", "amazonia")
    atype = rec.get("alert_type", "")
    d_sar = _valid_num(rec.get("delta_vh_db"))
    bsi = _valid_num(rec.get("s2_bsi"))
    ndti = _valid_num(rec.get("s2_ndti"))
    cnn_p = _valid_num(rec.get("cnn_mining_prob"))
    rect = _valid_num(rec.get("rectangularity"))
    dist_r = _valid_num(rec.get("dist_to_river_m"))
    slope = _valid_num(rec.get("slope_deg"))

    if biome == "arid_andean":
        score = 35.0
        if atype == "posible_relavera_o_poza_arida":
            score += 35.0
        elif d_sar is not None and d_sar >= 4.5:
            score += 25.0
        elif d_sar is not None and d_sar >= 3.8:
            score += 15.0
        if bsi is not None and bsi >= 0.10:
            score += 15.0
        if slope is not None and slope <= 15.0:
            score += 10.0
        elif slope is not None and slope >= 24.0:
            score -= 15.0
        return int(np.clip(round(score), 5, 98))

    if atype == "posible_draga_cfar":
        score = 72.0 if not rec.get("near_port") else 22.0
        return int(score)

    score = 25.0
    if d_sar is not None and d_sar <= -4.5:
        score += 15.0
    elif d_sar is not None and d_sar <= -3.5:
        score += 8.0
    if bsi is not None and bsi >= 0.04:
        score += 18.0
    elif bsi is not None and bsi < -0.02:
        score -= 8.0
    if ndti is not None and ndti >= 0.03:
        score += 12.0
    if cnn_p is not None:
        score += (float(cnn_p) - 0.35) * 32.0
    fus_p = _valid_num(rec.get("fusion_mining_prob"))
    if fus_p is not None:
        score += (float(fus_p) - 0.45) * 32.0
    if dist_r is not None and dist_r <= 1000.0:
        score += 8.0
    if rect is not None and rect >= AGRO_RECTANGULARITY_MIN:
        score -= 20.0
    if slope is not None and slope >= 18.0:
        score -= 15.0
    if rec.get("pre_triage_class") in ("PROBABLE_AGRICULTURA_O_PALMA", "EROSION_O_MARGEN_FLUVIAL"):
        score = min(score, 32.0)
    return int(np.clip(round(score), 5, 99))


def vectorize_and_tag_alerts(
    zone: ZoneConfig,
    sar_alerts_tif: Path,
    sar_manifest: dict[str, Any],
    out_geojson: Path,
    s2_optical_tif: Path | None = None,
    jrc_water_tif: Path | None = None,
    osm_ports_geojson: Path | None = None,
    dem_slope_tif: Path | None = None,
) -> Path:
    """Convert SAR/Optical raster alerts to GeoJSON (WGS84) with hectares, physical/DEM/CNN stats, legal overlap, and AMW novelty."""
    with rasterio.open(sar_alerts_tif) as src:
        delta_sar = src.read(1)
        band2_mask = (src.read(2) > 0.5).astype(np.uint8)
        band3_mask = (src.read(3) >= 1.0).astype(np.uint8)
        transform = src.transform
        crs = src.crs
        H, W = src.height, src.width

    s2_bsi = s2_ndti = s2_ndwi = None
    if s2_optical_tif is not None and s2_optical_tif.exists():
        with rasterio.open(s2_optical_tif) as s2:
            if s2.height == H and s2.width == W:
                s2_bsi = s2.read(4)
                s2_ndti = s2.read(5)
                if s2.count >= 6:
                    s2_ndwi = s2.read(6)

    dist_river_m = None
    if jrc_water_tif is not None and jrc_water_tif.exists():
        with rasterio.open(jrc_water_tif) as jrc:
            if jrc.height == H and jrc.width == W:
                occ = jrc.read(1)
                river_ch = occ >= 25
                if np.any(river_ch):
                    dist_river_m = distance_transform_edt(~river_ch).astype(np.float32) * float(zone.pixel_size_m)

    dem_elev = dem_slope = None
    if dem_slope_tif is not None and dem_slope_tif.exists():
        with rasterio.open(dem_slope_tif) as dem:
            if dem.height == H and dem.width == W:
                dem_elev = dem.read(1)
                if dem.count >= 2:
                    dem_slope = dem.read(2)

    kernel = np.ones((3, 3), np.uint8)
    band2_mask = cv2.morphologyEx(band2_mask, cv2.MORPH_OPEN, kernel)
    if zone.biome == "arid_andean":
        band3_mask = cv2.morphologyEx(band3_mask, cv2.MORPH_OPEN, kernel)

    prefix = zone.zone_id.replace("basin_", "").replace("pilot_", "pil_").replace("arid_", "ard_")[:10]
    records: list[dict[str, Any]] = []

    if zone.biome == "arid_andean":
        # 1. Arid/Andean camps, processing plants, waste-rock dumps & fresh excavation
        for geom, _ in shapes(band2_mask, mask=band2_mask > 0, transform=transform):
            poly = shape(geom)
            area_ha = poly.area / 10000.0
            if area_ha >= ARID_MIN_AREA_HA:
                mrr_area = max(poly.minimum_rotated_rectangle.area, 1e-6)
                rect = round(float(poly.area / mrr_area), 3)
                stats = _poly_stats(
                    poly, transform, H, W, delta_sar, s2_bsi, s2_ndti, s2_ndwi, dist_river_m, dem_elev, dem_slope
                )
                records.append(
                    {
                        "id": f"{prefix}_inf_{len(records)+1:04d}",
                        "zone_id": zone.zone_id,
                        "zone_name": zone.display_name,
                        "biome": zone.biome,
                        "alert_type": "infraestructura_o_desmonte_arido",
                        "area_ha": round(area_ha, 3),
                        "rectangularity": rect,
                        **stats,
                        "relative_orbit": sar_manifest.get("relative_orbit"),
                        "orbit_state": sar_manifest.get("orbit_state"),
                        "current_dates": ",".join(sar_manifest.get("current_dates", [])),
                        "legal_status": "SIN_CAPA_LEGAL_CARGADA",
                        "novelty_status": "CORREDOR_ANDINO_ARIDO",
                        "near_port": False,
                        "dist_to_port_m": None,
                        "nearest_port_name": None,
                        "geometry": poly,
                    }
                )

        # 2. Arid/Andean new tailings / cyanidation ponds
        for geom, _ in shapes(band3_mask, mask=band3_mask > 0, transform=transform):
            poly = shape(geom)
            area_ha = poly.area / 10000.0
            if area_ha >= 0.15:
                mrr_area = max(poly.minimum_rotated_rectangle.area, 1e-6)
                rect = round(float(poly.area / mrr_area), 3)
                stats = _poly_stats(
                    poly, transform, H, W, delta_sar, s2_bsi, s2_ndti, s2_ndwi, dist_river_m, dem_elev, dem_slope
                )
                records.append(
                    {
                        "id": f"{prefix}_rel_{len(records)+1:04d}",
                        "zone_id": zone.zone_id,
                        "zone_name": zone.display_name,
                        "biome": zone.biome,
                        "alert_type": "posible_relavera_o_poza_arida",
                        "area_ha": round(area_ha, 3),
                        "rectangularity": rect,
                        **stats,
                        "relative_orbit": sar_manifest.get("relative_orbit"),
                        "orbit_state": sar_manifest.get("orbit_state"),
                        "current_dates": ",".join(sar_manifest.get("current_dates", [])),
                        "legal_status": "SIN_CAPA_LEGAL_CARGADA",
                        "novelty_status": "CORREDOR_ANDINO_ARIDO",
                        "near_port": False,
                        "dist_to_port_m": None,
                        "nearest_port_name": None,
                        "geometry": poly,
                    }
                )
    else:
        # 1. Amazonia persistent forest-to-mining pits
        for geom, _ in shapes(band2_mask, mask=band2_mask > 0, transform=transform):
            poly = shape(geom)
            area_ha = poly.area / 10000.0
            if area_ha >= MIN_PIT_AREA_HA:
                mrr_area = max(poly.minimum_rotated_rectangle.area, 1e-6)
                rect = round(float(poly.area / mrr_area), 3)
                stats = _poly_stats(
                    poly, transform, H, W, delta_sar, s2_bsi, s2_ndti, s2_ndwi, dist_river_m, dem_elev, dem_slope
                )
                records.append(
                    {
                        "id": f"{prefix}_pit_{len(records)+1:04d}",
                        "zone_id": zone.zone_id,
                        "zone_name": zone.display_name,
                        "biome": zone.biome,
                        "alert_type": "poza_o_tala_persistente",
                        "area_ha": round(area_ha, 3),
                        "rectangularity": rect,
                        **stats,
                        "relative_orbit": sar_manifest.get("relative_orbit"),
                        "orbit_state": sar_manifest.get("orbit_state"),
                        "current_dates": ",".join(sar_manifest.get("current_dates", [])),
                        "legal_status": "SIN_CAPA_LEGAL_CARGADA",
                        "novelty_status": "SIN_CATALOGO_AMW",
                        "near_port": False,
                        "dist_to_port_m": None,
                        "nearest_port_name": None,
                        "geometry": poly,
                    }
                )

        # 2. Amazonia single-pass CA-CFAR river dredges
        for geom, _ in shapes(band3_mask, mask=band3_mask > 0, transform=transform):
            poly = shape(geom)
            area_m2 = poly.area
            if MIN_DREDGE_AREA_M2 <= area_m2 <= MAX_DREDGE_AREA_M2:
                stats = _poly_stats(
                    poly, transform, H, W, delta_sar, s2_bsi, s2_ndti, s2_ndwi, dist_river_m, dem_elev, dem_slope
                )
                records.append(
                    {
                        "id": f"{prefix}_drg_{len(records)+1:04d}",
                        "zone_id": zone.zone_id,
                        "zone_name": zone.display_name,
                        "biome": zone.biome,
                        "alert_type": "posible_draga_cfar",
                        "area_ha": round(area_m2 / 10000.0, 4),
                        "rectangularity": None,
                        **stats,
                        "relative_orbit": sar_manifest.get("relative_orbit"),
                        "orbit_state": sar_manifest.get("orbit_state"),
                        "current_dates": ",".join(sar_manifest.get("current_dates", [])),
                        "legal_status": "SIN_CAPA_LEGAL_CARGADA",
                        "novelty_status": "SIN_CATALOGO_AMW",
                        "near_port": False,
                        "dist_to_port_m": None,
                        "nearest_port_name": None,
                        "geometry": poly,
                    }
                )

    if not records:
        empty = {"type": "FeatureCollection", "features": []}
        out_geojson.parent.mkdir(parents=True, exist_ok=True)
        out_geojson.write_text(json.dumps(empty, indent=2), encoding="utf-8")
        return out_geojson

    gdf_utm = gpd.GeoDataFrame(records, crs=crs)

    # Spatial join against official SERNANP / Indigenous / INGEMMET / SERFOR / Archaeology layers
    legal_layers = _load_legal_layers(str(crs))
    gdf_utm["catastro_estado"] = None
    gdf_utm["catastro_codigou"] = None
    if legal_layers:
        statuses = []
        cat_estados = []
        cat_codes = []
        for geom in gdf_utm.geometry:
            hits = []
            c_est = set()
            c_cod = []
            for name, lgdf in legal_layers:
                cand_idx = list(lgdf.sindex.intersection(geom.bounds))
                if cand_idx:
                    sub = lgdf.iloc[cand_idx]
                    mask_hit = sub.intersects(geom)
                    if mask_hit.any():
                        hits.append(name)
                        if "catastro_minero" in name.lower():
                            matched = sub[mask_hit]
                            for _, row in matched.iterrows():
                                raw_e = str(row.get("D_ESTADO") or row.get("d_estado") or row.get("LEYENDA") or row.get("leyenda") or "").upper()
                                if "TITUL" in raw_e:
                                    c_est.add("TITULADO")
                                elif "TRAM" in raw_e or "TRÁM" in raw_e:
                                    c_est.add("EN_TRAMITE")
                                elif "EXTING" in raw_e:
                                    c_est.add("EXTINGUIDO")
                                elif "BENEF" in raw_e:
                                    c_est.add("PLANTA_BENEFICIO")
                                cod = row.get("CODIGOU") or row.get("codigou")
                                if cod and str(cod) not in c_cod and len(c_cod) < 3:
                                    c_cod.append(str(cod))
            statuses.append(" | ".join(hits) if hits else "FUERA_DE_CAPAS_LEGALES")
            cat_estados.append(" | ".join(sorted(c_est)) if c_est else None)
            cat_codes.append(",".join(c_cod) if c_cod else None)
        gdf_utm["legal_status"] = statuses
        gdf_utm["catastro_estado"] = cat_estados
        gdf_utm["catastro_codigou"] = cat_codes

    # Novelty cross-check against Amazon Mining Watch historical Peru catalog (Amazonia zones)
    if zone.biome == "amazonia":
        amw_utm = _load_amw_reference(str(crs))
        if amw_utm is not None and not amw_utm.empty:
            nov_list = []
            for geom in gdf_utm.geometry:
                buf = geom.buffer(AMW_KNOWN_BUFFER_M)
                cand_idx = list(amw_utm.sindex.intersection(buf.bounds))
                is_known = bool(cand_idx and amw_utm.iloc[cand_idx].intersects(buf).any())
                nov_list.append("FOCO_CONOCIDO_EN_EXPANSION" if is_known else "POSIBLE_FOCO_NUEVO_2026")
            gdf_utm["novelty_status"] = nov_list

    # Proximity to river ports / settlements
    ports_utm = _load_ports_utm(osm_ports_geojson, str(crs))
    if ports_utm is not None and not ports_utm.empty:
        port_geoms = list(ports_utm.geometry)
        port_names = list(ports_utm.get("name", ["poblado"] * len(port_geoms)))
        near_flags, dist_list, name_list = [], [], []
        for geom in gdf_utm.geometry:
            dists = [geom.distance(pg) for pg in port_geoms]
            best_i = int(np.argmin(dists))
            best_d = round(float(dists[best_i]), 1)
            dist_list.append(best_d)
            name_list.append(str(port_names[best_i]))
            near_flags.append(best_d <= PORT_BUFFER_M)
        gdf_utm["near_port"] = near_flags
        gdf_utm["dist_to_port_m"] = dist_list
        gdf_utm["nearest_port_name"] = name_list

    # Cross-check against official MINEM REINFO declarations (within 500 m; aggregate counts & activity type only, no personal data)
    reinfo_utm = _load_ref_points("minem_reinfo_corridors.geojson", str(crs))
    gdf_utm["reinfo_nearby"] = False
    gdf_utm["reinfo_count_500m"] = 0
    gdf_utm["reinfo_dist_m"] = None
    gdf_utm["reinfo_tipo_act"] = None
    if reinfo_utm is not None and not reinfo_utm.empty:
        r_near, r_cnt, r_dist, r_act = [], [], [], []
        for geom in gdf_utm.geometry:
            buf = geom.buffer(500.0)
            cidx = list(reinfo_utm.sindex.intersection(buf.bounds))
            if cidx:
                sub = reinfo_utm.iloc[cidx]
                dists = [geom.distance(g) for g in sub.geometry]
                in_idx = [j for j, d in enumerate(dists) if d <= 500.0]
                if in_idx:
                    r_near.append(True)
                    r_cnt.append(len(in_idx))
                    r_dist.append(round(float(min(dists[j] for j in in_idx)), 1))
                    acts = sorted({str(sub.iloc[j].get("TIPO_ACT") or "").upper() for j in in_idx if sub.iloc[j].get("TIPO_ACT")})
                    r_act.append(" / ".join(acts) if acts else None)
                    continue
            r_near.append(False)
            r_cnt.append(0)
            r_dist.append(None)
            r_act.append(None)
        gdf_utm["reinfo_nearby"] = r_near
        gdf_utm["reinfo_count_500m"] = r_cnt
        gdf_utm["reinfo_dist_m"] = r_dist
        gdf_utm["reinfo_tipo_act"] = r_act

    # Cross-check against official MINEM Pasivos Ambientales Mineros (within 300 m)
    pasivos_utm = _load_ref_points("minem_pasivos_corridors.geojson", str(crs))
    gdf_utm["pasivo_nearby"] = False
    if pasivos_utm is not None and not pasivos_utm.empty:
        p_near = []
        for geom in gdf_utm.geometry:
            buf = geom.buffer(300.0)
            cidx = list(pasivos_utm.sindex.intersection(buf.bounds))
            hit = bool(cidx and any(geom.distance(g) <= 300.0 for g in pasivos_utm.iloc[cidx].geometry))
            p_near.append(hit)
        gdf_utm["pasivo_nearby"] = p_near

    # Distance to nearest clandestine Amazonian airstrip (Earthrise/AMW MIT dataset, within 25 km)
    gdf_utm["airstrip_dist_km"] = None
    if zone.biome == "amazonia":
        air_utm = _load_ref_points("amw_airstrips_peru.geojson", str(crs))
        if air_utm is not None and not air_utm.empty:
            air_geoms = list(air_utm.geometry)
            a_dists = []
            for geom in gdf_utm.geometry:
                d_km = min(geom.distance(ag) for ag in air_geoms) / 1000.0
                a_dists.append(round(float(d_km), 1) if d_km <= 25.0 else None)
            gdf_utm["airstrip_dist_km"] = a_dists

    # Local RTX 5060 PyTorch CNN + SWIR Multimodal Fusion scoring for Amazonia zones
    gdf_utm["cnn_mining_prob"] = None
    gdf_utm["fusion_mining_prob"] = None
    if zone.biome == "amazonia" and s2_optical_tif is not None and s2_optical_tif.exists():
        pts_xy = [(float(g.centroid.x), float(g.centroid.y)) for g in gdf_utm.geometry]
        gdf_utm["cnn_mining_prob"] = score_utm_centroids_cnn(s2_optical_tif, pts_xy)
        rows_for_fus = gdf_utm.drop(columns=["geometry"]).to_dict(orient="records")
        gdf_utm["fusion_mining_prob"] = score_amazonia_fusion(s2_optical_tif, rows_for_fus, pts_xy)

    # Assign automatic deterministic physical + CNN pre-triage class and multi-evidence confidence score
    rows_meta = gdf_utm.drop(columns=["geometry"]).to_dict(orient="records")
    pre_classes = [_classify_pre_triage(row) for row in rows_meta]
    gdf_utm["pre_triage_class"] = pre_classes
    for row, cls in zip(rows_meta, pre_classes):
        row["pre_triage_class"] = cls
    gdf_utm["confidence_score"] = [_compute_confidence_score(row) for row in rows_meta]

    centroids_wgs = gdf_utm.geometry.centroid.to_crs("EPSG:4326")
    gdf_wgs = gdf_utm.to_crs("EPSG:4326")
    gdf_wgs["lat"] = centroids_wgs.y.round(6)
    gdf_wgs["lon"] = centroids_wgs.x.round(6)
    gdf_wgs = gdf_wgs.sort_values("area_ha", ascending=False).reset_index(drop=True)

    out_geojson.parent.mkdir(parents=True, exist_ok=True)
    gdf_wgs.to_file(out_geojson, driver="GeoJSON")
    return out_geojson
