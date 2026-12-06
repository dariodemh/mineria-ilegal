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
    LEGAL_DIR,
    MAX_DREDGE_AREA_M2,
    MIN_DREDGE_AREA_M2,
    MIN_PIT_AREA_HA,
    PORT_BUFFER_M,
    REF_DIR,
    ZoneConfig,
)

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

    return out


def _classify_pre_triage(rec: dict[str, Any]) -> str:
    """Deterministic physical + optical + geometric pre-triage class for Amazonia and Arid/Andean biomes."""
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
        d_vv = rec.get("delta_vh_db")  # stores ΔVV for arid biome
        bsi = rec.get("s2_bsi")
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

    bsi = rec.get("s2_bsi")
    ndti = rec.get("s2_ndti")
    ndwi_p90 = rec.get("s2_ndwi_p90")
    s2_pct = float(rec.get("s2_valid_pct") or 0.0)
    rect = float(rec.get("rectangularity") or 0.0)
    dist_r = rec.get("dist_to_river_m")
    dvh = rec.get("delta_vh_db")

    # Strong lateral riverbank erosion / meander migration directly into active river channel (post-2021)
    if (
        dist_r is not None
        and dist_r <= 85.0
        and dvh is not None
        and dvh <= -7.0
        and (bsi is None or bsi <= 0.025)
    ):
        return "EROSION_O_MARGEN_FLUVIAL"

    # Strong alluvial mining physical signature: high bare soil + turbidity/water + non-rectangular + river corridor
    is_mining_optical = (
        s2_pct >= 25.0
        and bsi is not None
        and bsi >= 0.03
        and ((ndti is not None and ndti >= 0.03) or (ndwi_p90 is not None and ndwi_p90 >= -0.05))
        and rect < AGRO_RECTANGULARITY_MIN
        and (dist_r is None or dist_r <= 2000.0)
    )
    if is_mining_optical:
        return "MINERIA_ALUVIAL_CANDIDATA"

    if in_protected:
        return "TALA_EN_ANP_O_INDIGENA"

    if rect >= AGRO_RECTANGULARITY_MIN and (dist_r is None or dist_r > 300.0):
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


def vectorize_and_tag_alerts(
    zone: ZoneConfig,
    sar_alerts_tif: Path,
    sar_manifest: dict[str, Any],
    out_geojson: Path,
    s2_optical_tif: Path | None = None,
    jrc_water_tif: Path | None = None,
    osm_ports_geojson: Path | None = None,
) -> Path:
    """Convert SAR/Optical raster alerts to GeoJSON (WGS84) with hectares, physical stats, legal overlap, and AMW novelty."""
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
                stats = _poly_stats(poly, transform, H, W, delta_sar, s2_bsi, s2_ndti, s2_ndwi, dist_river_m)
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
                stats = _poly_stats(poly, transform, H, W, delta_sar, s2_bsi, s2_ndti, s2_ndwi, dist_river_m)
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
                stats = _poly_stats(poly, transform, H, W, delta_sar, s2_bsi, s2_ndti, s2_ndwi, dist_river_m)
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
                stats = _poly_stats(poly, transform, H, W, delta_sar, s2_bsi, s2_ndti, s2_ndwi, dist_river_m)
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

    # Spatial join against official SERNANP / Indigenous / INGEMMET / Archaeology layers
    legal_layers = _load_legal_layers(str(crs))
    if legal_layers:
        statuses = []
        for geom in gdf_utm.geometry:
            hits = []
            for name, lgdf in legal_layers:
                cand_idx = list(lgdf.sindex.intersection(geom.bounds))
                if cand_idx and lgdf.iloc[cand_idx].intersects(geom).any():
                    hits.append(name)
            statuses.append(" | ".join(hits) if hits else "FUERA_DE_CAPAS_LEGALES")
        gdf_utm["legal_status"] = statuses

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

    # Assign automatic deterministic physical pre-triage class
    gdf_utm["pre_triage_class"] = [
        _classify_pre_triage(row) for row in gdf_utm.drop(columns=["geometry"]).to_dict(orient="records")
    ]

    centroids_wgs = gdf_utm.geometry.centroid.to_crs("EPSG:4326")
    gdf_wgs = gdf_utm.to_crs("EPSG:4326")
    gdf_wgs["lat"] = centroids_wgs.y.round(6)
    gdf_wgs["lon"] = centroids_wgs.x.round(6)
    gdf_wgs = gdf_wgs.sort_values("area_ha", ascending=False).reset_index(drop=True)

    out_geojson.parent.mkdir(parents=True, exist_ok=True)
    gdf_wgs.to_file(out_geojson, driver="GeoJSON")
    return out_geojson
