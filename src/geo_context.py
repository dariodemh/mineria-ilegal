"""
Historical water dynamics (JRC Global Surface Water 1984-2021) and river ports/settlements (OSM)
to suppress river sandbar false positives and urban port vessels before manual/LLM audit.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import planetary_computer as pc
import pystac_client
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from config import PROC_DIR, ZoneConfig
from src.sar_io import STAC_URL, build_metric_grid

OVERPASS_MIRRORS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
)

# Curated Peruvian Amazon settlements/river ports inside study basins (fallback if Overpass rate-limits)
FALLBACK_PORTS_PERU: list[dict[str, Any]] = [
    {"name": "Santa María de Nieva", "lat": -4.5880, "lon": -77.8780, "kind": "town_port"},
    {"name": "Puerto Santa María de Nieva", "lat": -4.6130, "lon": -77.8685, "kind": "port"},
    {"name": "Confluencia Nieva-Marañón", "lat": -4.6020, "lon": -77.8720, "kind": "port"},
    {"name": "Juan Velasco Alvarado / Nieva", "lat": -4.5960, "lon": -77.8750, "kind": "town"},
    {"name": "Huampami (Cenepa)", "lat": -4.4680, "lon": -78.1750, "kind": "village"},
    {"name": "Puerto Galilea (Santiago)", "lat": -4.0220, "lon": -77.8480, "kind": "town_port"},
    {"name": "Yuyapichis", "lat": -9.6260, "lon": -74.9760, "kind": "town_port"},
    {"name": "Malecón Yuyapichis (Pachitea)", "lat": -9.6245, "lon": -74.9735, "kind": "port"},
    {"name": "Centro Poblado ribereño Pachitea Sur", "lat": -9.6520, "lon": -74.9385, "kind": "village_port"},
    {"name": "Puerto Inca", "lat": -9.3760, "lon": -74.9670, "kind": "town_port"},
    {"name": "Puerto Sira / Pachitea", "lat": -9.6190, "lon": -74.9710, "kind": "port"},
    {"name": "Tournavista (Pachitea)", "lat": -8.9320, "lon": -74.7060, "kind": "town_port"},
    {"name": "Codo del Pozuzo / Pachitea", "lat": -9.6690, "lon": -75.4620, "kind": "town"},
    {"name": "Curimaná", "lat": -8.4360, "lon": -75.1560, "kind": "town"},
    {"name": "Puerto Curimaná (Aguaytía)", "lat": -8.4310, "lon": -75.1490, "kind": "port"},
    {"name": "San Alejandro", "lat": -8.8260, "lon": -75.2110, "kind": "town"},
    {"name": "Monte Alegre / Neshuya", "lat": -8.6450, "lon": -74.9620, "kind": "town"},
    # Loreto (Nanay, Putumayo, Tigre)
    {"name": "Iquitos / Bellavista Nanay", "lat": -3.7020, "lon": -73.2490, "kind": "city_port"},
    {"name": "Santa Clara (Nanay)", "lat": -3.7840, "lon": -73.3380, "kind": "town_port"},
    {"name": "Santa María de Nanay", "lat": -3.8890, "lon": -73.6960, "kind": "village_port"},
    {"name": "Intuto (Río Tigre)", "lat": -3.5270, "lon": -74.7370, "kind": "town_port"},
    {"name": "El Estrecho (Putumayo)", "lat": -2.4500, "lon": -72.6680, "kind": "town_port"},
    # Madre de Dios / Cusco / Pasco
    {"name": "Laberinto (Madre de Dios)", "lat": -12.7110, "lon": -69.5850, "kind": "town_port"},
    {"name": "Mazuko (Inambari)", "lat": -13.0950, "lon": -70.3700, "kind": "town"},
    {"name": "Santa Rita Baja / La Pampa", "lat": -12.9120, "lon": -69.8980, "kind": "town"},
    {"name": "Boca Colorado", "lat": -12.6080, "lon": -70.4020, "kind": "town_port"},
    {"name": "Quincemil (Camanti)", "lat": -13.2260, "lon": -70.7610, "kind": "town"},
    {"name": "San Gabán", "lat": -13.4380, "lon": -70.4060, "kind": "town"},
    {"name": "Iscozacín (Palcazú)", "lat": -10.1830, "lon": -75.1490, "kind": "town_port"},
    # Andino / Árido
    {"name": "Ananea", "lat": -14.6790, "lon": -69.5350, "kind": "town"},
    {"name": "La Rinconada", "lat": -14.6310, "lon": -69.4460, "kind": "town"},
    {"name": "Pataz", "lat": -7.7370, "lon": -77.6110, "kind": "town"},
    {"name": "Parcoy / Retamas", "lat": -7.9970, "lon": -77.4660, "kind": "town"},
    {"name": "Secocha", "lat": -15.9790, "lon": -73.1780, "kind": "town"},
    {"name": "Nasca", "lat": -14.8310, "lon": -74.9380, "kind": "city"},
    {"name": "Ingenio", "lat": -14.6470, "lon": -75.0560, "kind": "town"},
    # Nuevos corredores v1.2
    {"name": "Huepetuhe", "lat": -12.9900, "lon": -70.5200, "kind": "town"},
    {"name": "Delta 1 / Pukiri", "lat": -12.7850, "lon": -70.4500, "kind": "town"},
    {"name": "Yutupis (Río Santiago)", "lat": -4.1600, "lon": -77.8100, "kind": "village_port"},
    {"name": "Huamachuco", "lat": -7.8120, "lon": -78.0480, "kind": "city"},
    {"name": "Quiruvilca", "lat": -7.9920, "lon": -78.3130, "kind": "town"},
    {"name": "Cajabamba", "lat": -7.6240, "lon": -78.0460, "kind": "city"},
    {"name": "Suyo", "lat": -4.5130, "lon": -80.0030, "kind": "town"},
    {"name": "Las Lomas", "lat": -4.6530, "lon": -80.2460, "kind": "town"},
    {"name": "Chala", "lat": -15.8600, "lon": -74.2490, "kind": "town"},
    {"name": "Relave (Ayacucho)", "lat": -15.6910, "lon": -74.0000, "kind": "town"},
]


def download_worldcover_context(zone: ZoneConfig) -> Path | None:
    """
    Download ESA WorldCover 10 m (2021 v200) land-cover classification from Planetary Computer
    aligned to the exact SAR UTM metric grid.
    Classes: 10=Tree, 20=Shrub, 30=Grassland, 40=Cropland, 50=Built-up, 60=Bare, 70=Snow/Ice, 80=Water.
    """
    out_path = PROC_DIR / f"{zone.zone_id}_worldcover.tif"
    if out_path.exists():
        return out_path

    grid = build_metric_grid(zone)
    catalog = pystac_client.Client.open(STAC_URL, modifier=pc.sign_inplace)
    items = list(catalog.search(collections=["esa-worldcover"], bbox=list(zone.bbox_wgs84)).items())
    # Prefer 2021 v200 tiles over 2020 v100
    items_2021 = [it for it in items if "2021" in it.id]
    chosen = items_2021 or items
    if not chosen:
        return None

    wc = np.zeros((grid["height"], grid["width"]), dtype=np.uint8)
    for item in chosen:
        if "map" not in item.assets:
            continue
        with rasterio.open(item.assets["map"].href) as src, WarpedVRT(
            src,
            crs=grid["crs"],
            transform=grid["transform"],
            width=grid["width"],
            height=grid["height"],
            resampling=Resampling.nearest,
        ) as vrt:
            arr = vrt.read(1)
            fill = (wc == 0) & (arr > 0)
            wc[fill] = arr[fill]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=grid["height"],
        width=grid["width"],
        count=1,
        dtype="uint8",
        crs=grid["crs"],
        transform=grid["transform"],
        compress="deflate",
        tiled=True,
    ) as dst:
        dst.write(wc, 1)
        dst.descriptions = ("esa_worldcover_2021",)
    return out_path


def download_dem_slope_context(zone: ZoneConfig) -> Path | None:
    """
    Download Copernicus DEM 30 m (cop-dem-glo-30) from Planetary Computer aligned to the exact
    10 m UTM grid, compute terrain slope in degrees, and save a 2-band GeoTIFF:
      Band 1: elevation_m (float32)
      Band 2: slope_deg   (float32, 0-90 deg)
    Used to suppress SAR layover/foreshortening and steep-hillside landslides (inspired by SERVIR RAMI).
    """
    out_path = PROC_DIR / f"{zone.zone_id}_dem_slope.tif"
    if out_path.exists():
        return out_path

    grid = build_metric_grid(zone)
    catalog = pystac_client.Client.open(STAC_URL, modifier=pc.sign_inplace)
    items = list(catalog.search(collections=["cop-dem-glo-30"], bbox=list(zone.bbox_wgs84)).items())
    if not items:
        return None

    elev = np.full((grid["height"], grid["width"]), np.nan, dtype=np.float32)
    for item in items:
        if "data" not in item.assets:
            continue
        with rasterio.open(item.assets["data"].href) as src, WarpedVRT(
            src,
            crs=grid["crs"],
            transform=grid["transform"],
            width=grid["width"],
            height=grid["height"],
            resampling=Resampling.bilinear,
            nodata=np.nan,
        ) as vrt:
            arr = vrt.read(1).astype(np.float32)
            fill = np.isnan(elev) & np.isfinite(arr)
            elev[fill] = arr[fill]

    if not np.isfinite(elev).any():
        return None

    # Fill isolated edge NaNs before computing finite-difference slope
    elev_filled = np.nan_to_num(elev, nan=float(np.nanmedian(elev)))
    px = float(zone.pixel_size_m)
    dz_dy, dz_dx = np.gradient(elev_filled, px, px)
    slope_deg = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy))).astype(np.float32)
    slope_deg[~np.isfinite(elev)] = np.nan

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=grid["height"],
        width=grid["width"],
        count=2,
        dtype="float32",
        crs=grid["crs"],
        transform=grid["transform"],
        nodata=np.nan,
        compress="deflate",
        tiled=True,
    ) as dst:
        dst.write(elev, 1)
        dst.write(slope_deg, 2)
        dst.descriptions = ("elevation_m", "slope_deg")
    return out_path


def download_jrc_water_context(zone: ZoneConfig) -> Path | None:
    """
    Download JRC Global Surface Water (occurrence 0-100%, max_extent 0/1) from Planetary Computer
    aligned to the exact SAR UTM metric grid (10 m).
    """
    out_path = PROC_DIR / f"{zone.zone_id}_jrc_water.tif"
    if out_path.exists():
        return out_path

    grid = build_metric_grid(zone)
    catalog = pystac_client.Client.open(STAC_URL, modifier=pc.sign_inplace)
    items = list(catalog.search(collections=["jrc-gsw"], bbox=list(zone.bbox_wgs84)).items())
    if not items:
        return None

    occ = np.zeros((grid["height"], grid["width"]), dtype=np.uint8)
    ext = np.zeros((grid["height"], grid["width"]), dtype=np.uint8)

    for item in items:
        if "occurrence" in item.assets:
            with rasterio.open(item.assets["occurrence"].href) as src, WarpedVRT(
                src,
                crs=grid["crs"],
                transform=grid["transform"],
                width=grid["width"],
                height=grid["height"],
                resampling=Resampling.nearest,
            ) as vrt:
                arr = vrt.read(1)
                valid = (arr <= 100) & (arr > occ)
                occ[valid] = arr[valid]

        if "extent" in item.assets:
            with rasterio.open(item.assets["extent"].href) as src, WarpedVRT(
                src,
                crs=grid["crs"],
                transform=grid["transform"],
                width=grid["width"],
                height=grid["height"],
                resampling=Resampling.nearest,
            ) as vrt:
                arr = vrt.read(1)
                ext = np.maximum(ext, (arr == 1).astype(np.uint8))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=grid["height"],
        width=grid["width"],
        count=2,
        dtype="uint8",
        crs=grid["crs"],
        transform=grid["transform"],
        compress="deflate",
        tiled=True,
    ) as dst:
        dst.write(occ, 1)
        dst.write(ext, 2)
        dst.descriptions = ("jrc_occurrence_pct", "jrc_max_extent")
    return out_path


def download_osm_settlements_ports(zone: ZoneConfig) -> Path:
    """
    Fetch settlements, river ports, piers, and ferry terminals from OSM Overpass mirrors
    (plus curated fallback for major Amazonia river towns) and cache as GeoJSON.
    """
    out_path = PROC_DIR / f"{zone.zone_id}_osm_ports.geojson"
    if out_path.exists():
        return out_path

    min_lon, min_lat, max_lon, max_lat = zone.bbox_wgs84
    # Expand search slightly (+0.02 deg ~ 2 km) to catch ports right on basin borders
    s, w, n, e = min_lat - 0.02, min_lon - 0.02, max_lat + 0.02, max_lon + 0.02
    query = (
        "[out:json][timeout:8];("
        f'node["place"~"city|town|village|hamlet|isolated_dwelling"]({s},{w},{n},{e});'
        f'node["waterway"~"dock|boatyard"]({s},{w},{n},{e});'
        f'node["amenity"~"ferry_terminal|port"]({s},{w},{n},{e});'
        f'node["man_made"="pier"]({s},{w},{n},{e});'
        f'way["landuse"="residential"]({s},{w},{n},{e});'
        ");out center;"
    )

    features: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    def _add_point(name: str, lat: float, lon: float, kind: str, source: str) -> None:
        key = (round(lat * 1000), round(lon * 1000))
        if key in seen:
            return
        seen.add(key)
        features.append(
            {
                "type": "Feature",
                "properties": {"name": name, "kind": kind, "source": source},
                "geometry": {"type": "Point", "coordinates": [round(lon, 6), round(lat, 6)]},
            }
        )

    # 1. Try Overpass mirrors sequentially
    for url in OVERPASS_MIRRORS:
        try:
            req = urllib.request.Request(
                url,
                data=urllib.parse.urlencode({"data": query}).encode("utf-8"),
                headers={"User-Agent": "amazonia-sar-forensics/1.1"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            for el in data.get("elements", []):
                lat = el.get("lat") or el.get("center", {}).get("lat")
                lon = el.get("lon") or el.get("center", {}).get("lon")
                if lat is None or lon is None:
                    continue
                tags = el.get("tags", {})
                name = tags.get("name") or tags.get("place") or tags.get("landuse") or "poblado_osm"
                kind = tags.get("place") or tags.get("waterway") or tags.get("amenity") or tags.get("man_made") or tags.get("landuse") or "settlement"
                _add_point(str(name), float(lat), float(lon), str(kind), "osm_overpass")
            break
        except Exception as exc:
            print(f"[geo_context] Overpass mirror {url} falló ({exc}), intentando siguiente...")

    # 2. Always merge curated Amazonia river towns inside expanded bbox
    for pt in FALLBACK_PORTS_PERU:
        if s <= pt["lat"] <= n and w <= pt["lon"] <= e:
            _add_point(pt["name"], pt["lat"], pt["lon"], pt["kind"], "curated_fallback")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return out_path
