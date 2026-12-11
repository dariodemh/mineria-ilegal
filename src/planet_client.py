"""
Optional Planet Labs API client for local 3 m forensic verification & monthly timelines.

LICENSE SEPARATION NOTICE:
- This Python source code is licensed under MIT as part of the `mineria-ilegal` repository.
- Any imagery, tiles, or data retrieved via your personal `PL_API_KEY` remain subject to your
  Planet Labs license (e.g., Education & Research Basic — strictly non-commercial, mandatory
  `© Planet Labs PBC` attribution, no redistribution of raw imagery/tiles).
- All cached tiles and visual audit artifacts are stored strictly inside gitignored local folders
  (`data/planet/` and `outputs/planet_audit/`) and must NEVER be committed to Git or `docs/`.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from PIL import Image

from config import DATA_DIR, OUT_DIR

PLANET_CACHE_DIR = DATA_DIR / "planet" / "tile_cache"
PLANET_AUDIT_DIR = OUT_DIR / "planet_audit"
QUOTA_LEDGER_PATH = PLANET_AUDIT_DIR / "quota_ledger.json"

for _d in (PLANET_CACHE_DIR, PLANET_AUDIT_DIR):
    _d.mkdir(parents=True, exist_ok=True)


class QuotaExceededError(RuntimeError):
    """Raised before issuing a Planet tile request that would breach the session budget."""


def lonlat_to_tile_float(lon: float, lat: float, z: int) -> tuple[float, float]:
    """Convert WGS84 (lon, lat) to continuous Web Mercator tile coordinates at zoom z."""
    n = float(1 << z)
    tx = (lon + 180.0) / 360.0 * n
    lat_clamped = max(min(lat, 85.05112878), -85.05112878)
    lat_rad = math.radians(lat_clamped)
    ty = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
    return tx, ty


def lonlat_to_pixel(lon: float, lat: float, z: int, tile_size: int = 256) -> tuple[float, float]:
    """Convert WGS84 (lon, lat) to global Web Mercator pixel coordinates at zoom z."""
    tx, ty = lonlat_to_tile_float(lon, lat, z)
    return tx * tile_size, ty * tile_size


def meters_per_pixel(lat: float, z: int) -> float:
    """Approximate ground sampling distance (m/px) for Web Mercator zoom z at latitude lat."""
    return 156543.03392 * math.cos(math.radians(lat)) / (1 << z)


@dataclass
class CropResult:
    """Stitched RGB image centered on (lon, lat) with exact pixel projection helper."""

    image: np.ndarray  # H x W x 3 uint8 RGB
    zoom: int
    origin_px_x: float  # global Web Mercator pixel x of image col 0
    origin_px_y: float  # global Web Mercator pixel y of image row 0
    tiles_used: int
    tiles_from_cache: int
    valid_fraction: float  # fraction of non-transparent / non-black pixels

    def lonlat_to_local_px(self, lon: float, lat: float) -> tuple[float, float]:
        gx, gy = lonlat_to_pixel(lon, lat, self.zoom)
        return gx - self.origin_px_x, gy - self.origin_px_y


@dataclass
class QuotaGuard:
    """Tracks session and cumulative Planet tile fetches so quota is never spent accidentally."""

    max_basemap_tiles: int = 300
    max_scene_tiles: int = 250
    ledger_path: Path = QUOTA_LEDGER_PATH
    session_basemap_tiles: int = 0
    session_scene_tiles: int = 0
    session_cache_hits: int = 0
    session_searches: int = 0
    _ledger: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._load_ledger()

    def _load_ledger(self) -> None:
        if self.ledger_path.exists():
            try:
                self._ledger = json.loads(self.ledger_path.read_text(encoding="utf-8"))
                return
            except Exception:
                pass
        self._ledger = {
            "total_basemap_tiles": 0,
            "total_scene_tiles": 0,
            "total_cache_hits": 0,
            "total_searches": 0,
            "total_download_km2": 0.0,
            "updated_at": None,
        }

    def save(self) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self._ledger["updated_at"] = datetime.now(timezone.utc).isoformat()
        self.ledger_path.write_text(json.dumps(self._ledger, indent=2), encoding="utf-8")

    def check_and_record_tile(self, kind: str) -> None:
        if kind == "basemap":
            if self.session_basemap_tiles + 1 > self.max_basemap_tiles:
                raise QuotaExceededError(
                    f"Basemap tile session limit reached ({self.max_basemap_tiles}). "
                    "Increase --max-basemap-tiles explicitly to continue."
                )
            self.session_basemap_tiles += 1
            self._ledger["total_basemap_tiles"] = int(self._ledger.get("total_basemap_tiles", 0)) + 1
        elif kind == "scene":
            if self.session_scene_tiles + 1 > self.max_scene_tiles:
                raise QuotaExceededError(
                    f"Scene tile session limit reached ({self.max_scene_tiles}). "
                    "Increase --max-scene-tiles explicitly to continue."
                )
            self.session_scene_tiles += 1
            self._ledger["total_scene_tiles"] = int(self._ledger.get("total_scene_tiles", 0)) + 1
        else:
            raise ValueError(f"Unknown tile kind: {kind}")

    def record_cache_hit(self) -> None:
        self.session_cache_hits += 1
        self._ledger["total_cache_hits"] = int(self._ledger.get("total_cache_hits", 0)) + 1

    def record_search(self) -> None:
        self.session_searches += 1
        self._ledger["total_searches"] = int(self._ledger.get("total_searches", 0)) + 1

    def summary(self) -> dict[str, Any]:
        return {
            "session": {
                "basemap_tiles": self.session_basemap_tiles,
                "scene_tiles": self.session_scene_tiles,
                "cache_hits": self.session_cache_hits,
                "searches_zero_quota": self.session_searches,
            },
            "cumulative": dict(self._ledger),
        }


def _safe_id(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


class PlanetClient:
    """Minimal, quota-guarded Planet API client (Data API search + Basemap/Scene XYZ tiles)."""

    def __init__(
        self,
        api_key: str | None = None,
        cache_dir: Path = PLANET_CACHE_DIR,
        quota: QuotaGuard | None = None,
        timeout: int = 25,
    ) -> None:
        load_dotenv(".env")
        self.api_key = (api_key or os.environ.get("PL_API_KEY", "")).strip()
        if not self.api_key:
            raise RuntimeError(
                "PL_API_KEY not found. Add PL_API_KEY=... to your local .env file (never commit it)."
            )
        self._auth_header = "Basic " + base64.b64encode(f"{self.api_key}:".encode("utf-8")).decode("ascii")
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.quota = quota or QuotaGuard()
        self.timeout = timeout

    def _json_request(self, url: str, body: dict[str, Any] | None = None, retries: int = 3) -> dict[str, Any]:
        headers = {"Authorization": self._auth_header}
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode("utf-8")

        last_err: Exception | None = None
        for attempt in range(retries):
            req = urllib.request.Request(url, data=data, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise
            except Exception as exc:
                last_err = exc
                if attempt + 1 < retries:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                raise
        raise RuntimeError(f"Planet API request failed: {last_err}")

    def list_monthly_mosaics(self, years: tuple[int, ...] = (2024, 2025, 2026)) -> list[str]:
        """List available `global_monthly_YYYY_MM_mosaic` basemaps (0 quota)."""
        found: set[str] = set()
        for yr in years:
            self.quota.record_search()
            url = f"https://api.planet.com/basemaps/v1/mosaics?name__contains=global_monthly_{yr}&_page_size=25"
            res = self._json_request(url)
            for m in res.get("mosaics", []):
                name = str(m.get("name", ""))
                if re.fullmatch(r"global_monthly_\d{4}_\d{2}_mosaic", name):
                    found.add(name)
        return sorted(found)

    def search_best_scenes(
        self,
        lon: float,
        lat: float,
        start_date: str,
        end_date: str,
        max_cloud: float = 0.15,
        limit: int = 15,
    ) -> list[dict[str, Any]]:
        """
        Search clean `PSScene` captures covering (lon, lat) via Planet Data API (0 quota).
        Returns scenes sorted by instrument quality (`PSB.SD` preferred), clear_percent, cloud_cover, recency.
        """
        self.quota.record_search()
        body = {
            "item_types": ["PSScene"],
            "filter": {
                "type": "AndFilter",
                "config": [
                    {
                        "type": "GeometryFilter",
                        "field_name": "geometry",
                        "config": {"type": "Point", "coordinates": [float(lon), float(lat)]},
                    },
                    {
                        "type": "DateRangeFilter",
                        "field_name": "acquired",
                        "config": {"gte": f"{start_date}T00:00:00Z", "lte": f"{end_date}T23:59:59Z"},
                    },
                    {
                        "type": "RangeFilter",
                        "field_name": "cloud_cover",
                        "config": {"lte": float(max_cloud)},
                    },
                    {
                        "type": "StringInFilter",
                        "field_name": "quality_category",
                        "config": ["standard"],
                    },
                    {
                        "type": "PermissionFilter",
                        "config": ["assets.ortho_visual:download"],
                    },
                ],
            },
        }
        res = self._json_request(
            f"https://api.planet.com/data/v1/quick-search?_page_size={max(limit, 10)}",
            body=body,
        )
        feats = res.get("features", [])

        def _score(feat: dict[str, Any]) -> tuple[int, float, float, str]:
            p = feat.get("properties", {})
            inst = str(p.get("instrument", ""))
            is_superdove = 1 if inst == "PSB.SD" else 0
            clear_pct = float(p.get("clear_percent", 100.0 * (1.0 - float(p.get("cloud_cover", 1.0)))))
            cloud = float(p.get("cloud_cover", 1.0))
            acq = str(p.get("acquired", ""))
            return (is_superdove, round(clear_pct, 1), -cloud, acq)

        feats.sort(key=_score, reverse=True)
        out: list[dict[str, Any]] = []
        for f in feats[:limit]:
            p = f.get("properties", {})
            out.append(
                {
                    "id": f["id"],
                    "acquired": str(p.get("acquired", "")),
                    "date": str(p.get("acquired", ""))[:10],
                    "instrument": str(p.get("instrument", "")),
                    "cloud_cover": float(p.get("cloud_cover", 1.0)),
                    "clear_percent": p.get("clear_percent"),
                    "pixel_resolution": p.get("pixel_resolution", 3.0),
                    "sun_elevation": p.get("sun_elevation"),
                }
            )
        return out

    def _tile_cache_path(self, kind: str, identifier: str, z: int, x: int, y: int) -> Path:
        return self.cache_dir / kind / _safe_id(identifier) / str(z) / f"{x}_{y}.png"

    def fetch_tile(self, kind: str, identifier: str, z: int, x: int, y: int) -> tuple[np.ndarray, bool]:
        """
        Fetch one 256x256 RGBA tile from local disk cache or Planet Tile Service.
        Returns (rgba_uint8_array, was_cached).
        """
        cpath = self._tile_cache_path(kind, identifier, z, x, y)
        if cpath.exists():
            self.quota.record_cache_hit()
            with Image.open(cpath) as im:
                return np.array(im.convert("RGBA"), dtype=np.uint8), True

        if kind == "basemap":
            url = (
                f"https://tiles.planet.com/basemaps/v1/planet-tiles/"
                f"{identifier}/gmap/{z}/{x}/{y}.png?api_key={self.api_key}"
            )
        elif kind == "scene":
            url = f"https://tiles.planet.com/data/v1/PSScene/{identifier}/{z}/{x}/{y}.png?api_key={self.api_key}"
        else:
            raise ValueError(f"Unsupported tile kind: {kind}")

        self.quota.check_and_record_tile(kind)
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=self.timeout) as resp:
                    raw = resp.read()
                cpath.parent.mkdir(parents=True, exist_ok=True)
                cpath.write_bytes(raw)
                with Image.open(io.BytesIO(raw)) as im:
                    return np.array(im.convert("RGBA"), dtype=np.uint8), False
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code == 404:
                    # Empty/outside-footprint tile: return transparent 256x256
                    return np.zeros((256, 256, 4), dtype=np.uint8), False
                if exc.code in (429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise
            except Exception as exc:
                last_err = exc
                if attempt < 2:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                raise
        raise RuntimeError(f"Failed to fetch Planet tile {kind}/{identifier}/{z}/{x}/{y}: {last_err}")

    def fetch_centered_crop(
        self,
        kind: str,
        identifier: str,
        lon: float,
        lat: float,
        z: int,
        crop_px: int = 256,
        single_tile_only: bool = False,
    ) -> CropResult:
        """
        Fetch a centered `crop_px x crop_px` RGB crop around (lon, lat) at zoom z.
        When `single_tile_only=True`, fetches strictly 1 tile (shifted if near tile edge so the alert
        always stays inside the returned 256x256 tile) — guarantees 1 tile/timestamp for timelines.
        """
        tile_size = 256
        gx, gy = lonlat_to_pixel(lon, lat, z, tile_size)

        if single_tile_only:
            tx = int(math.floor(gx / tile_size))
            ty = int(math.floor(gy / tile_size))
            rgba, cached = self.fetch_tile(kind, identifier, z, tx, ty)
            rgb = rgba[:, :, :3].copy()
            alpha = rgba[:, :, 3]
            valid = float(np.mean((alpha > 10) & (np.max(rgb, axis=2) > 3)))
            return CropResult(
                image=rgb,
                zoom=z,
                origin_px_x=float(tx * tile_size),
                origin_px_y=float(ty * tile_size),
                tiles_used=0 if cached else 1,
                tiles_from_cache=1 if cached else 0,
                valid_fraction=valid,
            )

        half = crop_px / 2.0
        x0 = int(math.floor(gx - half))
        y0 = int(math.floor(gy - half))
        x1 = x0 + crop_px
        y1 = y0 + crop_px

        tx_min = int(math.floor(x0 / tile_size))
        tx_max = int(math.floor((x1 - 1) / tile_size))
        ty_min = int(math.floor(y0 / tile_size))
        ty_max = int(math.floor((y1 - 1) / tile_size))

        mosaic_w = (tx_max - tx_min + 1) * tile_size
        mosaic_h = (ty_max - ty_min + 1) * tile_size
        canvas = np.zeros((mosaic_h, mosaic_w, 4), dtype=np.uint8)

        tiles_used = 0
        tiles_cached = 0
        for ty in range(ty_min, ty_max + 1):
            for tx in range(tx_min, tx_max + 1):
                rgba, cached = self.fetch_tile(kind, identifier, z, tx, ty)
                if cached:
                    tiles_cached += 1
                else:
                    tiles_used += 1
                ox = (tx - tx_min) * tile_size
                oy = (ty - ty_min) * tile_size
                canvas[oy : oy + tile_size, ox : ox + tile_size] = rgba

        crop_x = x0 - tx_min * tile_size
        crop_y = y0 - ty_min * tile_size
        patch = canvas[crop_y : crop_y + crop_px, crop_x : crop_x + crop_px]
        rgb = patch[:, :, :3].copy()
        alpha = patch[:, :, 3]
        valid = float(np.mean((alpha > 10) & (np.max(rgb, axis=2) > 3)))

        return CropResult(
            image=rgb,
            zoom=z,
            origin_px_x=float(x0),
            origin_px_y=float(y0),
            tiles_used=tiles_used,
            tiles_from_cache=tiles_cached,
            valid_fraction=valid,
        )
