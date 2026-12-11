"""
Curated Public Web Showcase Builder for `mineria.dariomorales.com`.

Generates a strictly bounded set (default: 10 cases) of ultra-compact WebP illustrative
Before/After (2024 <-> 2026) + Sentinel-1 SAR aligned frames in `docs/planet_showcase/`
and metadata in `docs/data/planet_showcase.json` so visitors can drag the 2024 <-> 2026
curtain slider themselves and judge the visual evidence directly on the public site.

COMPLIANCE & LICENSE:
- Planet Education & Research Basic permits publishing static non-raw illustrative figures
  ("Permitted Imagery": JPEGs/WebPs/screenshots) for non-commercial research & educational
  storytelling with mandatory `© Planet Labs PBC` attribution.
- These curated WebP figures are stamped with `© Planet Labs PBC` and explicitly EXCLUDED
  from the MIT License in `LICENSE` and `docs/index.html`.
- Never exports raw GeoTIFFs, XYZ tile proxies, API keys, or mass imagery dumps.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from config import DOCS_DATA_DIR, DOCS_DIR, OUT_DIR
from src.planet_client import PlanetClient, QuotaGuard, meters_per_pixel
from src.planet_forensics import (
    _draw_overlay,
    _feature_centroid_and_span_m,
    _find_clean_scene_crop,
    choose_window_width_m,
    compute_exg_inside_polygon,
    estimate_onset_month,
    render_coregistered_sentinel_panel,
)

DOCS_SHOWCASE_DIR = DOCS_DIR / "planet_showcase"
WATERMARK_TEXT = "© Planet Labs PBC (E&R Non-Commercial)"


def _stamp_watermark(bgr: np.ndarray, text: str = WATERMARK_TEXT) -> np.ndarray:
    h, w = bgr.shape[:2]
    bar = np.full((18, w, 3), (14, 16, 20), dtype=np.uint8)
    cv2.putText(bar, text.replace("©", "(c)"), (6, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (200, 210, 220), 1, cv2.LINE_AA)
    return np.vstack([bgr, bar])


def _save_webp(bgr: np.ndarray, out_path: Path, quality: int = 82) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb).save(out_path, format="WEBP", quality=quality, method=6)


def pick_diverse_showcase_candidates(
    geojson_path: Path = DOCS_DATA_DIR / "alerts_forensic.geojson",
    limit: int = 10,
) -> list[dict[str, Any]]:
    """
    Pick visually unmistakable, geographically diverse mining / clearing highlights across Peru:
    - Excludes moving river dredges (whose optical capture date rarely coincides with SAR pass)
    - Prioritizes verified high-impact ANP / Qhapaq Nan / Comunidad Nativa / high-fusion alluvial
      and arid mining fronts across distinct corridors so visitors see Peru-wide reality.
    """
    data = json.loads(geojson_path.read_text(encoding="utf-8"))
    feats = data.get("features", [])
    by_id = {str(f.get("properties", {}).get("id", "")): f for f in feats}

    # Anchor with already visually verified dramatic ANP/Patrimonio cases
    anchor_ids = [
        "huanuco_pit_0047",   # Dramatic 0.84 ha fresh ANP clearing in Oct 2026 (invisible in S2!)
        "nanay_pit_0049",     # Crisp new 0.22 ha ANP clearing in Nanay rainforest
        "ard_nasca_inf_0107", # Clear desert earthworks in Qhapaq Nan heritage zone
    ]
    picked: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    used_zones: set[str] = set()

    for aid in anchor_ids:
        if aid in by_id:
            f = by_id[aid]
            picked.append(f)
            used_ids.add(aid)
            used_zones.add(str(f["properties"].get("zone_id", "")))

    # Score remaining candidates: high fusion_mining_prob + real bare soil (BSI) + medium-large area + new 2026 + legal sensitivity
    def _rank(f: dict[str, Any]) -> tuple[int, int, float, float]:
        p = f.get("properties", {})
        if p.get("alert_type") == "posible_draga_cfar":
            return (-1, 0, 0.0, 0.0)
        if str(p.get("pre_triage_class", "")) in ("PROBABLE_AGRICULTURA_O_PALMA", "EROSION_O_MARGEN_FLUVIAL", "CERCA_DE_PUERTO_URBANO"):
            return (-1, 0, 0.0, 0.0)
        is_arid = p.get("biome") == "arid_andean"
        area = float(p.get("area_ha") or 0.0)
        fus = float(p.get("fusion_mining_prob") or (0.82 if is_arid and p.get("alert_type") == "posible_relavera_o_poza_arida" else 0.0))
        bsi = float(p.get("s2_bsi") or 0.0)
        slope = float(p.get("slope_deg") or 0.0)
        dist_r = p.get("dist_to_river_m")
        if not is_arid and slope > 16.0:
            return (-1, 0, 0.0, 0.0)  # Avoid steep montane SAR layover FPs
        if not is_arid and dist_r is not None and float(dist_r) < 180.0 and fus < 0.70:
            return (-1, 0, 0.0, 0.0)  # Avoid natural riverbank meander erosion
        if area < 0.25 or area > 15.0:
            return (0, 0, fus, area)
        leg = str(p.get("legal_status") or "").lower()
        sensitive = 1 if any(k in leg for k in ("anp_nacional", "comunidades_nativas", "reservas_indigenas", "zona_amortiguamiento", "sigda", "qhapaq")) else 0
        is_new = 1 if p.get("novelty_status") == "POSIBLE_FOCO_NUEVO_2026" else 0
        good_optical = 1 if (is_arid or bsi >= 0.02 or fus >= 0.75) else 0
        area_bonus = 1 if area >= 0.45 else 0
        return (good_optical, sensitive + is_new + area_bonus, round(fus, 2), area)

    ranked = sorted([f for f in feats if str(f["properties"].get("id", "")) not in used_ids], key=_rank, reverse=True)

    # First pass: 1 showcase per distinct corridor for maximum national coverage
    for f in ranked:
        if len(picked) >= limit:
            break
        if _rank(f)[0] <= 0:
            continue
        zid = str(f["properties"].get("zone_id", ""))
        if zid in used_zones:
            continue
        picked.append(f)
        used_ids.add(str(f["properties"]["id"]))
        used_zones.add(zid)

    # Fill if needed
    for f in ranked:
        if len(picked) >= limit:
            break
        aid = str(f["properties"].get("id", ""))
        if aid in used_ids or _rank(f)[0] <= 0:
            continue
        picked.append(f)
        used_ids.add(aid)

    return picked[:limit]


def build_public_showcase(
    limit: int = 20,
    max_basemap_tiles: int | None = None,
    max_scene_tiles: int | None = None,
) -> Path:
    """Build curated 3 m Before/After showcase WebPs and JSON for `docs/index.html`."""
    radar_path = OUT_DIR / "planet_audit" / "mining_fronts_radar.json"
    alert_to_front: dict[str, Any] = {}
    if radar_path.exists():
        alert_to_front = json.loads(radar_path.read_text(encoding="utf-8")).get("alert_to_front", {})

    bm_cap = max_basemap_tiles if max_basemap_tiles is not None else max(120, limit * 16)
    sc_cap = max_scene_tiles if max_scene_tiles is not None else max(120, limit * 14)
    quota = QuotaGuard(max_basemap_tiles=bm_cap, max_scene_tiles=sc_cap)
    client = PlanetClient(quota=quota)
    available_mosaics = set(client.list_monthly_mosaics(years=(2024, 2025, 2026)))
    base_m = "global_monthly_2024_08_mosaic" if "global_monthly_2024_08_mosaic" in available_mosaics else sorted(available_mosaics)[0]
    check_months = [
        m
        for m in (
            "global_monthly_2024_08_mosaic",
            "global_monthly_2025_02_mosaic",
            "global_monthly_2025_08_mosaic",
            "global_monthly_2026_02_mosaic",
            "global_monthly_2026_07_mosaic",
            "global_monthly_2026_11_mosaic",
        )
        if m in available_mosaics
    ]

    candidates = pick_diverse_showcase_candidates(limit=limit)
    DOCS_SHOWCASE_DIR.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []

    for idx, feat in enumerate(candidates, start=1):
        p = feat.get("properties", {})
        aid = str(p.get("id", f"case_{idx}"))
        lon, lat, span_m = _feature_centroid_and_span_m(feat)
        area_ha = float(p.get("area_ha") or 0.0)
        atype = str(p.get("alert_type", ""))
        width_m = choose_window_width_m(area_ha, span_m, atype)
        crop_px_z16 = max(96, min(384, int(round(width_m / meters_per_pixel(lat, 16)))))
        crop_px_z15 = max(48, min(256, int(round(width_m / meters_per_pixel(lat, 15)))))

        try:
            _, sar_clean = render_coregistered_sentinel_panel(
                str(p.get("zone_id", "")), atype, feat["geometry"], lon, lat, width_m, out_size=340
            )
            crop24 = client.fetch_centered_crop("basemap", base_m, lon, lat, z=15, crop_px=crop_px_z15, single_tile_only=False)
            sc26, crop26 = _find_clean_scene_crop(client, lon, lat, "2026-05-01", "2026-12-31", crop_px=crop_px_z16, zoom=16)
            if not sc26 or not crop26:
                latest_m = check_months[-1]
                crop26 = client.fetch_centered_crop("basemap", latest_m, lon, lat, z=15, crop_px=crop_px_z15, single_tile_only=False)
                sc_id = latest_m
                sc_date = latest_m[15:22].replace("_", "-")
                sc_inst = "Basemap"
            else:
                sc_id = sc26["id"]
                sc_date = sc26["date"]
                sc_inst = sc26["instrument"]

            # Multi-period 2024 -> 2026 timeline frames (compact 340px WebPs, co-registered 1:1)
            months_lbl: list[str] = []
            exg_vals: list[float] = []
            timeline_frames: list[dict[str, str]] = []
            for mname in check_months:
                ym = mname[15:22].replace("_", "-")
                tc = crop24 if mname == base_m else client.fetch_centered_crop("basemap", mname, lon, lat, z=15, crop_px=crop_px_z15, single_tile_only=False)
                months_lbl.append(ym)
                exg_vals.append(compute_exg_inside_polygon(tc, feat["geometry"]))
                t_bgr = _stamp_watermark(
                    _draw_overlay(tc, feat["geometry"], lon, lat, "", width_m, out_size=340, contour_bgr=(134, 239, 172) if mname == base_m else (250, 204, 21), draw_label=False)
                )
                t_rel = f"planet_showcase/{aid}_t_{ym}.webp"
                _save_webp(t_bgr, DOCS_DIR / t_rel, quality=78)
                timeline_frames.append({"date": ym, "label": ym, "img": t_rel})
            onset, exg_drop = estimate_onset_month(months_lbl, exg_vals)

            before_bgr = _stamp_watermark(
                _draw_overlay(crop24, feat["geometry"], lon, lat, "", width_m, out_size=340, contour_bgr=(134, 239, 172), draw_label=False)
            )
            after_bgr = _stamp_watermark(
                _draw_overlay(crop26, feat["geometry"], lon, lat, "", width_m, out_size=340, contour_bgr=(250, 204, 21), draw_label=False)
            )

            _save_webp(before_bgr, DOCS_SHOWCASE_DIR / f"{aid}_before.webp")
            _save_webp(after_bgr, DOCS_SHOWCASE_DIR / f"{aid}_after.webp")
            _save_webp(_stamp_watermark(sar_clean, "Sentinel-1 SAR (Copernicus / ESA)"), DOCS_SHOWCASE_DIR / f"{aid}_sar.webp")
            # Append the crisp 3 m daily scene as the final high-res frame in the timeline scrubber
            timeline_frames.append({"date": sc_date, "label": f"3m · {sc_date}", "img": f"planet_showcase/{aid}_after.webp"})

            fmeta = alert_to_front.get(aid, {})
            items.append(
                {
                    "id": aid,
                    "zone_id": str(p.get("zone_id", "")),
                    "zone_name": str(p.get("zone_name", "")),
                    "biome": str(p.get("biome", "")),
                    "alert_type": atype,
                    "area_ha": round(area_ha, 2),
                    "window_width_m": int(round(width_m)),
                    "lon": round(lon, 6),
                    "lat": round(lat, 6),
                    "delta_vh_db": p.get("delta_vh_db"),
                    "fusion_mining_prob": p.get("fusion_mining_prob"),
                    "legal_status": str(p.get("legal_status", "")),
                    "catastro_estado": str(p.get("catastro_estado", "")),
                    "reinfo_nearby": bool(p.get("reinfo_nearby")),
                    "novelty_status": str(p.get("novelty_status", "")),
                    "front_id": fmeta.get("front_id"),
                    "border_threat": fmeta.get("border_threat"),
                    "nearest_protected": fmeta.get("nearest_protected_str"),
                    "before_date": base_m[15:22].replace("_", "-"),
                    "after_date": sc_date,
                    "scene_id": sc_id,
                    "instrument": sc_inst,
                    "estimated_onset_month": onset,
                    "exg_drop": exg_drop,
                    "before_img": f"planet_showcase/{aid}_before.webp",
                    "after_img": f"planet_showcase/{aid}_after.webp",
                    "sar_img": f"planet_showcase/{aid}_sar.webp",
                    "timeline": timeline_frames,
                }
            )
            print(f"  [{idx:02d}/{len(candidates)}] {aid} ({p.get('zone_id')}) | {area_ha:.2f} ha | 3m={sc_date} | onset={onset or '-'}")
        except Exception as exc:
            print(f"  [!] Skipped {aid}: {exc}")

    # Remove orphaned WebPs no longer referenced in items to keep docs/ lean
    referenced = set()
    for it in items:
        for k in ("before_img", "after_img", "sar_img"):
            if it.get(k):
                referenced.add((DOCS_DIR / it[k]).resolve())
        for t in it.get("timeline", []):
            if t.get("img"):
                referenced.add((DOCS_DIR / t["img"]).resolve())
    for old_f in DOCS_SHOWCASE_DIR.glob("*.webp"):
        if old_f.resolve() not in referenced:
            old_f.unlink(missing_ok=True)

    quota.save()
    out_json = DOCS_DATA_DIR / "planet_showcase.json"
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "attribution": "© Planet Labs PBC — Education & Research (Uso ilustrativo no comercial, excluido de licencia MIT)",
        "cases": items,
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[web_showcase_builder] Saved {len(items)} public 3m showcase cases -> {out_json}")
    print(f"[web_showcase_builder] Session quota: {json.dumps(quota.summary()['session'])}")
    return out_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Build curated 3m Before/After showcase for docs/index.html")
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    build_public_showcase(limit=args.limit)


if __name__ == "__main__":
    main()
