"""
Builds lightweight static assets in docs/ for automatic GitHub Pages deployment:
- 4-panel evidence PNGs (SAR ΔVH | CFAR VV | Sentinel-2 RGB | NDTI Turbidity)
- Merged forensic GeoJSON enriched with Opus 5.5 audit & Neon visual review verdicts.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config import DOCS_DATA_DIR, DOCS_PATCHES_DIR, OUT_DIR, PROC_DIR, ZONES


def _render_4panel_patch(
    alert_id: str,
    zone_id: str,
    alert_type: str,
    lon: float,
    lat: float,
    sar_tif: Path,
    s2_tif: Path | None,
    s2_base_tif: Path | None = None,
    half_px: int = 32,
) -> str | None:
    """Render a compact 2x2 forensic evidence PNG into docs/patches/<alert_id>.png (zero empty purple panels)."""
    if not sar_tif.exists():
        return None
    import rasterio
    from pyproj import Transformer

    is_arid = ZONES.get(zone_id) is not None and ZONES[zone_id].biome == "arid_andean"

    with rasterio.open(sar_tif) as src:
        tr = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        ux, uy = tr.transform(lon, lat)
        py, px = src.index(ux, uy)
        win = rasterio.windows.Window(px - half_px, py - half_px, half_px * 2, half_px * 2)
        d_vh = src.read(1, window=win, boundless=True, fill_value=np.nan)
        drg = src.read(3, window=win, boundless=True, fill_value=0.0)

    # Panel 1: SAR ΔVH (Amazonia) or SAR ΔVV+ (Arid/Andean)
    vh_norm = np.clip((np.nan_to_num(d_vh, nan=0.0) + 6.0) / 12.0 * 255.0, 0, 255).astype(np.uint8)
    p1 = cv2.applyColorMap(vh_norm, cv2.COLORMAP_INFERNO)
    l1 = "SAR dVV+" if is_arid else "SAR dVH"

    # Read Sentinel-2 2026 (RGB + BSI + NDTI)
    bsi_arr = None
    if s2_tif is not None and s2_tif.exists():
        with rasterio.open(s2_tif) as s2:
            tr2 = Transformer.from_crs("EPSG:4326", s2.crs, always_xy=True)
            ux2, uy2 = tr2.transform(lon, lat)
            py2, px2 = s2.index(ux2, uy2)
            win2 = rasterio.windows.Window(px2 - half_px, py2 - half_px, half_px * 2, half_px * 2)
            rgb = np.transpose(s2.read([1, 2, 3], window=win2, boundless=True, fill_value=0.0), (1, 2, 0))
            bsi_arr = s2.read(4, window=win2, boundless=True, fill_value=0.0)
            ndti = s2.read(5, window=win2, boundless=True, fill_value=0.0)
        p3 = cv2.cvtColor(np.clip(np.nan_to_num(rgb) * 3.0 * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        ndti_norm = np.clip((np.nan_to_num(ndti) + 0.3) / 0.6 * 255.0, 0, 255).astype(np.uint8)
        p4 = cv2.applyColorMap(ndti_norm, cv2.COLORMAP_TURBO)
    else:
        blank = np.full_like(p1, 24)
        p3, p4 = blank.copy(), blank.copy()

    # Panel 2: Show CFAR VV / Relavera ONLY when Band 3 actually has detections;
    # otherwise show S2 2024 (Before) in arid zones or S2 BSI (bare soil) in Amazonia.
    has_band3 = alert_type in ("posible_draga_cfar", "posible_relavera_o_poza_arida") and bool(np.any(drg >= 1.0))
    l3 = "S2 RGB"
    if has_band3:
        drg_norm = np.clip(drg * 120.0, 0, 255).astype(np.uint8)
        p2 = cv2.applyColorMap(drg_norm, cv2.COLORMAP_VIRIDIS)
        l2 = "Relavera" if is_arid else "CFAR VV"
    elif is_arid and s2_base_tif is not None and s2_base_tif.exists():
        with rasterio.open(s2_base_tif) as s2b:
            trb = Transformer.from_crs("EPSG:4326", s2b.crs, always_xy=True)
            uxb, uyb = trb.transform(lon, lat)
            pyb, pxb = s2b.index(uxb, uyb)
            winb = rasterio.windows.Window(pxb - half_px, pyb - half_px, half_px * 2, half_px * 2)
            rgb24 = np.transpose(s2b.read([1, 2, 3], window=winb, boundless=True, fill_value=0.0), (1, 2, 0))
        p2 = cv2.cvtColor(np.clip(np.nan_to_num(rgb24) * 3.0 * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        l2 = "S2 2024"
        l3 = "S2 2026"
    elif bsi_arr is not None:
        bsi_norm = np.clip((np.nan_to_num(bsi_arr) + 0.3) / 0.6 * 255.0, 0, 255).astype(np.uint8)
        p2 = cv2.applyColorMap(bsi_norm, cv2.COLORMAP_TURBO)
        l2 = "S2 BSI"
    else:
        drg_norm = np.clip(drg * 120.0, 0, 255).astype(np.uint8)
        p2 = cv2.applyColorMap(drg_norm, cv2.COLORMAP_VIRIDIS)
        l2 = "Relavera" if is_arid else "CFAR VV"

    # Resize panels to 200x200 and add crisp labels
    panels = []
    for img, label in ((p1, l1), (p2, l2), (p3, l3), (p4, "S2 NDTI")):
        resized = cv2.resize(img, (200, 200), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(resized, (0, 0), (108, 22), (20, 20, 20), -1)
        cv2.putText(resized, label, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (241, 241, 241), 1, cv2.LINE_AA)
        panels.append(resized)

    grid = np.vstack([np.hstack([panels[0], panels[1]]), np.hstack([panels[2], panels[3]])])
    out_png = DOCS_PATCHES_DIR / f"{alert_id}.png"
    cv2.imwrite(str(out_png), grid)
    return f"patches/{alert_id}.png"


def build_github_pages_bundle(
    zone_geojsons: list[Path] | None = None,
    audit_json: Path | None = None,
    neon_json: Path | None = None,
    max_patches: int = 120,
    out_dir: Path | None = None,
    docs_data_dir: Path | None = None,
) -> Path:
    """Merge all zone alerts + audit verdicts into docs/data/alerts_forensic.geojson."""
    files = zone_geojsons or sorted(OUT_DIR.glob("alerts_*.geojson"))
    files = [f for f in files if f.name != "alerts_merged.geojson"]
    # Excluir pilot_panguana del paquete consolidado cuando basin_huanuco ya cubre exactamente esa zona
    if zone_geojsons is None and any(f.name == "alerts_basin_huanuco.geojson" for f in files):
        files = [f for f in files if f.name != "alerts_pilot_panguana.geojson"]

    audits: dict[str, dict[str, Any]] = {}
    audit_path = audit_json or (OUT_DIR / "alerts_audited.json")
    if audit_path.exists():
        raw_audit = json.loads(audit_path.read_text(encoding="utf-8"))
        for v in raw_audit.get("verdicts", []):
            audits[v["alert_id"]] = v

    neon_reviews: dict[str, dict[str, Any]] = {}
    neon_path = neon_json or (OUT_DIR / "neon_visual_review.json")
    if neon_path.exists():
        raw_neon = json.loads(neon_path.read_text(encoding="utf-8"))
        for item in raw_neon.get("reviews", []):
            neon_reviews[item["alert_id"]] = item

    merged_features: list[dict[str, Any]] = []

    for gf in files:
        if not gf.exists():
            continue
        fc = json.loads(gf.read_text(encoding="utf-8"))
        for feat in fc.get("features", []):
            props = feat.setdefault("properties", {})
            aid = props.get("id", f"alert_{len(merged_features)+1:04d}")

            if aid in audits:
                props["opus_classification"] = audits[aid].get("classification")
                props["opus_confidence"] = audits[aid].get("confidence")
                props["opus_rationale"] = audits[aid].get("rationale")
                props["opus_alt_explanation"] = audits[aid].get("alternative_explanation")

            if aid in neon_reviews:
                props["neon_label"] = neon_reviews[aid].get("label")
                if neon_reviews[aid].get("visual_notes"):
                    props["neon_notes"] = neon_reviews[aid].get("visual_notes")

            merged_features.append(feat)

    # Priorizar alertas auditadas, categoría física (Amazonía + Andino/Árido), novedad 2026 y protección legal
    triage_order = {
        "MINERIA_ALUVIAL_CANDIDATA": 5,
        "POSIBLE_DRAGA_AISLADA": 5,
        "RELAVERA_O_POZA_ANDINA_CANDIDATA": 5,
        "EXPANSION_ARIDA_EN_PATRIMONIO_O_ANP": 5,
        "INFRAESTRUCTURA_MINERA_ARIDA": 4,
        "DESMONTE_O_EXCAVACION_ARIDA": 4,
        "TALA_EN_ANP_O_INDIGENA": 4,
        "DEFORESTACION_RECIENTE_POST_S2": 3,
        "CAMBIO_COBERTURA_POR_VERIFICAR": 2,
        "CAMBIO_ARIDO_POR_VERIFICAR": 2,
        "PROBABLE_AGRICULTURA_O_PALMA": 1,
        "EROSION_O_MARGEN_FLUVIAL": 0,
        "CERCA_DE_PUERTO_URBANO": 0,
    }

    def _neon_tier(p: dict[str, Any]) -> int:
        nl = str(p.get("neon_label") or "")
        if not nl:
            return 2  # Unaudited: middle tier
        if any(k in nl for k in ("FALSO_POSITIVO", "AGRICULTURA", "CHACRA", "PLATAFORMA_O_CHACRA")):
            return 0  # Visually discarded -> send to bottom!
        if any(k in nl for k in ("CONFIRMADA", "CONFIRMADO", "POSIBLE_DRAGA", "DESMONTE", "INFRAESTRUCTURA", "PLATAFORMA")):
            return 4  # Visually confirmed / high-priority finding -> TOP!
        return 3  # Other reviewed (e.g. claro en ANP / inconcluso)

    def _priority(feat: dict[str, Any]) -> tuple[int, int, int, int, float]:
        p = feat.get("properties", {})
        nt = _neon_tier(p)
        has_audit = 1 if (p.get("opus_classification") and nt > 0) else 0
        tr = triage_order.get(str(p.get("pre_triage_class", "")), 2)
        leg = str(p.get("legal_status", "")).lower()
        legal_rank = (
            2
            if any(
                k in leg
                for k in (
                    "anp_nacional",
                    "acp_privada",
                    "acr_regional",
                    "zona_reservada",
                    "reservas_indigenas",
                    "comunidades_nativas",
                    "sigda_monumentos",
                    "qhapaq_nan",
                )
            )
            else (1 if "amortiguamiento" in leg else 0)
        )
        return (nt, has_audit, tr, legal_rank, float(p.get("area_ha") or 0.0))

    merged_features.sort(key=_priority, reverse=True)

    # Limpiar fichas obsoletas antes de renderizar las top max_patches priorizadas
    if max_patches > 0:
        for old_png in DOCS_PATCHES_DIR.glob("*.png"):
            old_png.unlink(missing_ok=True)

    # Renderizar primero TODAS las auditadas (incluso descartes para transparencia en filtro "Solo revisadas")
    # y luego el resto hasta max_patches en orden de prioridad.
    render_order = [f for f in merged_features if f.get("properties", {}).get("opus_classification")] + [
        f for f in merged_features if not f.get("properties", {}).get("opus_classification")
    ]
    patch_count = 0
    for feat in render_order:
        if patch_count >= max_patches:
            break
        props = feat.get("properties", {})
        aid = props.get("id", "")
        zid = props.get("zone_id", "")
        atype = props.get("alert_type", "")
        if zid in ZONES and "lat" in props and "lon" in props:
            sar_tif = PROC_DIR / f"{zid}_sar_alerts.tif"
            s2_tif = PROC_DIR / f"{zid}_s2_optical.tif"
            s2_base_tif = PROC_DIR / f"{zid}_s2_baseline.tif"
            rel_patch = _render_4panel_patch(
                aid,
                zid,
                atype,
                float(props["lon"]),
                float(props["lat"]),
                sar_tif,
                s2_tif,
                s2_base_tif=s2_base_tif if s2_base_tif.exists() else None,
            )
            if rel_patch:
                props["patch_url"] = rel_patch
                patch_count += 1

    def _round_coords(obj: Any) -> Any:
        if isinstance(obj, float):
            return round(obj, 5)
        if isinstance(obj, list):
            return [_round_coords(x) for x in obj]
        return obj

    for feat in merged_features:
        if "geometry" in feat and feat["geometry"] and "coordinates" in feat["geometry"]:
            feat["geometry"]["coordinates"] = _round_coords(feat["geometry"]["coordinates"])

    out_fc = {
        "type": "FeatureCollection",
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "total_alerts": len(merged_features),
            "patches_rendered": patch_count,
        },
        "features": merged_features,
    }

    target_out_dir = out_dir or OUT_DIR
    target_docs_data_dir = docs_data_dir or DOCS_DATA_DIR
    target_out_dir.mkdir(parents=True, exist_ok=True)
    target_docs_data_dir.mkdir(parents=True, exist_ok=True)

    compact_json = json.dumps(out_fc, separators=(",", ":"), ensure_ascii=False)
    (target_out_dir / "alerts_merged.geojson").write_text(compact_json, encoding="utf-8")
    docs_out = target_docs_data_dir / "alerts_forensic.geojson"
    docs_out.write_text(compact_json, encoding="utf-8")
    print(f"Paquete GitHub Pages actualizado: {docs_out} ({len(merged_features)} alertas, {patch_count} fichas PNG, {docs_out.stat().st_size/1024/1024:.2f} MB)")
    return docs_out


if __name__ == "__main__":
    build_github_pages_bundle()
