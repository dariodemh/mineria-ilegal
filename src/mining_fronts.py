"""
Active Mining Fronts & Protected Border-Invasion Radar (100% Open Data — MIT safe).

Turns thousands of isolated SAR/S2 alert polygons into named Active Mining Fronts with:
- Spatial clustering per corridor (1,200 m radius in metric UTM)
- Exact minimum distance (meters) from each front to Peru's official protected boundaries:
  * SERNANP ANP Nacionales Definitivas
  * Comunidades Nativas (SERNANP / IBC)
  * Reservas Indígenas / PIACI
  * Qhapaq Ñan & Monumentos Arqueológicos (SIGDA)
- Border Invasion Threat level: INVASION_ACTIVA (0 m), AMENAZA_INMINENTE (<=500 m),
  APROXIMACION (<=2,000 m), ZONA_EXTERNA (>2,000 m)
- REINFO coverage %, INGEMMET cadastral breakdown, new-2026 expansion ratio & urgency score (0-100).

Outputs:
- `docs/data/mining_fronts.json` (open Copernicus + official Peruvian state data, safe for public web)
- `outputs/planet_audit/mining_fronts_radar.json` (full alert->front lookup for forensic dossiers)
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
from shapely.geometry import Point, MultiPoint, shape
from shapely.strtree import STRtree

from config import DOCS_DATA_DIR, LEGAL_DIR, OUT_DIR, ZONES

PROTECTED_LAYERS: list[tuple[str, str, str]] = [
    ("anp", "sernanp_anp_nacional_definitiva.geojson", "ANP Nacional"),
    ("ccnn", "sernanp_comunidades_nativas.geojson", "Comunidad Nativa"),
    ("piaci", "sernanp_reservas_indigenas.geojson", "Reserva Indigena/PIACI"),
    ("qhapaq", "sernanp_qhapaq_nan.geojson", "Qhapaq Nan"),
    ("sigda", "sigda_monumentos_arqueologicos.geojson", "SIGDA Patrimonio"),
]

NAME_CANDIDATE_KEYS = (
    "anp_nomb",
    "mc_nomb",
    "ri_nomb",
    "nomb_map",
    "tramnomb",
    "stranomb",
    "nombre",
    "NOMBRE",
    "NOM_CCNN",
    "NAME",
    "name",
)


@dataclass
class MiningFront:
    front_id: str
    zone_id: str
    zone_name: str
    biome: str
    centroid_lon: float
    centroid_lat: float
    alert_count: int
    total_area_ha: float
    new_2026_count: int
    new_2026_pct: float
    dredge_count: int
    no_reinfo_pct: float
    extinguished_or_no_cadastre_pct: float
    border_threat: str  # INVASION_ACTIVA | AMENAZA_INMINENTE | APROXIMACION | ZONA_EXTERNA
    nearest_protected_type: str | None
    nearest_protected_name: str | None
    nearest_protected_dist_m: float | None
    dist_anp_m: float | None
    dist_ccnn_m: float | None
    dist_piaci_m: float | None
    dist_patrimonio_m: float | None
    urgency_score: float
    top_alert_ids: list[str]


def _pick_feature_name(props: dict[str, Any], fallback: str) -> str:
    # Combine category + name for SERNANP ANP (e.g. "Reserva Nacional Tambopata")
    anp_n = str(props.get("anp_nomb") or "").strip()
    anp_c = str(props.get("anp_cate") or "").strip()
    if anp_n and anp_n.lower() not in ("none", "null", "nan"):
        return f"{anp_c} {anp_n}".strip() if anp_c and anp_c.lower() not in ("none", "null") else anp_n

    # Comunidad Nativa + indigenous people if present
    mc_n = str(props.get("mc_nomb") or "").strip()
    mc_p = str(props.get("mc_pindig") or "").strip()
    if mc_n and mc_n.lower() not in ("none", "null", "nan"):
        return f"{mc_n} ({mc_p})" if mc_p and mc_p.lower() not in ("none", "null", "nan", "") else mc_n

    for k in NAME_CANDIDATE_KEYS:
        v = props.get(k)
        if v and str(v).strip() and str(v).strip().lower() not in ("none", "null", "nan"):
            return str(v).strip()
    return fallback


def _load_protected_layers_wgs84() -> dict[str, tuple[str, list[Any], list[str], STRtree]]:
    loaded: dict[str, tuple[str, list[Any], list[str], STRtree]] = {}
    for key, fname, label in PROTECTED_LAYERS:
        p = LEGAL_DIR / fname
        if not p.exists():
            continue
        try:
            gdf = gpd.read_file(p)
            if gdf.empty:
                continue
            if gdf.crs is None:
                gdf = gdf.set_crs("EPSG:4326")
            elif gdf.crs.to_epsg() != 4326:
                gdf = gdf.to_crs("EPSG:4326")
            geoms = []
            names = []
            for _, row in gdf.iterrows():
                g = row.geometry
                if g is None or g.is_empty:
                    continue
                geoms.append(g)
                names.append(_pick_feature_name(row.to_dict(), label))
            if geoms:
                loaded[key] = (label, geoms, names, STRtree(geoms))
        except Exception:
            continue
    return loaded


def _cluster_points_radius(xs: np.ndarray, ys: np.ndarray, radius_m: float = 1200.0) -> list[list[int]]:
    """Fast connected-components spatial clustering within `radius_m` (no sklearn dependency)."""
    n = len(xs)
    if n == 0:
        return []
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    # Spatial grid hash of cell size = radius_m for O(n) neighbor lookup
    inv = 1.0 / radius_m
    grid: dict[tuple[int, int], list[int]] = {}
    r2 = radius_m * radius_m
    for idx in range(n):
        gx = int(math.floor(xs[idx] * inv))
        gy = int(math.floor(ys[idx] * inv))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for nb in grid.get((gx + dx, gy + dy), ()):
                    ddx = xs[idx] - xs[nb]
                    ddy = ys[idx] - ys[nb]
                    if ddx * ddx + ddy * ddy <= r2:
                        union(idx, nb)
        grid.setdefault((gx, gy), []).append(idx)

    clusters: dict[int, list[int]] = {}
    for idx in range(n):
        clusters.setdefault(find(idx), []).append(idx)
    return list(clusters.values())


def _nearest_distance_m(
    front_geom_wgs84: Any,
    utm_crs: str,
    layer_tuple: tuple[str, list[Any], list[str], STRtree] | None,
) -> tuple[float | None, str | None]:
    if layer_tuple is None:
        return None, None
    _, geoms, names, tree = layer_tuple
    # Fast candidate lookup in WGS84 degrees (~0.12 deg ~ 13 km search radius)
    env = front_geom_wgs84.buffer(0.12)
    cand_idxs = tree.query(env)
    if len(cand_idxs) == 0:
        return None, None

    # Project front + candidates to metric UTM for exact meter distance
    fg = gpd.GeoSeries([front_geom_wgs84], crs="EPSG:4326").to_crs(utm_crs).iloc[0]
    c_geoms = [geoms[int(i)] for i in cand_idxs]
    c_names = [names[int(i)] for i in cand_idxs]
    cg_series = gpd.GeoSeries(c_geoms, crs="EPSG:4326").to_crs(utm_crs)

    best_d = float("inf")
    best_name: str | None = None
    for cg, cname in zip(cg_series, c_names):
        d = float(fg.distance(cg))
        if d < best_d:
            best_d = d
            best_name = cname
            if best_d == 0.0:
                break
    return (round(best_d, 1), best_name) if best_d < float("inf") else (None, None)


def classify_border_threat(dist_m: float | None) -> str:
    if dist_m is None:
        return "ZONA_EXTERNA"
    if dist_m <= 1.0:
        return "INVASION_ACTIVA"
    if dist_m <= 500.0:
        return "AMENAZA_INMINENTE"
    if dist_m <= 2000.0:
        return "APROXIMACION"
    return "ZONA_EXTERNA"


def build_mining_fronts_radar(
    geojson_path: Path = DOCS_DATA_DIR / "alerts_forensic.geojson",
    cluster_radius_m: float = 1200.0,
) -> tuple[list[MiningFront], dict[str, dict[str, Any]]]:
    """
    Cluster all alerts across Peru into named Active Mining Fronts and compute exact border distances.
    Returns (sorted_fronts, alert_id -> front_summary_dict).
    """
    data = json.loads(geojson_path.read_text(encoding="utf-8"))
    feats = data.get("features", [])
    protected = _load_protected_layers_wgs84()

    by_zone: dict[str, list[dict[str, Any]]] = {}
    for f in feats:
        zid = str(f.get("properties", {}).get("zone_id", "unknown"))
        by_zone.setdefault(zid, []).append(f)

    fronts: list[MiningFront] = []
    alert_to_front: dict[str, dict[str, Any]] = {}

    for zid, zfeats in sorted(by_zone.items()):
        zcfg = ZONES.get(zid)
        utm_crs = zcfg.utm_crs if zcfg else "EPSG:32718"
        zname = zcfg.display_name if zcfg else str(zfeats[0].get("properties", {}).get("zone_name", zid))
        biome = zcfg.biome if zcfg else str(zfeats[0].get("properties", {}).get("biome", "amazonia"))

        geoms_wgs = [shape(f["geometry"]) for f in zfeats]
        pts_wgs = [g.representative_point() for g in geoms_wgs]
        pts_utm = gpd.GeoSeries(pts_wgs, crs="EPSG:4326").to_crs(utm_crs)
        xs = np.array([p.x for p in pts_utm], dtype=np.float64)
        ys = np.array([p.y for p in pts_utm], dtype=np.float64)

        clusters = _cluster_points_radius(xs, ys, radius_m=cluster_radius_m)
        # Sort clusters inside zone by total area descending for clean numbering
        clusters.sort(
            key=lambda idxs: sum(float(zfeats[i].get("properties", {}).get("area_ha") or 0.0) for i in idxs),
            reverse=True,
        )

        short_z = zid.replace("basin_", "").replace("arid_", "").upper()[:8]
        for c_num, idxs in enumerate(clusters, start=1):
            c_feats = [zfeats[i] for i in idxs]
            c_geoms = [geoms_wgs[i] for i in idxs]
            c_pts = [pts_wgs[i] for i in idxs]
            front_id = f"FRENTE-{short_z}-{c_num:02d}"

            total_area = sum(float(f["properties"].get("area_ha") or 0.0) for f in c_feats)
            n_alerts = len(c_feats)
            n_new = sum(1 for f in c_feats if f["properties"].get("novelty_status") == "POSIBLE_FOCO_NUEVO_2026")
            n_drg = sum(1 for f in c_feats if f["properties"].get("alert_type") == "posible_draga_cfar")
            n_no_reinfo = sum(1 for f in c_feats if not f["properties"].get("reinfo_nearby"))
            n_no_cad = sum(
                1
                for f in c_feats
                if str(f["properties"].get("catastro_estado") or "").upper() in ("", "NONE", "SIN_CATASTRO", "EXTINGUIDO")
            )

            # Convex hull / multipoint of front for fast exact border distance
            union_geom = MultiPoint(c_pts).convex_hull if len(c_pts) >= 3 else c_geoms[0]
            if len(c_geoms) <= 40:
                from shapely.ops import unary_union

                union_geom = unary_union(c_geoms)
            cent = union_geom.representative_point()

            d_anp, n_anp = _nearest_distance_m(union_geom, utm_crs, protected.get("anp"))
            d_ccnn, n_ccnn = _nearest_distance_m(union_geom, utm_crs, protected.get("ccnn"))
            d_piaci, n_piaci = _nearest_distance_m(union_geom, utm_crs, protected.get("piaci"))
            d_qh, n_qh = _nearest_distance_m(union_geom, utm_crs, protected.get("qhapaq"))
            d_sg, n_sg = _nearest_distance_m(union_geom, utm_crs, protected.get("sigda"))

            pat_cands = [(d, f"Qhapaq Nan ({n})") for d, n in ((d_qh, n_qh),) if d is not None] + [
                (d, f"SIGDA ({n})") for d, n in ((d_sg, n_sg),) if d is not None
            ]
            d_pat, n_pat = min(pat_cands, key=lambda x: x[0]) if pat_cands else (None, None)

            all_cands = [
                (d, "ANP Nacional", n)
                for d, n in ((d_anp, n_anp),)
                if d is not None
            ] + [
                (d, "Reserva Indigena/PIACI", n)
                for d, n in ((d_piaci, n_piaci),)
                if d is not None
            ] + [
                (d, "Comunidad Nativa", n)
                for d, n in ((d_ccnn, n_ccnn),)
                if d is not None
            ] + [
                (d, "Patrimonio Cultural", n)
                for d, n in ((d_pat, n_pat),)
                if d is not None
            ]
            if all_cands:
                # Prioritize ANP/PIACI slightly on ties (0 m invasion)
                best_d, best_t, best_n = min(all_cands, key=lambda x: (x[0], 0 if x[1] in ("ANP Nacional", "Reserva Indigena/PIACI") else 1))
            else:
                best_d, best_t, best_n = None, None, None

            threat = classify_border_threat(best_d)
            threat_pts = {"INVASION_ACTIVA": 45.0, "AMENAZA_INMINENTE": 34.0, "APROXIMACION": 18.0, "ZONA_EXTERNA": 4.0}[threat]
            area_pts = min(22.0, math.log1p(total_area) * 5.5)
            new_pts = 15.0 * (n_new / n_alerts)
            no_reinfo_pts = 12.0 * (n_no_reinfo / n_alerts)
            drg_pts = min(6.0, n_drg * 3.0)
            urgency = round(min(100.0, threat_pts + area_pts + new_pts + no_reinfo_pts + drg_pts), 1)

            top_ids = [
                str(f["properties"]["id"])
                for f in sorted(c_feats, key=lambda x: float(x["properties"].get("area_ha") or 0.0), reverse=True)[:5]
            ]
            mf = MiningFront(
                front_id=front_id,
                zone_id=zid,
                zone_name=zname,
                biome=biome,
                centroid_lon=round(float(cent.x), 6),
                centroid_lat=round(float(cent.y), 6),
                alert_count=n_alerts,
                total_area_ha=round(total_area, 2),
                new_2026_count=n_new,
                new_2026_pct=round(100.0 * n_new / n_alerts, 1),
                dredge_count=n_drg,
                no_reinfo_pct=round(100.0 * n_no_reinfo / n_alerts, 1),
                extinguished_or_no_cadastre_pct=round(100.0 * n_no_cad / n_alerts, 1),
                border_threat=threat,
                nearest_protected_type=best_t,
                nearest_protected_name=best_n,
                nearest_protected_dist_m=best_d,
                dist_anp_m=d_anp,
                dist_ccnn_m=d_ccnn,
                dist_piaci_m=d_piaci,
                dist_patrimonio_m=d_pat,
                urgency_score=urgency,
                top_alert_ids=top_ids,
            )
            fronts.append(mf)

            near_str = (
                f"{best_t}: {best_n} ({'DENTRO 0m' if best_d == 0 else f'a {int(best_d)}m'})"
                if best_t and best_d is not None
                else "Fuera de fronteras protegidas cercanas"
            )
            for f in c_feats:
                aid = str(f["properties"]["id"])
                alert_to_front[aid] = {
                    "front_id": front_id,
                    "border_threat": threat,
                    "urgency_score": urgency,
                    "nearest_protected_str": near_str,
                }

    fronts.sort(key=lambda m: (m.urgency_score, m.total_area_ha), reverse=True)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_fronts": len(fronts),
        "invasion_activa": sum(1 for m in fronts if m.border_threat == "INVASION_ACTIVA"),
        "amenaza_inminente_500m": sum(1 for m in fronts if m.border_threat == "AMENAZA_INMINENTE"),
        "aproximacion_2km": sum(1 for m in fronts if m.border_threat == "APROXIMACION"),
        "fronts": [asdict(m) for m in fronts],
    }

    # Public open-data export (100% Copernicus + Peruvian state layers -> MIT safe)
    (DOCS_DATA_DIR / "mining_fronts.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    # Local forensic radar export with alert->front lookup
    audit_dir = OUT_DIR / "planet_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    (audit_dir / "mining_fronts_radar.json").write_text(
        json.dumps({**summary, "alert_to_front": alert_to_front}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return fronts, alert_to_front


def main() -> None:
    fronts, _ = build_mining_fronts_radar()
    inv = sum(1 for m in fronts if m.border_threat == "INVASION_ACTIVA")
    imm = sum(1 for m in fronts if m.border_threat == "AMENAZA_INMINENTE")
    print(f"[mining_fronts] Built {len(fronts)} Active Mining Fronts across Peru | INVASION_ACTIVA={inv} | AMENAZA_INMINENTE(<500m)={imm}")
    for m in fronts[:10]:
        print(
            f"  {m.front_id} ({m.zone_id}) | Urgency {m.urgency_score} | {m.border_threat} | "
            f"{m.nearest_protected_type}: {m.nearest_protected_name} ({m.nearest_protected_dist_m}m) | "
            f"{m.total_area_ha} ha ({m.alert_count} alerts, {m.no_reinfo_pct}% sin REINFO)"
        )


if __name__ == "__main__":
    main()
