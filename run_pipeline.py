"""Master resumable CLI orchestrator for the Peru SAR + Optical Forensic Mining Monitor (Amazonia + Andean/Arid)."""

from __future__ import annotations

import argparse
import json

from config import (
    BASELINE_DATES,
    CURRENT_DATES,
    OUT_DIR,
    PROC_DIR,
    S2_BASELINE_DATES,
    S2_CURRENT_DATES,
    ZONES,
)
from src.arid_detector import run_tiled_arid_detection
from src.dossier_builder import build_github_pages_bundle
from src.eval_benchmark import evaluate_pilot
from src.geo_context import (
    download_dem_slope_context,
    download_jrc_water_context,
    download_osm_settlements_ports,
    download_worldcover_context,
)
from src.gpu_detectors import run_tiled_sar_detection
from src.legal_overlay import vectorize_and_tag_alerts
from src.s2_confirm import download_and_compute_s2_optical
from src.sar_io import download_zone_sar
from src.state import is_step_done, load_state, mark_step_done, save_state


def run_zone(zone_id: str, step: str = "all", force: bool = False) -> None:
    if zone_id not in ZONES:
        raise ValueError(f"Zona inválida: {zone_id}. Opciones: {list(ZONES.keys())}")
    zone = ZONES[zone_id]

    state = load_state()
    if zone_id != "pilot_panguana" and not state.get("benchmark_passed", False) and not force:
        raise RuntimeError(
            "BLOQUEADO POR SEGURIDAD METODOLÓGICA: primero debes aprobar el piloto "
            "`pilot_panguana` (Recall >= 0.85, FPR <= 0.05) o pasar --force explícitamente."
        )

    manifest_path = OUT_DIR / f"manifest_{zone_id}.json"
    sar_alerts_tif = PROC_DIR / f"{zone_id}_sar_alerts.tif"
    s2_optical_tif = PROC_DIR / f"{zone_id}_s2_optical.tif"
    s2_baseline_tif = PROC_DIR / f"{zone_id}_s2_baseline.tif"
    jrc_water_tif = PROC_DIR / f"{zone_id}_jrc_water.tif"
    worldcover_tif = PROC_DIR / f"{zone_id}_worldcover.tif"
    dem_slope_tif = PROC_DIR / f"{zone_id}_dem_slope.tif"
    osm_ports_geojson = PROC_DIR / f"{zone_id}_osm_ports.geojson"
    zone_geojson = OUT_DIR / f"alerts_{zone_id}.geojson"

    # 1. Descarga SAR bloqueada por órbita única + S2 multi-tesela + JRC-GSW + ESA WorldCover + puertos OSM
    if step in ("all", "download"):
        if force or not is_step_done(zone_id, "download_sar") or not manifest_path.exists():
            print(f"[{zone_id}] 1/4 Descargando Sentinel-1 RTC bloqueado por órbita...")
            manifest = download_zone_sar(zone, BASELINE_DATES, CURRENT_DATES)
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            mark_step_done(zone_id, "download_sar", {"orbit": manifest["relative_orbit"]})

        min_s2_bands = 7 if zone.biome == "arid_andean" else 6
        if force or not is_step_done(zone_id, "download_s2") or not s2_optical_tif.exists() or not s2_baseline_tif.exists():
            print(f"[{zone_id}] 1b/4 Descargando Sentinel-2 L2A multi-tesela 2026 (GPU CUDA + SCL + NDWI/NDSI)...")
            s2_path = download_and_compute_s2_optical(
                zone, force=force, date_range=S2_CURRENT_DATES, suffix="s2_optical", min_bands=min_s2_bands
            )
            print(f"[{zone_id}] 1b+/4 Descargando Sentinel-2 2024 baseline (antes/después óptico)...")
            download_and_compute_s2_optical(
                zone,
                per_tile=4 if zone.biome == "arid_andean" else 2,
                max_total=16 if zone.biome == "arid_andean" else 8,
                force=force,
                date_range=S2_BASELINE_DATES,
                suffix="s2_baseline",
                min_bands=min_s2_bands,
            )
            mark_step_done(zone_id, "download_s2", {"s2_path": str(s2_path) if s2_path else None})

        if (
            force
            or not is_step_done(zone_id, "download_context")
            or not jrc_water_tif.exists()
            or not worldcover_tif.exists()
            or not dem_slope_tif.exists()
            or not osm_ports_geojson.exists()
        ):
            print(f"[{zone_id}] 1c/4 Descargando JRC-GSW, ESA WorldCover 10 m, Copernicus DEM 30 m y puertos...")
            jrc_p = download_jrc_water_context(zone)
            wc_p = download_worldcover_context(zone)
            dem_p = download_dem_slope_context(zone)
            osm_p = download_osm_settlements_ports(zone)
            mark_step_done(
                zone_id,
                "download_context",
                {
                    "jrc": str(jrc_p) if jrc_p else None,
                    "wc": str(wc_p) if wc_p else None,
                    "dem": str(dem_p) if dem_p else None,
                    "osm": str(osm_p),
                },
            )

    # 2. Detección por ventanas en RTX 5060 (Amazonía vs Motor Paralelo Andino/Árido)
    if step in ("all", "detect"):
        if force or not is_step_done(zone_id, "detect_sar") or not sar_alerts_tif.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if zone.biome == "arid_andean":
                print(f"[{zone_id}] 2/4 Corriendo Motor Andino/Árido (ΔVV+ + DEM 30m + S2 relaveras) en RTX 5060...")
                run_tiled_arid_detection(
                    manifest["baseline_files"],
                    manifest["current_files"],
                    sar_alerts_tif,
                    s2_base_tif=s2_baseline_tif if s2_baseline_tif.exists() else None,
                    s2_curr_tif=s2_optical_tif if s2_optical_tif.exists() else None,
                    worldcover_tif=worldcover_tif if worldcover_tif.exists() else None,
                    jrc_water_tif=jrc_water_tif if jrc_water_tif.exists() else None,
                    dem_slope_tif=dem_slope_tif if dem_slope_tif.exists() else None,
                )
            else:
                print(f"[{zone_id}] 2/4 Corriendo Motor Amazónico (Lee + ΔVH + DEM 30m + JRC + WorldCover + CFAR)...")
                run_tiled_sar_detection(
                    manifest["baseline_files"],
                    manifest["current_files"],
                    sar_alerts_tif,
                    jrc_water_tif=jrc_water_tif if jrc_water_tif.exists() else None,
                    worldcover_tif=worldcover_tif if worldcover_tif.exists() else None,
                    dem_slope_tif=dem_slope_tif if dem_slope_tif.exists() else None,
                )
            mark_step_done(zone_id, "detect_sar", {"out_tif": str(sar_alerts_tif), "biome": zone.biome})

    # 3. Vectorización métrica, métricas S2/DEM/CNN/geométricas, cruce legal nacional y novedad AMW
    if step in ("all", "vectorize"):
        if force or not is_step_done(zone_id, "vectorize") or not zone_geojson.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            print(f"[{zone_id}] 3/4 Vectorizando alertas, CNN AMW (GPU), DEM 30m, cruce legal y novedad AMW...")
            vectorize_and_tag_alerts(
                zone,
                sar_alerts_tif,
                manifest,
                zone_geojson,
                s2_optical_tif=s2_optical_tif if s2_optical_tif.exists() else None,
                jrc_water_tif=jrc_water_tif if jrc_water_tif.exists() else None,
                osm_ports_geojson=osm_ports_geojson if osm_ports_geojson.exists() else None,
                dem_slope_tif=dem_slope_tif if dem_slope_tif.exists() else None,
            )
            mark_step_done(zone_id, "vectorize", {"geojson": str(zone_geojson)})

    # 4. Benchmark determinista (piloto) + actualización de docs/
    if step in ("all", "eval"):
        if zone_id == "pilot_panguana":
            print(f"[{zone_id}] 4/4 Evaluando juez determinista en ACP Panguana...")
            report = evaluate_pilot(zone_geojson)
            st = load_state()
            st["benchmark_passed"] = bool(report["passed_gate"])
            save_state(st)
            print(json.dumps(report, indent=2, ensure_ascii=False))
        build_github_pages_bundle()


def main() -> None:
    parser = argparse.ArgumentParser(description="Monitor Forense SAR+Óptico de Minería Ilegal en Perú")
    parser.add_argument("--zone", required=True, choices=list(ZONES.keys()))
    parser.add_argument("--step", default="all", choices=["all", "download", "detect", "vectorize", "eval"])
    parser.add_argument("--force", action="store_true", help="Re-ejecuta pasos completados u omite gate")
    args = parser.parse_args()
    run_zone(args.zone, step=args.step, force=args.force)


if __name__ == "__main__":
    main()
