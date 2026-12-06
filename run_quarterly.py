"""
Quarterly / periodic continuous monitoring CLI for the Peru SAR + Optical Illegal Mining Monitor.

Example usage:
    python run_quarterly.py --baseline 2025-Q3 --current 2026-Q3 --zones basin_lapampa arid_ananea
    python run_quarterly.py --baseline 2025-Q3 --current 2026-Q3 --all
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import config
from src.arid_detector import run_tiled_arid_detection
from src.dossier_builder import build_github_pages_bundle
from src.eval_benchmark import evaluate_arid_benchmark, evaluate_pilot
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


def quarter_to_date_range(spec: str) -> str:
    """Convert 'YYYY-Q1/Q2/Q3/Q4' (or pass through 'YYYY-MM-DD/YYYY-MM-DD') into STAC date interval."""
    if "/" in spec:
        return spec
    parts = spec.upper().split("-Q")
    if len(parts) != 2 or parts[1] not in ("1", "2", "3", "4"):
        raise ValueError(f"Trimestre inválido '{spec}'. Usa formato YYYY-Q1..Q4 o YYYY-MM-DD/YYYY-MM-DD.")
    year = int(parts[0])
    q = int(parts[1])
    bounds = {
        1: ("01-01", "03-31"),
        2: ("04-01", "06-30"),
        3: ("07-01", "09-30"),
        4: ("10-01", "12-31"),
    }
    s, e = bounds[q]
    return f"{year}-{s}/{year}-{e}"


def run_quarterly(baseline_spec: str, current_spec: str, zone_ids: list[str], force: bool = True) -> None:
    base_range = quarter_to_date_range(baseline_spec)
    curr_range = quarter_to_date_range(current_spec)
    print(f"[quarterly] Ventana baseline={base_range} -> actual={curr_range} ({len(zone_ids)} corredores)")

    for zid in zone_ids:
        zone = config.ZONES[zid]
        manifest_path = config.OUT_DIR / f"manifest_{zid}.json"
        sar_tif = config.PROC_DIR / f"{zid}_sar_alerts.tif"
        s2_opt = config.PROC_DIR / f"{zid}_s2_optical.tif"
        s2_base = config.PROC_DIR / f"{zid}_s2_baseline.tif"
        jrc_tif = config.PROC_DIR / f"{zid}_jrc_water.tif"
        wc_tif = config.PROC_DIR / f"{zid}_worldcover.tif"
        dem_tif = config.PROC_DIR / f"{zid}_dem_slope.tif"
        osm_gj = config.PROC_DIR / f"{zid}_osm_ports.geojson"
        gj_p = config.OUT_DIR / f"alerts_{zid}.geojson"

        print(f"\n=== [{zid}] {zone.display_name} ===")
        manifest = download_zone_sar(zone, base_range, curr_range)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        min_b = 7 if zone.biome == "arid_andean" else 6
        download_and_compute_s2_optical(zone, force=force, date_range=curr_range, suffix="s2_optical", min_bands=min_b)
        download_and_compute_s2_optical(
            zone,
            per_tile=4 if zone.biome == "arid_andean" else 2,
            max_total=16 if zone.biome == "arid_andean" else 8,
            force=force,
            date_range=base_range,
            suffix="s2_baseline",
            min_bands=min_b,
        )
        download_jrc_water_context(zone)
        download_worldcover_context(zone)
        download_dem_slope_context(zone)
        download_osm_settlements_ports(zone)

        if zone.biome == "arid_andean":
            run_tiled_arid_detection(
                manifest["baseline_files"],
                manifest["current_files"],
                sar_tif,
                s2_base_tif=s2_base if s2_base.exists() else None,
                s2_curr_tif=s2_opt if s2_opt.exists() else None,
                worldcover_tif=wc_tif if wc_tif.exists() else None,
                jrc_water_tif=jrc_tif if jrc_tif.exists() else None,
                dem_slope_tif=dem_tif if dem_tif.exists() else None,
            )
        else:
            run_tiled_sar_detection(
                manifest["baseline_files"],
                manifest["current_files"],
                sar_tif,
                jrc_water_tif=jrc_tif if jrc_tif.exists() else None,
                worldcover_tif=wc_tif if wc_tif.exists() else None,
                dem_slope_tif=dem_tif if dem_tif.exists() else None,
            )

        vectorize_and_tag_alerts(
            zone,
            sar_tif,
            manifest,
            gj_p,
            s2_optical_tif=s2_opt if s2_opt.exists() else None,
            jrc_water_tif=jrc_tif if jrc_tif.exists() else None,
            osm_ports_geojson=osm_gj if osm_gj.exists() else None,
            dem_slope_tif=dem_tif if dem_tif.exists() else None,
        )

    if "pilot_panguana" in zone_ids:
        rep = evaluate_pilot(config.OUT_DIR / "alerts_pilot_panguana.geojson")
        print("[quarterly] Benchmark Amazonía:", json.dumps(rep["counts"]), "passed=", rep["passed_gate"])

    arid_rep = evaluate_arid_benchmark()
    print("[quarterly] Benchmark Andino/Árido:", json.dumps(arid_rep["counts"]), "passed=", arid_rep["passed_gate"])

    build_github_pages_bundle()
    log_path = config.OUT_DIR / "quarterly_runs.json"
    history = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else []
    history.append(
        {
            "ran_at": datetime.now(timezone.utc).isoformat(),
            "baseline": base_range,
            "current": curr_range,
            "zones": zone_ids,
        }
    )
    log_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Corrida trimestral / periódica del Monitor de Minería Ilegal")
    parser.add_argument("--baseline", required=True, help="Trimestre o rango baseline (ej. 2025-Q3)")
    parser.add_argument("--current", required=True, help="Trimestre o rango actual (ej. 2026-Q3)")
    parser.add_argument("--zones", nargs="*", choices=list(config.ZONES.keys()), help="Corredores específicos")
    parser.add_argument("--all", action="store_true", help="Ejecuta todos los 20 corredores nacionales")
    args = parser.parse_args()

    targets = [z for z in config.ZONES if z != "pilot_panguana"] if args.all else (args.zones or [])
    if not targets:
        raise SystemExit("Especifica --zones <id...> o --all")
    run_quarterly(args.baseline, args.current, targets)


if __name__ == "__main__":
    main()
