"""
v2.2 Recalibration & Honest Per-Biome Validation Summary.

1) Applies the Planet-3m-informed v2.2 physical cleanup rules to the published
   GeoJSON (removing steep Amazonian SAR layover >= 18 deg and tagging narrow
   riverbank meander erosion <= 45 m), then refreshes docs/data/mining_fronts.json.
2) Computes open, reproducible validation metrics from:
   - External deterministic benchmarks (Amazonia N=10 + Arid/Andean N=12)
   - Multimodal SWIR+SAR+DEM+CNN Fusion Leave-One-Basin-Out CV (N=2,307)
   - Catalog confidence distribution & honest error-mode disclosures per biome
   and writes docs/data/validation_summary.json (100% open data, MIT).
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import (
    BASE_DIR,
    DOCS_DATA_DIR,
    OUT_DIR,
    RIVER_MEANDER_BUFFER_PX,
    SLOPE_MAX_DEG_AMAZONIA,
    SLOPE_MAX_DEG_ARID,
)
from src.eval_benchmark import (
    DEFAULT_ARID_BENCHMARK_POINTS,
    DEFAULT_BENCHMARK_POINTS,
    evaluate_pilot,
)
from src.mining_fronts import build_mining_fronts_radar

DEFAULT_ALERTS_GEOJSON = DOCS_DATA_DIR / "alerts_forensic.geojson"
DEFAULT_VALIDATION_OUT = DOCS_DATA_DIR / "validation_summary.json"
FUSION_WEIGHTS_PATH = BASE_DIR / "src" / "fusion_weights.json"


def _valid_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if fv == fv else None


def recalibrate_published_alerts(
    alerts_geojson: Path = DEFAULT_ALERTS_GEOJSON,
    slope_max_amazonia: float = SLOPE_MAX_DEG_AMAZONIA,
    meander_dist_m: float = 45.0,
) -> dict[str, Any]:
    """
    Apply v2.2 noise-reduction rules idempotently to the published alerts GeoJSON:
    - Drop Amazonian pit alerts with DEM slope >= slope_max_amazonia (SAR layover / landslides).
    - Tag unconfirmed near-channel meander edge alerts (<= meander_dist_m) as EROSION_O_MARGEN_FLUVIAL.
    """
    data = json.loads(alerts_geojson.read_text(encoding="utf-8"))
    features = data.get("features", [])
    before_count = len(features)

    kept: list[dict[str, Any]] = []
    removed_steep_by_zone: Counter[str] = Counter()
    retagged_meander = 0

    for feat in features:
        p = feat.get("properties", {})
        biome = p.get("biome", "amazonia")
        atype = p.get("alert_type", "")
        slope = _valid_float(p.get("slope_deg"))
        dist_r = _valid_float(p.get("dist_to_river_m"))
        bsi = _valid_float(p.get("s2_bsi"))
        fus_p = _valid_float(p.get("fusion_mining_prob"))

        if (
            biome != "arid_andean"
            and atype == "poza_o_tala_persistente"
            and slope is not None
            and slope >= slope_max_amazonia
        ):
            removed_steep_by_zone[str(p.get("zone_id", "unknown"))] += 1
            continue

        if (
            biome != "arid_andean"
            and atype == "poza_o_tala_persistente"
            and p.get("pre_triage_class") != "EROSION_O_MARGEN_FLUVIAL"
            and dist_r is not None
            and dist_r <= meander_dist_m
            and (bsi is None or bsi <= 0.03)
            and (fus_p is None or fus_p < 0.55)
        ):
            p["pre_triage_class"] = "EROSION_O_MARGEN_FLUVIAL"
            retagged_meander += 1

        kept.append(feat)

    removed_steep_total = sum(removed_steep_by_zone.values())
    total_area_ha = round(sum(float(f.get("properties", {}).get("area_ha") or 0.0) for f in kept), 2)

    meta = data.setdefault("metadata", {})
    prev_recal = meta.get("v22_recalibration", {})
    meta["total_alerts"] = len(kept)
    meta["total_area_ha"] = total_area_ha
    meta["v22_recalibration"] = {
        "applied_at": datetime.now(timezone.utc).isoformat(),
        "slope_max_deg_amazonia": slope_max_amazonia,
        "river_meander_buffer_m": int(RIVER_MEANDER_BUFFER_PX * 10),
        "removed_steep_layover_alerts": int(prev_recal.get("removed_steep_layover_alerts", 0)) + removed_steep_total,
        "retagged_meander_alerts": int(prev_recal.get("retagged_meander_alerts", 0)) + retagged_meander,
        "removed_steep_by_zone": dict(
            Counter(prev_recal.get("removed_steep_by_zone", {})) + removed_steep_by_zone
        ),
    }

    data["features"] = kept
    alerts_geojson.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    return {
        "before_count": before_count,
        "after_count": len(kept),
        "removed_steep_this_run": removed_steep_total,
        "retagged_meander_this_run": retagged_meander,
        "cumulative": meta["v22_recalibration"],
    }


def build_validation_summary(
    alerts_geojson: Path = DEFAULT_ALERTS_GEOJSON,
    out_path: Path = DEFAULT_VALIDATION_OUT,
    fusion_weights_path: Path = FUSION_WEIGHTS_PATH,
) -> dict[str, Any]:
    """Compute honest per-biome calibration, benchmark, and limitation metrics for the public site."""
    data = json.loads(alerts_geojson.read_text(encoding="utf-8"))
    features = data.get("features", [])
    meta = data.get("metadata", {})

    # 1. External deterministic benchmarks evaluated against the published catalog
    bench_amz = evaluate_pilot(
        alerts_geojson,
        benchmark_points=DEFAULT_BENCHMARK_POINTS,
        out_report=OUT_DIR / "benchmark_amazonia_v22.json",
    )
    bench_arid = evaluate_pilot(
        alerts_geojson,
        benchmark_points=DEFAULT_ARID_BENCHMARK_POINTS,
        out_report=OUT_DIR / "benchmark_arid_v22.json",
    )

    # 2. Fusion model Leave-One-Basin-Out cross-validation metrics (MIT)
    fusion_cv: dict[str, Any] = {}
    if fusion_weights_path.exists():
        fw = json.loads(fusion_weights_path.read_text(encoding="utf-8"))
        fusion_cv = {
            "model": fw.get("model"),
            "training_samples": fw.get("training_samples"),
            "pos_samples": fw.get("pos_samples"),
            "neg_samples": fw.get("neg_samples"),
            "metrics": fw.get("metrics", {}),
        }

    # 3. Live catalog composition & confidence tiers by biome/type
    selva_alta_zones = {"basin_camanti", "basin_palcazu", "basin_condorcanqui", "basin_santiago"}
    buckets: dict[str, list[dict[str, Any]]] = {
        "selva_baja": [],
        "selva_alta": [],
        "andes_costa": [],
        "dragas_fluviales": [],
    }
    for feat in features:
        p = feat.get("properties", {})
        if p.get("alert_type") == "posible_draga_cfar":
            buckets["dragas_fluviales"].append(p)
        elif p.get("biome") == "arid_andean":
            buckets["andes_costa"].append(p)
        elif p.get("zone_id") in selva_alta_zones:
            buckets["selva_alta"].append(p)
        else:
            buckets["selva_baja"].append(p)

    def _bucket_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        confs = [float(r["confidence_score"]) for r in rows if _valid_float(r.get("confidence_score")) is not None]
        high = sum(1 for c in confs if c >= 70)
        med = sum(1 for c in confs if 45 <= c < 70)
        low = sum(1 for c in confs if c < 45)
        area_ha = round(sum(float(r.get("area_ha") or 0.0) for r in rows), 2)
        non_mining = sum(
            1
            for r in rows
            if r.get("pre_triage_class")
            in ("PROBABLE_AGRICULTURA_O_PALMA", "EROSION_O_MARGEN_FLUVIAL", "CERCA_DE_PUERTO_URBANO")
        )
        return {
            "alerts": len(rows),
            "area_ha": area_ha,
            "high_conf": high,
            "med_conf": med,
            "low_conf": low,
            "tagged_probable_noise": non_mining,
            "median_conf": round(sorted(confs)[len(confs) // 2], 1) if confs else None,
        }

    recal = meta.get("v22_recalibration", {})
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "version": "2.2",
        "total_alerts": len(features),
        "total_area_ha": round(sum(float(f.get("properties", {}).get("area_ha") or 0.0) for f in features), 2),
        "physical_filters": {
            "slope_max_deg_amazonia": SLOPE_MAX_DEG_AMAZONIA,
            "slope_max_deg_arid": SLOPE_MAX_DEG_ARID,
            "river_meander_buffer_m": int(RIVER_MEANDER_BUFFER_PX * 10),
            "removed_steep_layover_alerts": recal.get("removed_steep_layover_alerts", 0),
            "retagged_meander_alerts": recal.get("retagged_meander_alerts", 0),
        },
        "benchmarks": {
            "amazonia_pilot": {
                "label": "Amazonía — Control Panguana / Yuyapichis",
                "n_points": len(DEFAULT_BENCHMARK_POINTS),
                "recall": bench_amz["recall"],
                "false_positive_rate": bench_amz["false_positive_rate"],
                "counts": bench_amz["counts"],
                "passed_gate": bench_amz["passed_gate"],
            },
            "arid_andean": {
                "label": "Andes y Costa — Ananea / Secocha / Chala / Nasca",
                "n_points": len(DEFAULT_ARID_BENCHMARK_POINTS),
                "recall": bench_arid["recall"],
                "false_positive_rate": bench_arid["false_positive_rate"],
                "counts": bench_arid["counts"],
                "passed_gate": bench_arid["passed_gate"],
            },
        },
        "fusion_loso_cv": fusion_cv,
        "biome_profiles": [
            {
                "id": "selva_baja",
                "name": "Selva baja aluvial",
                "zones_hint": "Madre de Dios (La Pampa, Huepetuhe, Pariamanu), Huánuco, Ucayali, Nanay, Tigre",
                "reliability_tier": "Alta en tajos ≥ 0.3 ha",
                "stats": _bucket_stats(buckets["selva_baja"]),
                "honest_note": (
                    "Mayor respaldo cuantitativo (fusión SWIR+SAR+DEM+CNN validada por validación cruzada entre cuencas). "
                    "Riesgo residual: erosión rápida de meandros fluviales y chacras recién quemadas; mitigado con buffer JRC de 40 m "
                    "y verificación visual en la cortina."
                ),
            },
            {
                "id": "selva_alta",
                "name": "Selva alta y piedemonte escarpado",
                "zones_hint": "Camanti, Palcazú, Condorcanqui, Santiago",
                "reliability_tier": "Media (requiere inspección visual)",
                "stats": _bucket_stats(buckets["selva_alta"]),
                "honest_note": (
                    "La auditoría a 3 m detectó falsos positivos por layover radar y deslizamientos en quebradas > 18°. "
                    "En v2.2 endurecimos el corte DEM de 24° a 18° (eliminando alertas de ladera) y ampliamos el buffer fluvial a 40 m."
                ),
            },
            {
                "id": "andes_costa",
                "name": "Andes y costa árida",
                "zones_hint": "Ananea, Pataz, Huamachuco, Algamarca, Suyo, Secocha, Chala, Nasca",
                "reliability_tier": "Media-alta en relaveras / plantas",
                "stats": _bucket_stats(buckets["andes_costa"]),
                "honest_note": (
                    "Motor paralelo ΔVV+ + NDWI/BSI con filtro de nieve (NDSI) y lomas costeras. "
                    "Obras civiles, galpones agrícolas o cambios de humedad pueden disparar ΔVV+: contrastar siempre con la cortina Esri Wayback / S2."
                ),
            },
            {
                "id": "dragas_fluviales",
                "name": "Posibles dragas fluviales (CA-CFAR)",
                "zones_hint": "Cauces amazónicos en pasada única VV",
                "reliability_tier": "Indicativa (móvil)",
                "stats": _bucket_stats(buckets["dragas_fluviales"]),
                "honest_note": (
                    "El radar detecta retornos metálicos sobre el río en una fecha puntual; al desplazarse las embarcaciones, "
                    "una imagen óptica tomada semanas después no confirma ni descarta la draga. Requiere cruce óptico ±48 h o reporte en campo."
                ),
            },
        ],
        "disclosure": (
            "Transparencia metodológica: los benchmarks deterministas (N=22) y la validación cruzada LOSO del clasificador de fusión "
            "(N=2,307 polígonos en 5 cuencas) miden desempeño sobre sitios controlados, no una precisión censal certificada sobre las "
            "7,300+ alertas del país. Cada punto del mapa es una alerta satelital priorizada para verificación visual, periodística o en campo."
        ),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def run_recalibration_and_validation() -> tuple[dict[str, Any], dict[str, Any]]:
    recal = recalibrate_published_alerts()
    build_mining_fronts_radar(geojson_path=DEFAULT_ALERTS_GEOJSON)
    summary = build_validation_summary()
    return recal, summary


if __name__ == "__main__":
    recal, summary = run_recalibration_and_validation()
    print(
        f"[validation_summary] Recalibrado: {recal['before_count']} -> {recal['after_count']} alertas "
        f"(eliminadas ladera >=18°: {recal['removed_steep_this_run']}, "
        f"re-etiquetadas meandro <=45m: {recal['retagged_meander_this_run']})"
    )
    print(
        f"[validation_summary] Benchmark Amazonía: recall={summary['benchmarks']['amazonia_pilot']['recall']}, "
        f"FPR={summary['benchmarks']['amazonia_pilot']['false_positive_rate']} | "
        f"Árido/Andino: recall={summary['benchmarks']['arid_andean']['recall']}, "
        f"FPR={summary['benchmarks']['arid_andean']['false_positive_rate']}"
    )
