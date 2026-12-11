"""
2-Agent Forensic Jury (Prosecutor vs Skeptic via local Claude Code CLI)
and Closed-Loop 3 m -> 10 m Benchmark Feedback Analyzer.

- Prosecutor Agent: argues the strongest physical/temporal case for illegal mining or dredge activity.
- Skeptic Agent (Red Team): tries to falsify each alert as river meander, SAR slope layover,
  cloud artifact, pre-existing agriculture, or river port.
- Consensus Engine: flags only genuine disagreements as `REVISION_HUMANA`.
- Closed Feedback Loop: ingests `planet_verdicts_3m.json` (exported from the HTML Studio) or
  jury consensus verdicts to compute real production precision by biome/zone/type and surface
  hard negatives + physical threshold recommendations for the free Sentinel-1/2 pipeline.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.planet_client import PLANET_AUDIT_DIR


def _extract_json_block(text: str) -> dict[str, Any]:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No valid JSON object found in CLI output.")
    return json.loads(text[start : end + 1])


def _call_claude(prompt: str, model: str = "sonnet", timeout: int = 150) -> dict[str, Any]:
    proc = subprocess.run(
        ["claude", "-p", "--model", model, "--output-format", "text"],
        input=prompt,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout,
        check=True,
    )
    return _extract_json_block(proc.stdout)


def reconcile_jury_votes(prosecutor_vote: str, skeptic_vote: str) -> str:
    """Combine Prosecutor & Skeptic votes into final consensus verdict."""
    p = prosecutor_vote.upper().strip()
    s = skeptic_vote.upper().strip()
    if p == "CONFIRMAR" and s == "CONFIRMAR":
        return "CONFIRMADO_CONSENSO"
    if p == "DESCARTAR" and s == "DESCARTAR":
        return "FALSO_POSITIVO_CONSENSO"
    return "REVISION_HUMANA"


def run_two_agent_jury(
    records: list[dict[str, Any]],
    model_prosecutor: str = "sonnet",
    model_skeptic: str = "sonnet",
    batch_size: int = 15,
) -> dict[str, dict[str, str]]:
    """
    Run Prosecutor vs Skeptic debate over Planet-audited alert records using local Claude Code CLI.
    Returns mapping alert_id -> {jury_verdict, jury_prosecutor, jury_skeptic}.
    """
    results: dict[str, dict[str, str]] = {}
    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        payload = [
            {
                "alert_id": r["alert_id"],
                "bucket": r.get("priority_bucket"),
                "zone_id": r.get("zone_id"),
                "biome": r.get("biome"),
                "alert_type": r.get("alert_type"),
                "area_ha": r.get("area_ha"),
                "delta_vh_db": r.get("delta_vh_db"),
                "s2_bsi": r.get("s2_bsi"),
                "s2_ndti": r.get("s2_ndti"),
                "legal_status": r.get("legal_status"),
                "catastro_estado": r.get("catastro_estado"),
                "reinfo_nearby": r.get("reinfo_nearby"),
                "border_threat": r.get("border_threat"),
                "nearest_protected": r.get("nearest_protected_str"),
                "planet_scene_date": r.get("scene_2026_date"),
                "planet_onset": r.get("estimated_onset_month"),
                "planet_exg_drop": r.get("exg_drop_max"),
                "timeline_exg": r.get("timeline_exg"),
            }
            for r in chunk
        ]
        blob = json.dumps(payload, ensure_ascii=False)

        p_prompt = (
            "Eres el AGENTE FISCAL en teledetección forense de minería ilegal en el Perú. "
            "Evalúa cada alerta buscando evidencia física/temporal consistente de minería, poza, relavera o draga "
            "(caída SAR ΔVH, pérdida persistente de ExG en Planet 2024->2026, BSI/NDTI altos, cruce legal sin REINFO). "
            "Responde ÚNICAMENTE con JSON estricto:\n"
            '{"votes":[{"alert_id":"...","vote":"CONFIRMAR|DUDOSO|DESCARTAR","reason":"máx 20 palabras"}]}\n\n'
            + blob
        )
        s_prompt = (
            "Eres el AGENTE DEFENSOR ESCÉPTICO (Red Team) intentando demoler falsos positivos satelitales en el Perú. "
            "Busca razones no-mineras: erosión natural de meandro/banco de arena, sombra/layover SAR en ladera de selva alta "
            "(Camanti/Palcazú), chacra/palma, puerto fluvial, o ausencia de cambio real (exg_drop cerca de 0). "
            "Responde ÚNICAMENTE con JSON estricto:\n"
            '{"votes":[{"alert_id":"...","vote":"CONFIRMAR|DUDOSO|DESCARTAR","reason":"máx 20 palabras"}]}\n\n'
            + blob
        )

        p_map: dict[str, dict[str, str]] = {}
        s_map: dict[str, dict[str, str]] = {}
        try:
            p_res = _call_claude(p_prompt, model=model_prosecutor)
            p_map = {v["alert_id"]: v for v in p_res.get("votes", [])}
        except Exception as exc:
            print(f"[planet_jury] Prosecutor batch failed: {exc}")

        try:
            s_res = _call_claude(s_prompt, model=model_skeptic)
            s_map = {v["alert_id"]: v for v in s_res.get("votes", [])}
        except Exception as exc:
            print(f"[planet_jury] Skeptic batch failed: {exc}")

        for r in chunk:
            aid = r["alert_id"]
            pv = p_map.get(aid, {"vote": "DUDOSO", "reason": "Sin respuesta CLI"})
            sv = s_map.get(aid, {"vote": "DUDOSO", "reason": "Sin respuesta CLI"})
            results[aid] = {
                "jury_verdict": reconcile_jury_votes(pv.get("vote", "DUDOSO"), sv.get("vote", "DUDOSO")),
                "jury_prosecutor": f"[{pv.get('vote')}] {pv.get('reason', '')}",
                "jury_skeptic": f"[{sv.get('vote')}] {sv.get('reason', '')}",
            }
    return results


def compute_feedback_report(verdicts_payload: dict[str, Any]) -> dict[str, Any]:
    """
    Close the loop: measure real 3 m production precision from human/jury verdicts
    and emit actionable hard negatives + threshold calibration advice for the free 10 m pipeline.
    """
    items = verdicts_payload.get("verdicts", [])
    pos_labels = {"CONFIRMADO_MINERIA", "DRAGA_CONFIRMADA", "CONFIRMADO_CONSENSO"}
    neg_labels = {"FALSO_POSITIVO", "FALSO_POSITIVO_CONSENSO"}

    by_type: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "doubt": 0})
    by_zone: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "doubt": 0})
    hard_negatives: list[dict[str, Any]] = []
    verified_positives: list[dict[str, Any]] = []

    for it in items:
        v = str(it.get("verdict") or "").upper()
        if not v or v == "NONE":
            continue
        atype = str(it.get("alert_type") or "unknown")
        zid = str(it.get("zone_id") or "unknown")
        if v in pos_labels:
            by_type[atype]["tp"] += 1
            by_zone[zid]["tp"] += 1
            verified_positives.append(
                {
                    "alert_id": it.get("alert_id"),
                    "zone_id": zid,
                    "alert_type": atype,
                    "lon": it.get("lon"),
                    "lat": it.get("lat"),
                    "estimated_onset_month": it.get("estimated_onset_month"),
                    "note": it.get("note", ""),
                }
            )
        elif v in neg_labels:
            by_type[atype]["fp"] += 1
            by_zone[zid]["fp"] += 1
            hard_negatives.append(
                {
                    "alert_id": it.get("alert_id"),
                    "zone_id": zid,
                    "alert_type": atype,
                    "lon": it.get("lon"),
                    "lat": it.get("lat"),
                    "area_ha": it.get("area_ha"),
                    "delta_vh_db": it.get("delta_vh_db"),
                    "note": it.get("note", ""),
                }
            )
        else:
            by_type[atype]["doubt"] += 1
            by_zone[zid]["doubt"] += 1

    total_tp = sum(d["tp"] for d in by_type.values())
    total_fp = sum(d["fp"] for d in by_type.values())
    overall_precision = round(total_tp / (total_tp + total_fp), 4) if (total_tp + total_fp) > 0 else None

    recommendations: list[str] = []
    for zid, stats in by_zone.items():
        denom = stats["tp"] + stats["fp"]
        if denom >= 2 and stats["fp"] / denom >= 0.4:
            if "camanti" in zid or "palcazu" in zid:
                recommendations.append(
                    f"{zid}: alta tasa FP ({stats['fp']}/{denom}) en selva alta — reducir umbral de pendiente DEM de 24° a 18° en src/gpu_detectors.py."
                )
            elif "lapampa" in zid or "huepetuhe" in zid:
                recommendations.append(
                    f"{zid}: alta tasa FP ({stats['fp']}/{denom}) cerca de meandros — ampliar buffer de cauce JRC/fluvial (+20-30 m) para excluir barras de arena dinámicas."
                )
            else:
                recommendations.append(
                    f"{zid}: revisar falsos positivos ({stats['fp']}/{denom}) e inyectar sus coordenadas en src/eval_benchmark.py."
                )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "evaluated_total": total_tp + total_fp,
        "true_positives_3m": total_tp,
        "false_positives_3m": total_fp,
        "production_precision_3m": overall_precision,
        "by_alert_type": {
            k: {**v, "precision": round(v["tp"] / (v["tp"] + v["fp"]), 4) if (v["tp"] + v["fp"]) > 0 else None}
            for k, v in by_type.items()
        },
        "by_zone": {
            k: {**v, "precision": round(v["tp"] / (v["tp"] + v["fp"]), 4) if (v["tp"] + v["fp"]) > 0 else None}
            for k, v in by_zone.items()
        },
        "calibration_recommendations": recommendations,
        "verified_positives": verified_positives,
        "hard_negatives": hard_negatives,
    }


def ingest_verdicts_file(verdicts_path: Path, out_path: Path = PLANET_AUDIT_DIR / "feedback_report.json") -> dict[str, Any]:
    payload = json.loads(verdicts_path.read_text(encoding="utf-8"))
    report = compute_feedback_report(payload)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Planet 3m verdicts into closed-loop calibration report")
    parser.add_argument("--verdicts", type=Path, required=True, help="Path to exported planet_verdicts_3m.json")
    args = parser.parse_args()
    rep = ingest_verdicts_file(args.verdicts)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("verified_positives", "hard_negatives")}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
