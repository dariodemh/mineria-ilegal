"""Strict schema-validated Claude Code CLI wrapper (Haiku 5.5 batch -> Opus 5.5 Devil's Advocate)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from config import CLAUDE_HAIKU_MODEL, CLAUDE_OPUS_MODEL, OUT_DIR


class AuditVerdict(BaseModel):
    alert_id: str
    classification: Literal[
        "MINERIA_ALUVIAL_ALTA_PROB",
        "MINERIA_ANDINA_O_RELAVERA_PROB",
        "POSIBLE_DRAGA_FLUVIAL",
        "PROBABLE_BANCO_DE_ARENA",
        "PROBABLE_AGRICULTURA",
        "INCONCLUSO",
    ]
    confidence: Literal["Alta", "Media", "Baja"]
    alternative_explanation: str = Field(description="Mejor explicación no-minera evaluada")
    rationale: str


class AuditBundle(BaseModel):
    auditor_model: str
    verdicts: list[AuditVerdict]


def _extract_json_block(text: str) -> str:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("La respuesta de Claude CLI no contiene un bloque JSON válido.")
    return text[start : end + 1]


def call_claude_cli(prompt: str, model: str) -> str:
    cmd = ["claude", "-p", "--model", model, "--output-format", "text"]
    proc = subprocess.run(
        cmd,
        input=prompt,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return proc.stdout.strip()


def _select_balanced_candidates(props: list[dict], max_total: int = 160) -> list[dict]:
    """Select balanced high-priority candidates across ALL Amazonia & Andean/Arid corridors."""
    by_zone: dict[str, list[dict]] = {}
    has_huanuco = any(x.get("zone_id") == "basin_huanuco" for x in props)
    for p in props:
        zid = p.get("zone_id", "unknown")
        if zid == "pilot_panguana" and has_huanuco:
            continue
        by_zone.setdefault(zid, []).append(p)

    triage_rank = {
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

    def _score(p: dict) -> tuple[int, int, int, float]:
        tr = triage_rank.get(str(p.get("pre_triage_class", "")), 2)
        is_new = 1 if p.get("novelty_status") == "POSIBLE_FOCO_NUEVO_2026" else 0
        leg = str(p.get("legal_status", "")).lower()
        high_legal = (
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
        return (tr, high_legal, is_new, float(p.get("area_ha") or 0.0))

    per_zone = max(8, max_total // max(len(by_zone), 1))
    selected: list[dict] = []
    for zid in sorted(by_zone):
        ranked = sorted(by_zone[zid], key=_score, reverse=True)
        selected.extend(ranked[:per_zone])
    return selected[:max_total]


def run_multi_model_audit(alerts_geojson: Path | None = None) -> Path:
    src_path = alerts_geojson or (OUT_DIR / "alerts_merged.geojson")
    data = json.loads(src_path.read_text(encoding="utf-8"))
    props = [f["properties"] for f in data.get("features", [])]
    if not props:
        raise RuntimeError(f"Sin alertas en {src_path} para auditar.")

    # Strip any previous audit/neon notes so Haiku/Opus evaluate purely fresh physical metrics
    clean_props = [
        {k: v for k, v in p.items() if not k.startswith(("opus_", "neon_", "patch_"))}
        for p in props
    ]
    candidates = _select_balanced_candidates(clean_props, max_total=150)

    # Paso 1: Haiku 5.5 consolida y selecciona top 36 balanceadas entre Amazonía + Andino/Árido
    haiku_prompt = (
        "Eres un analista GIS experto en Perú. Recibes alertas SAR+S2 enriquecidas de múltiples cuencas amazónicas "
        "y corredores andinos/áridos (Ananea, Pataz, Secocha, Nasca) con métricas reales (biome, delta_vh_db [o ΔVV en árido], "
        "s2_bsi, s2_ndti, s2_ndwi_p90, rectangularity, dist_to_river_m, dist_to_port_m, novelty_status [Amazon Mining Watch], "
        "pre_triage_class y legal_status [ANP, Comunidades Nativas, Catastro INGEMMET, SIGDA Arqueología, Qhapaq Ñan]). "
        "Selecciona las 36 alertas más críticas asegurando representación de casi todas las zonas (incluye al menos 2-3 alertas por zona "
        "andina/árida y prioriza POSIBLE_FOCO_NUEVO_2026, MINERIA_ALUVIAL_CANDIDATA, POSIBLE_DRAGA_AISLADA, RELAVERA_O_POZA_ANDINA_CANDIDATA "
        "y superposiciones con ANP/CCNN/Arqueología). Evita CERCA_DE_PUERTO_URBANO. "
        "Devuelve SOLO un objeto JSON {\"top_alerts\": [...]} con los registros intactos (incluyendo exactamente su campo 'id'):\n"
        + json.dumps(candidates, ensure_ascii=False)
    )
    haiku_raw = call_claude_cli(haiku_prompt, model=CLAUDE_HAIKU_MODEL)
    shortlist_json = _extract_json_block(haiku_raw)

    # Paso 2: Opus 5.5 ejecuta la auditoría escéptica ("Abogado del Diablo") usando métricas físicas reales
    opus_prompt = (
        "Actúa como físico SAR/óptico y auditor forense escéptico (Abogado del Diablo) sobre Perú (Amazonía + Andino/Árido). "
        "Cada alerta incluye: biome ('amazonia' o 'arid_andean'), delta_vh_db (en amazonia es ΔVH negativo por pérdida de bosque; "
        "en arid_andean es ΔVV positivo por nueva infraestructura/plantas/desmontes), s2_bsi, s2_ndti, s2_ndwi_p90, rectangularity, "
        "dist_to_river_m, dist_to_port_m, novelty_status (cruce con Amazon Mining Watch) y legal_status (ANP, CCNN, INGEMMET, SIGDA Arqueología). "
        "Para cada alerta, intenta primero refutarla como banco de arena, agricultura/palma, embarcación portuaria o actividad urbana/cantera legal. "
        "Devuelve SOLO un JSON válido que cumpla exactamente el schema "
        "{\"auditor_model\": \"claude-opus-5-5\", \"verdicts\": [{\"alert_id\": str, "
        "\"classification\": \"MINERIA_ALUVIAL_ALTA_PROB|MINERIA_ANDINA_O_RELAVERA_PROB|POSIBLE_DRAGA_FLUVIAL|PROBABLE_BANCO_DE_ARENA|"
        "PROBABLE_AGRICULTURA|INCONCLUSO\", \"confidence\": \"Alta|Media|Baja\", "
        "\"alternative_explanation\": str, \"rationale\": str}]}.\nDatos:\n"
        + shortlist_json
    )
    opus_raw = call_claude_cli(opus_prompt, model=CLAUDE_OPUS_MODEL)
    parsed = AuditBundle.model_validate_json(_extract_json_block(opus_raw))

    out_path = OUT_DIR / "alerts_audited.json"
    out_path.write_text(parsed.model_dump_json(indent=2), encoding="utf-8")
    print(f"Auditoría validada con Pydantic guardada en: {out_path}")
    return out_path


if __name__ == "__main__":
    run_multi_model_audit()
