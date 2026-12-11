"""
Master Weekly Forensic Runner — ONE single command for the complete end-to-end workflow:

  python run_weekly_forensics.py

What it runs automatically (strictly quota-guarded, 0 km2 download spend):
  1. Active Mining Fronts & Protected Border-Invasion Radar (`src/mining_fronts.py`)
     -> clusters all alerts across 20 corridors + computes exact meters to ANP / CCNN / PIACI / Patrimonio
     -> updates public open-data `docs/data/mining_fronts.json` (MIT safe)
  2. Co-Registered 3 m Planet Forensic Studio (`src/planet_forensics.py`)
     -> pixel-for-pixel aligned Sentinel SAR + Planet 2024 + Planet 3 m 2026 + Monthly Timeline
     -> generates interactive Before/After Slider Studio `outputs/planet_audit/report_pilot.html`
  3. Optional 2-Agent Jury via local Claude Code CLI (`--with-jury`)
     -> Prosecutor vs Skeptic debate, flagging only genuine disagreements for human review
  4. Weekly Executive Forensic Dossier (`outputs/planet_audit/dossier_semanal.html`)
     -> print-to-PDF legal/journalistic briefing of Top Border-Threat Fronts & 3 m verified alerts
     -> carries mandatory `© Planet Labs PBC (Education & Research — Non-Commercial, excl. MIT)` notice.
"""

from __future__ import annotations

import argparse
import html
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.mining_fronts import MiningFront, build_mining_fronts_radar
from src.planet_client import PLANET_AUDIT_DIR
from src.planet_forensics import (
    ATTRIBUTION_TEXT,
    AlertAuditRecord,
    build_html_audit_studio,
    run_pilot_forensics,
)
from src.planet_jury_and_feedback import compute_feedback_report, run_two_agent_jury


def build_weekly_executive_dossier(
    fronts: list[MiningFront],
    records: list[AlertAuditRecord],
    quota_summary: dict[str, Any],
    out_html: Path,
) -> Path:
    """Generate a print-ready (PDF) Weekly Forensic Executive Dossier for FEMA / SERNANP / Journalists."""
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    n_inv = sum(1 for f in fronts if f.border_threat == "INVASION_ACTIVA")
    n_imm = sum(1 for f in fronts if f.border_threat == "AMENAZA_INMINENTE")
    n_app = sum(1 for f in fronts if f.border_threat == "APROXIMACION")

    # Top 15 most urgent fronts
    front_rows: list[str] = []
    for f in fronts[:15]:
        tcls = "t-red" if f.border_threat == "INVASION_ACTIVA" else ("t-amber" if f.border_threat == "AMENAZA_INMINENTE" else "t-blue")
        dist_txt = "DENTRO (0 m)" if f.nearest_protected_dist_m == 0 else (f"{int(f.nearest_protected_dist_m)} m" if f.nearest_protected_dist_m is not None else "-")
        front_rows.append(
            f"""
            <tr>
              <td><b>{html.escape(f.front_id)}</b><br/><small>{html.escape(f.zone_name)}</small></td>
              <td><span class="tag {tcls}">{html.escape(f.border_threat)}</span></td>
              <td>{html.escape(str(f.nearest_protected_type or "-"))}:<br/><b>{html.escape(str(f.nearest_protected_name or "-"))}</b> ({dist_txt})</td>
              <td><b>{f.total_area_ha:.1f} ha</b><br/><small>{f.alert_count} alertas · {f.new_2026_pct:.0f}% nuevo 2026</small></td>
              <td>{f.no_reinfo_pct:.0f}% sin REINFO<br/><small>{f.extinguished_or_no_cadastre_pct:.0f}% ext/sin catastro</small></td>
              <td><b>{f.urgency_score:.0f}/100</b></td>
            </tr>
            """
        )

    # Top critical 3 m verified cases (prioritizing onset detected or Jury consensus)
    ranked_recs = sorted(
        records,
        key=lambda r: (
            2 if r.jury_verdict == "CONFIRMADO_CONSENSO" else (0 if r.jury_verdict == "FALSO_POSITIVO_CONSENSO" else 1),
            1 if r.estimated_onset_month else 0,
            1 if "ANP" in r.priority_bucket or "QHAPAQ" in r.priority_bucket else 0,
            r.area_ha,
        ),
        reverse=True,
    )

    case_blocks: list[str] = []
    for idx, r in enumerate(ranked_recs[:10], start=1):
        img = f'<img src="{html.escape(r.card_rel)}" alt="{html.escape(r.alert_id)}" />' if r.card_rel else ""
        jury_line = f" | <b>Jurado:</b> {html.escape(r.jury_verdict)}" if r.jury_verdict else ""
        case_blocks.append(
            f"""
            <section class="case">
              <h3>Caso #{idx:02d} — {html.escape(r.alert_id)} ({html.escape(r.priority_bucket)})</h3>
              <p class="meta">
                <b>Zona:</b> {html.escape(r.zone_name)} | <b>Frente:</b> {html.escape(r.front_id or "-")} |
                <b>Área:</b> {r.area_ha:.2f} ha | <b>Coords WGS84:</b> {r.lat:.5f}, {r.lon:.5f}<br/>
                <b>Frontera protegida:</b> {html.escape(r.nearest_protected_str or r.legal_status)} |
                <b>Catastro / REINFO:</b> {html.escape(r.catastro_estado or "-")} / {html.escape(str(r.reinfo_nearby))}<br/>
                <b>Evidencia 3 m:</b> Escena <code>{html.escape(str(r.scene_2026_id or "Basemap"))}</code> ({html.escape(str(r.scene_2026_date or "-"))}) |
                <b>Aparición persistente:</b> {html.escape(r.estimated_onset_month or "pre-2024 / estable")}{jury_line}
              </p>
              {img}
            </section>
            """
        )

    cum = quota_summary.get("cumulative", {})
    doc = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8" />
<title>Boletín Forense Semanal — Minería Ilegal Perú (Verificado 3 m)</title>
<style>
  body {{ font-family:Georgia, 'Segoe UI', serif; color:#111827; max-width:1020px; margin:24px auto; padding:0 18px 60px; line-height:1.45; }}
  h1 {{ margin:0 0 4px; font-size:1.55rem; }}
  .sub {{ color:#4b5563; font-size:0.88rem; margin-bottom:16px; }}
  .kpi-row {{ display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin:16px 0; }}
  .kpi {{ border:1px solid #d1d5db; border-radius:8px; padding:10px 12px; background:#f9fafb; }}
  .kpi b {{ font-size:1.35rem; display:block; }}
  .kpi span {{ font-size:0.76rem; color:#4b5563; }}
  .notice {{ background:#fffbeb; border:1px solid #f59e0b; padding:10px 12px; border-radius:6px; font-size:0.8rem; margin:14px 0; }}
  table {{ width:100%; border-collapse:collapse; font-size:0.8rem; font-family:system-ui,sans-serif; margin:12px 0 24px; }}
  th, td {{ border:1px solid #e5e7eb; padding:7px 8px; text-align:left; vertical-align:top; }}
  th {{ background:#111827; color:#fff; }}
  .tag {{ display:inline-block; padding:2px 6px; border-radius:4px; font-size:0.7rem; font-weight:700; }}
  .t-red {{ background:#fee2e2; color:#991b1b; }}
  .t-amber {{ background:#fef3c7; color:#92400e; }}
  .t-blue {{ background:#dbeafe; color:#1e40af; }}
  .case {{ border-top:2px solid #111827; padding-top:12px; margin-top:20px; break-inside:avoid; }}
  .case h3 {{ margin:0 0 6px; font-size:1.05rem; font-family:system-ui,sans-serif; }}
  .case .meta {{ font-family:system-ui,sans-serif; font-size:0.8rem; color:#374151; margin:0 0 8px; }}
  .case img {{ width:100%; height:auto; border:1px solid #d1d5db; border-radius:4px; }}
  .btn-bar {{ margin-bottom:14px; font-family:system-ui,sans-serif; }}
  .btn-bar button {{ padding:7px 12px; background:#111827; color:#fff; border:none; border-radius:6px; cursor:pointer; margin-right:8px; }}
  @media print {{ .btn-bar {{ display:none; }} body {{ margin:0; max-width:none; }} }}
</style>
</head>
<body>
<div class="btn-bar">
  <button onclick="window.print()">Imprimir / Exportar Dossier PDF</button>
  <button onclick="window.open('report_pilot.html','_blank')">Abrir Estudio Interactivo con Slider 2024↔2026</button>
</div>
<h1>Boletín Forense de Frentes Mineros y Fronteras Protegidas — Perú</h1>
<div class="sub">Generado el {now_str} · Pipeline Sentinel-1/2 (10 m) + Verificación Óptica SuperDove (3 m) · Proyecto abierto <code>mineria-ilegal</code></div>

<div class="kpi-row">
  <div class="kpi"><b>{len(fronts)}</b><span>Frentes Activos agrupados (20 corredores)</span></div>
  <div class="kpi"><b style="color:#991b1b">{n_inv}</b><span>Frentes en INVASIÓN ACTIVA (0 m)</span></div>
  <div class="kpi"><b style="color:#b45309">{n_imm}</b><span>Amenaza inminente (&le; 500 m de frontera)</span></div>
  <div class="kpi"><b>{n_app}</b><span>En aproximación (500 m – 2 km)</span></div>
</div>

<div class="notice">
  <b>Nota metodológica y de licencia:</b> Las alertas son indicativas de teledetección para priorizar fiscalización técnica (FEMA / SERNANP / OEFA) y verificación en campo; no constituyen imputación legal definitiva. El código del proyecto es MIT; las figuras ilustrativas a 3 m son <b>© {html.escape(ATTRIBUTION_TEXT)}</b> (uso estrictamente no comercial de investigación, excluidas de MIT). Cuota acumulada: {cum.get("total_basemap_tiles", 0)} basemap tiles / {cum.get("total_scene_tiles", 0)} scene tiles / {cum.get("total_download_km2", 0.0)} km².
</div>

<h2>1. Radar de Frentes Activos con Mayor Urgencia de Frontera (Top 15)</h2>
<table>
  <thead>
    <tr>
      <th>Frente / Corredor</th>
      <th>Nivel Frontera</th>
      <th>Área Protegida / Territorio Más Cercano</th>
      <th>Magnitud</th>
      <th>Cruce Legal</th>
      <th>Urgencia</th>
    </tr>
  </thead>
  <tbody>{"".join(front_rows)}</tbody>
</table>

<h2>2. Casos Prioritarios Auditados a 3 m (Co-registrados SAR ↔ 2024 ↔ 2026)</h2>
{"".join(case_blocks)}
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(doc, encoding="utf-8")
    return out_html


def main() -> None:
    parser = argparse.ArgumentParser(description="Master Weekly Forensic Runner (Fronts + 3m Slider + Jury + Dossier)")
    parser.add_argument("--mode", default="pilot", choices=("pilot", "anp", "dragas", "qhapaq", "new2026"))
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--zone", default=None)
    parser.add_argument("--max-basemap-tiles", type=int, default=450)
    parser.add_argument("--max-scene-tiles", type=int, default=260)
    parser.add_argument("--with-jury", action="store_true", help="Run 2-Agent Prosecutor vs Skeptic Jury via Claude CLI")
    parser.add_argument("--update-web", action="store_true", help="Also refresh docs/planet_showcase/ (Top 9 curated cases) for mineria.dariomorales.com")
    parser.add_argument("--output-name", default="pilot")
    args = parser.parse_args()

    print("=== [1/4] Radar de Frentes Activos y Fronteras Protegidas ===")
    fronts, alert_to_front = build_mining_fronts_radar()
    inv = sum(1 for f in fronts if f.border_threat == "INVASION_ACTIVA")
    imm = sum(1 for f in fronts if f.border_threat == "AMENAZA_INMINENTE")
    print(f"  {len(fronts)} frentes activos | INVASION_ACTIVA={inv} | AMENAZA_INMINENTE(<500m)={imm}")

    print("\n=== [2/4] Estudio Forense 3 m Co-registrado + Slider 2024<->2026 ===")
    studio_html, records = run_pilot_forensics(
        mode=args.mode,
        limit=args.limit,
        zone_filter=args.zone,
        max_basemap_tiles=args.max_basemap_tiles,
        max_scene_tiles=args.max_scene_tiles,
        output_name=args.output_name,
        fronts_lookup=alert_to_front,
    )

    manifest_path = PLANET_AUDIT_DIR / f"audit_{args.output_name}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if args.with_jury and records:
        print("\n=== [3/4] Jurado 2-Agentes (Fiscal vs Escéptico vía Claude CLI) ===")
        jmap = run_two_agent_jury([asdict(r) for r in records])
        for r in records:
            if r.alert_id in jmap:
                r.jury_verdict = jmap[r.alert_id]["jury_verdict"]
                r.jury_prosecutor = jmap[r.alert_id]["jury_prosecutor"]
                r.jury_skeptic = jmap[r.alert_id]["jury_skeptic"]
        manifest["records"] = [asdict(r) for r in records]
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        build_html_audit_studio(records, manifest["quota"], studio_html)

        # Also compute automatic jury consensus feedback report
        fb = compute_feedback_report(
            {
                "verdicts": [
                    {
                        "alert_id": r.alert_id,
                        "zone_id": r.zone_id,
                        "alert_type": r.alert_type,
                        "lon": r.lon,
                        "lat": r.lat,
                        "area_ha": r.area_ha,
                        "delta_vh_db": r.delta_vh_db,
                        "estimated_onset_month": r.estimated_onset_month,
                        "verdict": r.jury_verdict,
                    }
                    for r in records
                ]
            }
        )
        (PLANET_AUDIT_DIR / "jury_feedback_report.json").write_text(
            json.dumps(fb, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"  Consenso Jurado: TP={fb['true_positives_3m']} FP={fb['false_positives_3m']} Prec={fb['production_precision_3m']}")
    else:
        print("\n=== [3/4] Jurado 2-Agentes omitido (pasa --with-jury para activarlo) ===")

    print("\n=== [4/4] Boletín / Dossier Forense Semanal (PDF-ready) ===")
    dossier_html = build_weekly_executive_dossier(
        fronts, records, manifest["quota"], PLANET_AUDIT_DIR / "dossier_semanal.html"
    )
    print(f"  Estudio interactivo: {studio_html}")
    print(f"  Dossier semanal PDF: {dossier_html}")

    if args.update_web:
        from src.web_showcase_builder import build_public_showcase

        print("\n=== [5/5] Actualizando Comparador 3 m para mineria.dariomorales.com ===")
        build_public_showcase(limit=9)


if __name__ == "__main__":
    main()
