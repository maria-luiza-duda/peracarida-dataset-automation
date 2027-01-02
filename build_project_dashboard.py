#!/usr/bin/env python3
"""Gera um dashboard visual dinâmico (HTML estático autocontido) do projeto Peracarida.

Lê automaticamente os arquivos atualizados do pipeline (**0 chamadas à API do
Gemini**, zero dependências externas, funciona offline no navegador/tablet):
- ``master_index.csv``
- ``checkpoint_vlm.json``
- ``species_completeness_audit.csv``
- ``visual_gate_out/rescue_list.json``
- ``visual_gate_out/visual_gate_report.csv`` (opcional)
- CSVs do crawler em ``--pipeline-dir`` (``worms_all_references.csv``,
  ``worms_missing_closed_access.csv``, ``worms_realmente_fechados_priorizados.csv``,
  ``worms_lista_final_manual_enxuta.csv``, ``worms_pendentes_pos_busca_web.csv``)

Seções geradas em ``project_dashboard.html``:
1. Funil estilo **PRISMA** (WoRMS → descartados/fechados → PDFs processados →
   espécies únicas nas descrições → espécies no binding → Tiers 1/2/3).
2. Gráfico de barras empilhadas por **Ordem** (``TIER_1_GOLD_DUAL_VIEW``,
   ``TIER_2_SILVER_CANONICAL``, ``TIER_3_BRONZE_INCOMPLETE``).
3. Gráfico de **`missing_reason`**.
4. Status da **Quarentena / Resgate / Hugging Face**.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

TARGET_ORDERS: Tuple[str, ...] = ("Amphipoda", "Cumacea", "Isopoda", "Mysida", "Tanaidacea")
RECOVERABLE_VERDICTS = {
    "HIGH_INK_SOLID",
    "SCALE_OR_CAPTION",
    "HAS_OTHER_PARTS_OR_APPENDAGES",
    "CUT_OFF_BODY",
}


def _read_csv(path: Optional[Path]) -> List[Dict[str, str]]:
    if path is None or not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _first_existing(candidates: Sequence[Optional[Path]]) -> Optional[Path]:
    for c in candidates:
        if c is not None and c.is_file():
            return c
    return None


def _collect_metrics(
    master_index_path: Optional[Path],
    checkpoint_path: Optional[Path],
    audit_csv_path: Optional[Path],
    rescue_list_path: Optional[Path],
    visual_gate_path: Optional[Path],
    pipeline_dir: Optional[Path],
    hf_published_count: Optional[int],
) -> Dict[str, object]:
    # 1. Pipeline / PRISMA CSVs
    prisma: Dict[str, int] = {}
    if pipeline_dir and pipeline_dir.is_dir():
        w_all = _read_csv(pipeline_dir / "worms_all_references.csv")
        if w_all:
            prisma["worms_rows"] = len(w_all)
            prisma["worms_unique_taxa"] = len({(r.get("aphia_id") or "").strip() for r in w_all if (r.get("aphia_id") or "").strip()})
            prisma["worms_unique_refs"] = len({(r.get("source_id") or "").strip() for r in w_all if (r.get("source_id") or "").strip()})
            prisma["worms_no_doi"] = sum(1 for r in w_all if not (r.get("doi") or "").strip())
            prisma["worms_no_link"] = sum(
                1 for r in w_all if not (r.get("doi") or "").strip() and not (r.get("url") or "").strip() and not (r.get("link") or "").strip()
            )
        for key, fname in (
            ("missing_closed_1136", "worms_missing_closed_access.csv"),
            ("priorizados_1080", "worms_realmente_fechados_priorizados.csv"),
            ("manual_enxuta_637", "worms_lista_final_manual_enxuta.csv"),
            ("pendentes_pos_web", "worms_pendentes_pos_busca_web.csv"),
        ):
            rows = _read_csv(pipeline_dir / fname)
            if rows:
                prisma[key] = len(rows)

    # 2. master_index.csv
    mi_rows = _read_csv(master_index_path)
    total_pdfs = len(mi_rows)
    sources = dict(Counter((r.get("source") or "").strip() for r in mi_rows).most_common())

    # 3. checkpoint_vlm.json
    done_pdfs = 0
    desc_count = 0
    img_count = 0
    unique_desc_sp = 0
    unique_img_sp = 0
    zero_desc_pdfs = 0
    zero_img_pdfs = 0
    empty_img_sp = 0
    if checkpoint_path and checkpoint_path.is_file():
        ckpt = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        done_sha = [str(s) for s in ckpt.get("done_sha", [])]
        done_pdfs = len(done_sha)
        desc_recs = ckpt.get("desc_records", [])
        img_recs = ckpt.get("img_records", [])
        desc_count = len(desc_recs)
        img_count = len(img_recs)
        d_by_sha: Dict[str, int] = defaultdict(int)
        i_by_sha: Dict[str, int] = defaultdict(int)
        d_names = set()
        i_names = set()
        for d in desc_recs:
            d_by_sha[str(d.get("pdf_sha256") or "")] += 1
            sp = " ".join(str(d.get("species_name") or "").strip().lower().split())
            if sp:
                d_names.add(sp)
        for im in img_recs:
            i_by_sha[str(im.get("pdf_sha256") or "")] += 1
            sp = " ".join(str(im.get("species_name") or "").strip().lower().split())
            if sp:
                i_names.add(sp)
            else:
                empty_img_sp += 1
        unique_desc_sp = len(d_names)
        unique_img_sp = len(i_names)
        zero_desc_pdfs = sum(1 for s in done_sha if d_by_sha[s] == 0)
        zero_img_pdfs = sum(1 for s in done_sha if i_by_sha[s] == 0)

    # 4. species_completeness_audit.csv
    audit_rows = _read_csv(audit_csv_path)
    tier_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    by_order: Dict[str, Counter[str]] = defaultdict(Counter)
    for r in audit_rows:
        order = (r.get("order") or "Other").strip() or "Other"
        tier = (r.get("completeness_tier") or "UNKNOWN").strip()
        reason = (r.get("missing_reason_refined") or r.get("missing_reason") or "UNKNOWN").strip()
        tier_counts[tier] += 1
        reason_counts[reason] += 1
        by_order[order]["total"] += 1
        by_order[order][tier] += 1

    ordered_orders = [o for o in TARGET_ORDERS if o in by_order]
    for o in sorted(by_order.keys()):
        if o not in ordered_orders:
            ordered_orders.append(o)

    order_table = [
        {
            "order": o,
            "total": by_order[o]["total"],
            "tier1": by_order[o]["TIER_1_GOLD_DUAL_VIEW"],
            "tier2": by_order[o]["TIER_2_SILVER_CANONICAL"],
            "tier3": by_order[o]["TIER_3_BRONZE_INCOMPLETE"],
        }
        for o in ordered_orders
    ]

    # 5. Quarantine & rescue status
    rescued_count = 0
    rejected_count = 0
    if rescue_list_path and rescue_list_path.is_file():
        rdata = json.loads(rescue_list_path.read_text(encoding="utf-8"))
        rescued_count = len({str(x).strip().lower() for x in rdata.get("rescued_filenames", []) if str(x).strip()})
        rejected_count = len({str(x).strip().lower() for x in rdata.get("rejected_filenames", []) if str(x).strip()})

    vg_rows = _read_csv(visual_gate_path)
    vg_total_reject = sum(1 for r in vg_rows if (r.get("final_status") or "").strip().upper() == "REJECT")
    vg_recoverable = sum(
        1
        for r in vg_rows
        if (r.get("final_status") or "").strip().upper() == "REJECT"
        and (r.get("final_verdict") or "").strip().upper() in RECOVERABLE_VERDICTS
    )
    vg_pass = sum(1 for r in vg_rows if (r.get("final_status") or "").strip().upper() == "PASS")
    awaiting_review = max(0, vg_recoverable - rescued_count - rejected_count)

    # Se não informado explicitamente, estima HF = PASS do visual gate + resgatados
    hf_total = hf_published_count if hf_published_count is not None else (vg_pass + rescued_count if vg_rows else rescued_count)

    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "prisma": prisma,
        "total_pdfs": total_pdfs or done_pdfs,
        "done_pdfs": done_pdfs,
        "desc_count": desc_count,
        "img_count": img_count,
        "unique_desc_sp": unique_desc_sp,
        "unique_img_sp": unique_img_sp,
        "zero_desc_pdfs": zero_desc_pdfs,
        "zero_img_pdfs": zero_img_pdfs,
        "empty_img_sp": empty_img_sp,
        "bound_species": len(audit_rows),
        "tiers": {
            "TIER_1_GOLD_DUAL_VIEW": tier_counts.get("TIER_1_GOLD_DUAL_VIEW", 0),
            "TIER_2_SILVER_CANONICAL": tier_counts.get("TIER_2_SILVER_CANONICAL", 0),
            "TIER_3_BRONZE_INCOMPLETE": tier_counts.get("TIER_3_BRONZE_INCOMPLETE", 0),
        },
        "order_table": order_table,
        "missing_reasons": dict(reason_counts.most_common()),
        "sources": sources,
        "quarantine": {
            "hf_published": hf_total,
            "rescued": rescued_count,
            "rejected": rejected_count,
            "awaiting_review": awaiting_review,
            "vg_total_reject": vg_total_reject,
            "vg_recoverable": vg_recoverable,
            "vg_pass": vg_pass,
        },
    }


def render_dashboard_html(data: Dict[str, object]) -> str:
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Peracarida Multimodal Dataset — Dashboard</title>
  <style>
    :root {{
      --bg: #f3f6fb;
      --card: #ffffff;
      --text: #111827;
      --muted: #6b7280;
      --border: #e5e7eb;
      --t1: #16a34a;
      --t2: #2563eb;
      --t3: #dc2626;
      --amber: #d97706;
      --slate: #334155;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      padding: 18px;
    }}
    .container {{ max-width: 1280px; margin: 0 auto; }}
    header {{ margin-bottom: 18px; }}
    h1 {{ margin: 0; font-size: 1.45rem; }}
    .sub {{ color: var(--muted); font-size: 0.86rem; margin-top: 4px; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 12px;
      margin-bottom: 18px;
    }}
    .kpi {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px 16px;
      box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }}
    .kpi .label {{ font-size: 0.78rem; color: var(--muted); font-weight: 600; }}
    .kpi .val {{ font-size: 1.55rem; font-weight: 800; margin-top: 4px; }}
    .kpi .note {{ font-size: 0.74rem; color: var(--muted); margin-top: 2px; }}
    .grid-2 {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 14px;
      margin-bottom: 14px;
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px 18px;
      box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }}
    .card h2 {{ margin: 0 0 12px; font-size: 1.02rem; }}
    .funnel-step {{
      display: grid;
      grid-template-columns: 240px 1fr 90px;
      align-items: center;
      gap: 10px;
      margin-bottom: 8px;
      font-size: 0.82rem;
    }}
    @media (max-width: 600px) {{
      .funnel-step {{ grid-template-columns: 1fr 70px; }}
      .funnel-bar-wrap {{ grid-column: 1 / -1; }}
    }}
    .funnel-bar-wrap {{
      background: #eef2f7;
      border-radius: 999px;
      height: 20px;
      overflow: hidden;
    }}
    .funnel-bar {{
      height: 100%;
      border-radius: 999px;
      transition: width 0.3s ease;
    }}
    .funnel-num {{ text-align: right; font-weight: 700; font-variant-numeric: tabular-nums; }}
    .legend {{
      display: flex;
      gap: 14px;
      flex-wrap: wrap;
      font-size: 0.78rem;
      margin-bottom: 10px;
      color: var(--slate);
    }}
    .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 5px; }}
    .bar-row {{
      display: grid;
      grid-template-columns: 100px 1fr 70px;
      align-items: center;
      gap: 10px;
      margin-bottom: 10px;
      font-size: 0.83rem;
    }}
    .stacked {{
      display: flex;
      height: 24px;
      border-radius: 6px;
      overflow: hidden;
      background: #eef2f7;
    }}
    .seg {{
      display: flex;
      align-items: center;
      justify-content: center;
      color: #fff;
      font-size: 0.72rem;
      font-weight: 700;
      min-width: 0;
    }}
    .reason-row {{
      display: grid;
      grid-template-columns: 205px 1fr 56px;
      align-items: center;
      gap: 8px;
      margin-bottom: 8px;
      font-size: 0.78rem;
    }}
    .q-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 10px;
    }}
    .q-box {{
      border-radius: 10px;
      padding: 12px;
      background: #f8fafc;
      border: 1px solid var(--border);
    }}
    .q-box .ql {{ font-size: 0.74rem; color: var(--muted); font-weight: 600; }}
    .q-box .qv {{ font-size: 1.4rem; font-weight: 800; margin-top: 3px; }}
    footer {{ color: var(--muted); font-size: 0.76rem; margin-top: 12px; text-align: center; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Peracarida Multimodal Dataset — Dashboard do Projeto</h1>
      <div class="sub" id="subLine"></div>
    </header>

    <section class="kpi-grid" id="kpiGrid"></section>

    <section class="card" style="margin-bottom:14px;">
      <h2>1. Funil PRISMA Completo (WoRMS → PDFs → Espécies → 3 Tiers)</h2>
      <div id="prismaFunnel"></div>
    </section>

    <div class="grid-2">
      <section class="card">
        <h2>2. Completude por Ordem (Barras Empilhadas)</h2>
        <div class="legend">
          <span><i class="dot" style="background:var(--t1)"></i>TIER_1_GOLD_DUAL_VIEW</span>
          <span><i class="dot" style="background:var(--t2)"></i>TIER_2_SILVER_CANONICAL</span>
          <span><i class="dot" style="background:var(--t3)"></i>TIER_3_BRONZE_INCOMPLETE</span>
        </div>
        <div id="orderChart"></div>
      </section>

      <section class="card">
        <h2>3. Motivos de Ausência (<code>missing_reason</code>)</h2>
        <div id="reasonChart"></div>
      </section>
    </div>

    <section class="card">
      <h2>4. Status da Quarentena, Resgate e Hugging Face</h2>
      <div class="q-grid" id="quarantineGrid"></div>
    </section>

    <footer>Gerado automaticamente por <code>build_project_dashboard.py</code> (0 chamadas Gemini · 100% offline).</footer>
  </div>

  <script>
    const D = {payload};
    const fmt = (n) => Number(n || 0).toLocaleString("pt-BR");

    document.getElementById("subLine").textContent =
      `Atualizado em ${{D.generated_utc}} · ${{fmt(D.done_pdfs)}}/${{fmt(D.total_pdfs)}} PDFs · ${{fmt(D.bound_species)}} espécies no binding multimodal`;

    const usable = (D.tiers.TIER_1_GOLD_DUAL_VIEW || 0) + (D.tiers.TIER_2_SILVER_CANONICAL || 0);
    const usablePct = D.bound_species ? ((usable / D.bound_species) * 100).toFixed(1) : "0.0";

    const kpis = [
      ["PDFs Processados", `${{fmt(D.done_pdfs)}} / ${{fmt(D.total_pdfs)}}`, `${{fmt(D.zero_desc_pdfs)}} com 0 desc · ${{fmt(D.zero_img_pdfs)}} com 0 img`],
      ["Descrições Extraídas", fmt(D.desc_count), `${{fmt(D.unique_desc_sp)}} espécies únicas`],
      ["Recortes de Imagem", fmt(D.img_count), `${{fmt(D.unique_img_sp)}} espécies únicas (${{fmt(D.empty_img_sp)}} sem nome)`],
      ["Espécies no Binding", fmt(D.bound_species), `INNER JOIN (sha, species_name)`],
      ["Aproveitável (T1 + T2)", `${{fmt(usable)}} (${{usablePct}}%)`, `T1: ${{fmt(D.tiers.TIER_1_GOLD_DUAL_VIEW)}} · T2: ${{fmt(D.tiers.TIER_2_SILVER_CANONICAL)}}`],
      ["Publicadas no HF", fmt(D.quarantine.hf_published), `Resgatadas: ${{fmt(D.quarantine.rescued)}}`],
    ];
    document.getElementById("kpiGrid").innerHTML = kpis.map(([l, v, n]) => `
      <div class="kpi"><div class="label">${{l}}</div><div class="val">${{v}}</div><div class="note">${{n}}</div></div>
    `).join("");

    const p = D.prisma || {{}};
    const funnelSteps = [
      p.worms_rows ? ["Registros WoRMS (bruto)", p.worms_rows, "#475569"] : null,
      p.worms_unique_taxa ? ["Táxons únicos WoRMS (aphia_id)", p.worms_unique_taxa, "#64748b"] : null,
      p.worms_unique_refs ? ["Referências únicas WoRMS", p.worms_unique_refs, "#64748b"] : null,
      p.missing_closed_1136 ? ["Não obtidos inicialmente (closed/erro)", p.missing_closed_1136, "#f59e0b"] : null,
      p.pendentes_pos_web ? ["Pendentes pós-busca web", p.pendentes_pos_web, "#d97706"] : null,
      ["PDFs processados (checkpoint)", D.done_pdfs, "#0284c7"],
      ["Espécies únicas (descrições)", D.unique_desc_sp, "#2563eb"],
      ["Espécies no species_completeness_audit", D.bound_species, "#4f46e5"],
      ["TIER_1_GOLD_DUAL_VIEW", D.tiers.TIER_1_GOLD_DUAL_VIEW, "#16a34a"],
      ["TIER_2_SILVER_CANONICAL", D.tiers.TIER_2_SILVER_CANONICAL, "#2563eb"],
      ["TIER_3_BRONZE_INCOMPLETE", D.tiers.TIER_3_BRONZE_INCOMPLETE, "#dc2626"],
    ].filter(Boolean);
    const maxF = Math.max(...funnelSteps.map((s) => s[1]), 1);
    document.getElementById("prismaFunnel").innerHTML = funnelSteps.map(([label, val, color]) => `
      <div class="funnel-step">
        <div>${{label}}</div>
        <div class="funnel-bar-wrap"><div class="funnel-bar" style="width:${{Math.max(1.5, (val / maxF) * 100).toFixed(1)}}%;background:${{color}}"></div></div>
        <div class="funnel-num">${{fmt(val)}}</div>
      </div>
    `).join("");

    const maxOrd = Math.max(...D.order_table.map((r) => r.total), 1);
    document.getElementById("orderChart").innerHTML = D.order_table.map((r) => {{
      const w1 = (r.tier1 / maxOrd) * 100;
      const w2 = (r.tier2 / maxOrd) * 100;
      const w3 = (r.tier3 / maxOrd) * 100;
      return `
        <div class="bar-row">
          <div><strong>${{r.order}}</strong></div>
          <div class="stacked" title="T1=${{r.tier1}} | T2=${{r.tier2}} | T3=${{r.tier3}}">
            <div class="seg" style="width:${{w1}}%;background:var(--t1)">${{r.tier1 >= 6 ? r.tier1 : ""}}</div>
            <div class="seg" style="width:${{w2}}%;background:var(--t2)">${{r.tier2 >= 6 ? r.tier2 : ""}}</div>
            <div class="seg" style="width:${{w3}}%;background:var(--t3)">${{r.tier3 >= 6 ? r.tier3 : ""}}</div>
          </div>
          <div class="funnel-num">${{fmt(r.total)}}</div>
        </div>
      `;
    }}).join("");

    const rEntries = Object.entries(D.missing_reasons || {{}});
    const maxR = Math.max(...rEntries.map(([, v]) => v), 1);
    const rColors = {{
      OK: "#16a34a",
      LIKELY_CONVENTION_SINGLE_VIEW: "#0284c7",
      TRUE_LITERATURE_ABSENCE: "#475569",
      LIKELY_LITERATURE_ABSENCE: "#64748b",
      CANDIDATE_EXTRACTION_LOSS: "#d97706",
      MISSING_TEXT: "#dc2626",
      MISSING_CANONICAL_AND_TEXT: "#991b1b",
    }};
    document.getElementById("reasonChart").innerHTML = rEntries.map(([k, v]) => `
      <div class="reason-row">
        <code>${{k}}</code>
        <div class="funnel-bar-wrap"><div class="funnel-bar" style="width:${{Math.max(2, (v / maxR) * 100).toFixed(1)}}%;background:${{rColors[k] || "#475569"}}"></div></div>
        <div class="funnel-num">${{fmt(v)}}</div>
      </div>
    `).join("");

    const q = D.quarantine;
    const qBoxes = [
      ["Publicadas no Hugging Face", fmt(q.hf_published), "#16a34a"],
      ["Resgatadas (rescue_list.json)", fmt(q.rescued), "#2563eb"],
      ["Descartadas (rejected_filenames)", fmt(q.rejected), "#111827"],
      ["Aguardando revisão (recuperáveis)", fmt(q.awaiting_review), "#d97706"],
      ["Total REJECT no visual_gate", fmt(q.vg_total_reject), "#64748b"],
    ];
    document.getElementById("quarantineGrid").innerHTML = qBoxes.map(([l, v, c]) => `
      <div class="q-box" style="border-top:4px solid ${{c}}">
        <div class="ql">${{l}}</div>
        <div class="qv" style="color:${{c}}">${{v}}</div>
      </div>
    `).join("");
  </script>
</body>
</html>
"""


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gera project_dashboard.html dinâmico com funil PRISMA, 3 Tiers por ordem, missing_reason e status de quarentena."
    )
    parser.add_argument("--master-index", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--audit-csv", type=Path, default=None)
    parser.add_argument("--rescue-list", type=Path, default=None)
    parser.add_argument("--visual-gate", type=Path, default=None)
    parser.add_argument("--pipeline-dir", type=Path, default=None, help="Pasta com CSVs WoRMS (_pipeline/).")
    parser.add_argument("--hf-published-count", type=int, default=None, help="Opcional: contagem exata de PNGs no Hugging Face.")
    parser.add_argument("--output", type=Path, default=Path("project_dashboard.html"))
    args = parser.parse_args(list(argv) if argv is not None else None)

    mi_p = _first_existing([args.master_index, Path("work/master_index.csv"), Path("master_index.csv")])
    ck_p = _first_existing([args.checkpoint, Path("work/checkpoint_vlm.json"), Path("checkpoint_vlm.json")])
    au_p = _first_existing([
        args.audit_csv,
        Path("species_audit_after/species_completeness_audit.csv"),
        Path("species_audit_out/species_completeness_audit.csv"),
        Path("species_completeness_audit.csv"),
    ])
    rl_p = _first_existing([args.rescue_list, Path("visual_gate_out/rescue_list.json"), Path("rescue_list.json")])
    vg_p = _first_existing([args.visual_gate, Path("visual_gate_out/visual_gate_report.csv"), Path("visual_gate_report.csv")])

    data = _collect_metrics(
        master_index_path=mi_p,
        checkpoint_path=ck_p,
        audit_csv_path=au_p,
        rescue_list_path=rl_p,
        visual_gate_path=vg_p,
        pipeline_dir=args.pipeline_dir,
        hf_published_count=args.hf_published_count,
    )
    html = render_dashboard_html(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html, encoding="utf-8")

    print("=" * 68)
    print("PROJECT DASHBOARD GERADO (0 CHAMADAS GEMINI)")
    print("=" * 68)
    print(f"Arquivo:    {args.output.resolve()}")
    print(f"PDFs:       {data['done_pdfs']} / {data['total_pdfs']}")
    print(f"Descrições: {data['desc_count']} ({data['unique_desc_sp']} espécies únicas)")
    print(f"Binding:    {data['bound_species']} espécies | Tiers: {data['tiers']}")
    print(f"Quarentena: {data['quarantine']}")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
