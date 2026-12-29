#!/usr/bin/env python3
"""Gera uma interface HTML estática local para revisão visual da quarentena.

Lê ``visual_gate_out/visual_gate_report.csv`` (sem dependências externas e com
0 chamadas à API do Gemini), filtra por padrão os vereditos recuperáveis mais
promissores e gera um único arquivo ``review_quarantine.html`` que funciona
abrindo diretamente no navegador (duplo clique).

Vereditos recuperáveis incluídos por padrão:
- ``HIGH_INK_SOLID``
- ``SCALE_OR_CAPTION``
- ``HAS_OTHER_PARTS_OR_APPENDAGES``
- ``CUT_OFF_BODY``

Use ``--include-all`` para exibir todos os registros com ``final_status=REJECT``
(incluindo ``NON_WHOLE_BODY_LABEL``).

Exemplos de uso:
    # Local (apontando para a pasta baixada do Google Drive)
    python build_quarantine_reviewer.py \
      --report-csv visual_gate_out/visual_gate_report.csv \
      --images-dir _dataset_vlm/imagens

    # Arquivo 100% autocontido (ótimo para gerar no Colab e baixar para o PC)
    python build_quarantine_reviewer.py \
      --report-csv visual_gate_out/visual_gate_report.csv \
      --images-dir _dataset_vlm/imagens \
      --embed-images
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import mimetypes
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

DEFAULT_RECOVERABLE_VERDICTS: Tuple[str, ...] = (
    "HIGH_INK_SOLID",
    "SCALE_OR_CAPTION",
    "HAS_OTHER_PARTS_OR_APPENDAGES",
    "CUT_OFF_BODY",
)


def _clean_str(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"nan", "none", "null"} else text


def _read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo CSV não encontrado: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _index_local_images(images_dir: Path) -> Dict[str, Path]:
    """Mapeia ``nome_lower -> Path`` recursivamente em ``images_dir``."""
    index: Dict[str, Path] = {}
    if not images_dir.is_dir():
        return index
    for p in sorted(images_dir.rglob("*.png")):
        if p.is_file():
            index.setdefault(p.name.lower(), p)
    return index


def _load_optional_metadata(meta_csv: Optional[Path]) -> Dict[str, Dict[str, str]]:
    """Enriquece espécie/ordem via ``peracarida_imagens_vlm.csv`` se existir."""
    candidates: List[Path] = []
    if meta_csv is not None:
        candidates.append(meta_csv)
    else:
        candidates.extend([
            Path("peracarida_imagens_vlm.csv"),
            Path("work/peracarida_imagens_vlm.csv"),
            Path("_dataset_vlm/imagens/peracarida_imagens_vlm.csv"),
        ])

    meta: Dict[str, Dict[str, str]] = {}
    for cand in candidates:
        if not cand.is_file():
            continue
        try:
            with cand.open("r", encoding="utf-8-sig", newline="") as fh:
                for row in csv.DictReader(fh):
                    fname = Path(_clean_str(row.get("image_file"))).name.lower()
                    if not fname:
                        continue
                    meta[fname] = {
                        "species_name": _clean_str(row.get("species_name")),
                        "order": _clean_str(row.get("order_corrected") or row.get("order")),
                        "label": _clean_str(row.get("label")),
                    }
            break
        except Exception:
            continue
    return meta


def _infer_species_from_filename(filename: str) -> str:
    """Fallback simples: extrai o slug de espécie do padrão ``sha_pNNN_Especie_label.png``."""
    stem = Path(filename).stem
    m = re.match(r"^[0-9a-fA-F]{6,12}_p\d+_(.+?)_(?:lateral_body|dorsal_body|carapace_lateral|carapace_dorsal|scale_bar)", stem)
    if m:
        return m.group(1).replace("_", " ").strip()
    return ""


def _resolve_image_src(path: Optional[Path], embed_images: bool) -> Tuple[str, bool]:
    if path is None or not path.is_file():
        return "", False
    if embed_images:
        mime, _ = mimetypes.guess_type(path.name)
        mime = mime or "image/png"
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{b64}", True
    return path.resolve().as_uri(), True


def build_items(
    report_rows: Sequence[Dict[str, str]],
    image_index: Dict[str, Path],
    metadata_map: Dict[str, Dict[str, str]],
    include_all: bool,
    embed_images: bool,
) -> Tuple[List[Dict[str, object]], int, int]:
    """Filtra registros rejeitados e prepara lista de cartões para o HTML."""
    recoverable: Set[str] = set(DEFAULT_RECOVERABLE_VERDICTS)
    items: List[Dict[str, object]] = []
    seen: Set[str] = set()
    found_local = 0
    missing_local = 0

    for row in report_rows:
        status = _clean_str(row.get("final_status")).upper()
        verdict = _clean_str(row.get("final_verdict")).upper() or "UNKNOWN"
        if status != "REJECT":
            continue
        if not include_all and verdict not in recoverable:
            continue

        fname = Path(_clean_str(row.get("image_file"))).name
        if not fname or fname.lower() in seen:
            continue
        seen.add(fname.lower())

        local_path = image_index.get(fname.lower())
        img_src, exists = _resolve_image_src(local_path, embed_images=embed_images)
        if exists:
            found_local += 1
        else:
            missing_local += 1

        meta = metadata_map.get(fname.lower(), {})
        species = (
            _clean_str(row.get("species_name"))
            or meta.get("species_name", "")
            or _infer_species_from_filename(fname)
        )
        order = (
            _clean_str(row.get("order_corrected") or row.get("order"))
            or meta.get("order", "")
        )
        if not order and local_path is not None:
            parent_name = local_path.parent.name
            if parent_name in {"Amphipoda", "Cumacea", "Isopoda", "Mysida", "Tanaidacea"}:
                order = parent_name

        items.append({
            "filename": fname,
            "verdict": verdict,
            "reason": _clean_str(row.get("phase_b_reason")) or _clean_str(row.get("phase_a_flags")),
            "phase_a_flags": _clean_str(row.get("phase_a_flags")),
            "width_px": _clean_str(row.get("width_px")),
            "height_px": _clean_str(row.get("height_px")),
            "ink_pct": _clean_str(row.get("ink_pct")),
            "species": species,
            "order": order,
            "img_src": img_src,
            "img_found": exists,
        })

    items.sort(key=lambda it: (str(it["verdict"]), str(it["order"]), str(it["filename"]).lower()))
    return items, found_local, missing_local


def render_html(
    items: Sequence[Dict[str, object]],
    report_csv: Path,
    images_dir: Path,
    include_all: bool,
    embed_images: bool,
) -> str:
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    verdict_counts = Counter(str(it["verdict"]) for it in items)
    ordered_verdicts = [v for v in DEFAULT_RECOVERABLE_VERDICTS if v in verdict_counts]
    for v in sorted(verdict_counts.keys()):
        if v not in ordered_verdicts:
            ordered_verdicts.append(v)

    # Evita quebrar </script> caso algum texto contenha a sequência literal
    items_json = json.dumps(list(items), ensure_ascii=False).replace("</", "<\\/")
    verdicts_json = json.dumps(
        [{"name": v, "count": verdict_counts[v]} for v in ordered_verdicts],
        ensure_ascii=False,
    )
    mode_label = (
        "Todos os REJECT (--include-all)"
        if include_all
        else "Vereditos recuperáveis (HIGH_INK_SOLID, SCALE_OR_CAPTION, HAS_OTHER_PARTS_OR_APPENDAGES, CUT_OFF_BODY)"
    )
    src_mode = "Base64 embutido" if embed_images else f"Caminho local ({images_dir})"

    return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Revisão Visual da Quarentena — Peracarida VLM</title>
  <style>
    :root {{
      --bg: #f4f6f9;
      --surface: #ffffff;
      --text: #1f2937;
      --muted: #6b7280;
      --border: #d1d5db;
      --ok: #16a34a;
      --ok-bg: #dcfce7;
      --bad: #dc2626;
      --bad-bg: #fee2e2;
      --accent: #2563eb;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
    }}
    header {{
      position: sticky;
      top: 0;
      z-index: 20;
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      padding: 12px 18px;
      box-shadow: 0 2px 6px rgba(0,0,0,0.05);
    }}
    .top-row {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }}
    h1 {{ margin: 0; font-size: 1.15rem; }}
    .meta {{ font-size: 0.8rem; color: var(--muted); margin-top: 2px; }}
    .stats {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
      font-weight: 600;
      font-size: 0.9rem;
    }}
    .pill-ok {{ background: var(--ok-bg); color: #166534; padding: 5px 10px; border-radius: 999px; }}
    .pill-bad {{ background: var(--bad-bg); color: #991b1b; padding: 5px 10px; border-radius: 999px; }}
    .actions {{ display: flex; gap: 8px; flex-wrap: wrap; }}
    button {{
      cursor: pointer;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text);
      border-radius: 8px;
      padding: 7px 12px;
      font-size: 0.84rem;
      font-weight: 600;
      transition: transform 0.05s ease, background 0.15s ease, border-color 0.15s ease;
    }}
    button:active {{ transform: scale(0.98); }}
    .btn-export {{ background: var(--accent); border-color: var(--accent); color: #fff; }}
    .btn-export:hover {{ background: #1d4ed8; }}
    .btn-clear:hover {{ background: #f3f4f6; }}
    .filters {{
      margin-top: 10px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
    }}
    .chip {{
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
      border: 1px solid var(--border);
      background: #f9fafb;
      color: var(--text);
    }}
    .chip.active {{ background: #111827; border-color: #111827; color: #fff; }}
    input[type="search"] {{
      padding: 5px 10px;
      border: 1px solid var(--border);
      border-radius: 8px;
      font-size: 0.82rem;
      min-width: 220px;
      margin-left: auto;
    }}
    main {{
      padding: 16px 18px 40px;
      max-width: 1600px;
      margin: 0 auto;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(290px, 1fr));
      gap: 14px;
    }}
    .card {{
      background: var(--surface);
      border: 3px solid var(--bad);
      border-radius: 12px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
      box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    }}
    .card.rescued {{ border-color: var(--ok); }}
    .thumb-wrap {{
      background: #f9fafb;
      height: 220px;
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
      border-bottom: 1px solid #e5e7eb;
      cursor: zoom-in;
      padding: 6px;
    }}
    .thumb-wrap img {{
      max-width: 100%;
      max-height: 100%;
      object-fit: contain;
    }}
    .no-img {{
      color: var(--muted);
      font-size: 0.8rem;
      text-align: center;
      padding: 12px;
    }}
    .body {{
      padding: 10px 12px;
      display: flex;
      flex-direction: column;
      gap: 6px;
      flex: 1;
    }}
    .badge {{
      display: inline-block;
      align-self: flex-start;
      background: #eef2ff;
      color: #3730a3;
      font-size: 0.72rem;
      font-weight: 700;
      padding: 2px 8px;
      border-radius: 999px;
    }}
    .sp {{ font-size: 0.86rem; font-weight: 600; }}
    .fname {{
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.71rem;
      color: var(--muted);
      word-break: break-all;
    }}
    .reason {{ font-size: 0.75rem; color: #4b5563; }}
    .btn-row {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 6px;
      margin-top: auto;
      padding-top: 8px;
    }}
    .btn-ok.selected {{ background: var(--ok); border-color: var(--ok); color: #fff; }}
    .btn-bad.selected {{ background: var(--bad); border-color: var(--bad); color: #fff; }}
    .empty {{
      text-align: center;
      color: var(--muted);
      padding: 40px;
      font-size: 0.95rem;
    }}
    .modal {{
      display: none;
      position: fixed;
      inset: 0;
      background: rgba(0,0,0,0.82);
      z-index: 50;
      align-items: center;
      justify-content: center;
      padding: 20px;
    }}
    .modal.open {{ display: flex; }}
    .modal img {{
      max-width: 95vw;
      max-height: 90vh;
      background: #fff;
      border-radius: 8px;
      padding: 8px;
    }}
  </style>
</head>
<body>
  <header>
    <div class="top-row">
      <div>
        <h1>Revisão Visual da Quarentena — Peracarida VLM</h1>
        <div class="meta">
          Gerado em {generated_at} · Fonte: <code>{report_csv.name}</code> · Imagens: {src_mode} · Filtro: {mode_label}
        </div>
      </div>
      <div class="stats">
        <span class="pill-ok" id="statRescued">Resgatadas: 0</span>
        <span class="pill-bad" id="statQuarantined">Em quarentena: {len(items)}</span>
      </div>
      <div class="actions">
        <button class="btn-export" id="btnExport">Exportar rescue_list.json</button>
        <button class="btn-clear" id="btnClear">Limpar seleção</button>
      </div>
    </div>
    <div class="filters" id="filterBar">
      <button class="chip active" data-verdict="ALL">Todos ({len(items)})</button>
      <button class="chip" data-status="RESCUED">Só resgatadas</button>
      <button class="chip" data-status="QUARANTINED">Só quarentena</button>
      <input type="search" id="searchBox" placeholder="Buscar por arquivo, espécie ou ordem..." />
    </div>
  </header>

  <main>
    <div class="grid" id="cardGrid"></div>
    <div class="empty" id="emptyState" style="display:none;">Nenhum recorte corresponde ao filtro atual.</div>
  </main>

  <div class="modal" id="zoomModal" title="Clique para fechar">
    <img id="zoomImg" src="" alt="Preview ampliado" />
  </div>

  <script>
    const ITEMS = {items_json};
    const VERDICTS = {verdicts_json};
    const STORAGE_KEY = "peracarida_quarantine_rescue_v1";

    let rescuedSet = new Set();
    try {{
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
      if (Array.isArray(saved)) rescuedSet = new Set(saved);
    }} catch (_) {{}}

    let activeVerdict = "ALL";
    let activeStatus = "ALL";
    let searchQuery = "";

    const grid = document.getElementById("cardGrid");
    const emptyState = document.getElementById("emptyState");
    const filterBar = document.getElementById("filterBar");
    const searchBox = document.getElementById("searchBox");
    const statRescued = document.getElementById("statRescued");
    const statQuarantined = document.getElementById("statQuarantined");
    const zoomModal = document.getElementById("zoomModal");
    const zoomImg = document.getElementById("zoomImg");

    function persist() {{
      localStorage.setItem(STORAGE_KEY, JSON.stringify(Array.from(rescuedSet).sort()));
    }}

    function updateCounters() {{
      const rescuedCount = ITEMS.reduce((acc, it) => acc + (rescuedSet.has(it.filename) ? 1 : 0), 0);
      const qCount = ITEMS.length - rescuedCount;
      statRescued.textContent = `Resgatadas: ${{rescuedCount}}`;
      statQuarantined.textContent = `Em quarentena: ${{qCount}}`;
    }}

    function buildVerdictChips() {{
      const searchEl = document.getElementById("searchBox");
      for (const v of VERDICTS) {{
        const btn = document.createElement("button");
        btn.className = "chip";
        btn.dataset.verdict = v.name;
        btn.textContent = `${{v.name}} (${{v.count}})`;
        filterBar.insertBefore(btn, searchEl);
      }}
      filterBar.addEventListener("click", (ev) => {{
        const btn = ev.target.closest("button.chip");
        if (!btn) return;
        if (btn.dataset.verdict) {{
          activeVerdict = btn.dataset.verdict;
          filterBar.querySelectorAll("button[data-verdict]").forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
        }} else if (btn.dataset.status) {{
          activeStatus = activeStatus === btn.dataset.status ? "ALL" : btn.dataset.status;
          filterBar.querySelectorAll("button[data-status]").forEach((b) => {{
            b.classList.toggle("active", b.dataset.status === activeStatus);
          }});
        }}
        render();
      }});
    }}

    function escapeHtml(s) {{
      return String(s || "").replace(/[&<>"']/g, (c) => (
        {{ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }}[c]
      ));
    }}

    function setState(filename, rescue) {{
      if (rescue) rescuedSet.add(filename);
      else rescuedSet.delete(filename);
      persist();
      updateCounters();
      render();
    }}

    function render() {{
      const q = searchQuery.trim().toLowerCase();
      const filtered = ITEMS.filter((it) => {{
        if (activeVerdict !== "ALL" && it.verdict !== activeVerdict) return false;
        const isRescued = rescuedSet.has(it.filename);
        if (activeStatus === "RESCUED" && !isRescued) return false;
        if (activeStatus === "QUARANTINED" && isRescued) return false;
        if (q) {{
          const hay = `${{it.filename}} ${{it.species}} ${{it.order}} ${{it.verdict}} ${{it.reason}}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }}
        return true;
      }});

      grid.innerHTML = "";
      emptyState.style.display = filtered.length ? "none" : "block";

      for (const it of filtered) {{
        const isRescued = rescuedSet.has(it.filename);
        const card = document.createElement("article");
        card.className = "card" + (isRescued ? " rescued" : "");

        const dims = (it.width_px && it.height_px) ? `${{it.width_px}}×${{it.height_px}} px` : "";
        const ink = it.ink_pct ? ` · tinta: ${{it.ink_pct}}%` : "";
        const metaLine = [it.order, it.species].filter(Boolean).join(" — ") || "Espécie não informada";
        const thumbHtml = it.img_found
          ? `<img loading="lazy" src="${{escapeHtml(it.img_src)}}" alt="${{escapeHtml(it.filename)}}" />`
          : `<div class="no-img">PNG não encontrado localmente.<br/><code>${{escapeHtml(it.filename)}}</code></div>`;

        card.innerHTML = `
          <div class="thumb-wrap">${{thumbHtml}}</div>
          <div class="body">
            <span class="badge">${{escapeHtml(it.verdict)}}</span>
            <div class="sp">${{escapeHtml(metaLine)}}</div>
            <div class="fname">${{escapeHtml(it.filename)}}</div>
            <div class="reason">${{escapeHtml(it.reason || "Sem detalhe adicional")}} ${{dims ? "· " + dims : ""}}${{ink}}</div>
            <div class="btn-row">
              <button type="button" class="btn-ok ${{isRescued ? "selected" : ""}}">Resgatar (OK)</button>
              <button type="button" class="btn-bad ${{!isRescued ? "selected" : ""}}">Manter em Quarentena</button>
            </div>
          </div>
        `;

        const thumb = card.querySelector(".thumb-wrap");
        if (it.img_found) {{
          thumb.addEventListener("click", () => {{
            zoomImg.src = it.img_src;
            zoomModal.classList.add("open");
          }});
        }}
        card.querySelector(".btn-ok").addEventListener("click", () => setState(it.filename, true));
        card.querySelector(".btn-bad").addEventListener("click", () => setState(it.filename, false));
        grid.appendChild(card);
      }}
    }}

    searchBox.addEventListener("input", () => {{
      searchQuery = searchBox.value || "";
      render();
    }});

    zoomModal.addEventListener("click", () => zoomModal.classList.remove("open"));
    document.addEventListener("keydown", (ev) => {{
      if (ev.key === "Escape") zoomModal.classList.remove("open");
    }});

    document.getElementById("btnClear").addEventListener("click", () => {{
      if (!confirm("Limpar todas as marcações de resgate salvas no navegador?")) return;
      rescuedSet.clear();
      persist();
      updateCounters();
      render();
    }});

    document.getElementById("btnExport").addEventListener("click", () => {{
      const payload = {{
        rescued_filenames: ITEMS.filter((it) => rescuedSet.has(it.filename)).map((it) => it.filename).sort(),
        updated_at: new Date().toISOString(),
      }};
      const blob = new Blob([JSON.stringify(payload, null, 2)], {{ type: "application/json" }});
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "rescue_list.json";
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    }});

    buildVerdictChips();
    updateCounters();
    render();
  </script>
</body>
</html>
"""


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gera review_quarantine.html (estático, 0 chamadas Gemini) para revisar PNGs barrados e exportar rescue_list.json."
    )
    parser.add_argument(
        "--report-csv",
        type=Path,
        default=Path("visual_gate_out/visual_gate_report.csv"),
        help="Caminho do visual_gate_report.csv (padrão: visual_gate_out/visual_gate_report.csv).",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path("work/imgs"),
        help="Pasta local com os PNGs (ex.: work/imgs ou _dataset_vlm/imagens baixada do Drive).",
    )
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        default=None,
        help="Opcional: peracarida_imagens_vlm.csv para exibir ordem/espécie nos cartões.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("review_quarantine.html"),
        help="Arquivo HTML de saída (padrão: review_quarantine.html).",
    )
    parser.add_argument(
        "--include-all",
        action="store_true",
        help="Inclui todos os vereditos REJECT (inclusive NON_WHOLE_BODY_LABEL).",
    )
    parser.add_argument(
        "--embed-images",
        action="store_true",
        help="Embute os PNGs em Base64 dentro do HTML (100% portável, ideal para gerar no Colab e baixar).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    rows = _read_csv(args.report_csv)
    image_index = _index_local_images(args.images_dir)
    metadata_map = _load_optional_metadata(args.metadata_csv)
    items, found_local, missing_local = build_items(
        report_rows=rows,
        image_index=image_index,
        metadata_map=metadata_map,
        include_all=bool(args.include_all),
        embed_images=bool(args.embed_images),
    )

    html_doc = render_html(
        items=items,
        report_csv=args.report_csv,
        images_dir=args.images_dir,
        include_all=bool(args.include_all),
        embed_images=bool(args.embed_images),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html_doc, encoding="utf-8")

    by_verdict = Counter(str(it["verdict"]) for it in items)
    print("=" * 68)
    print("REVISOR HTML DA QUARENTENA GERADO (0 CHAMADAS GEMINI)")
    print("=" * 68)
    print(f"Arquivo:          {args.output.resolve()}")
    print(f"Cartões exibidos: {len(items)} (locais encontrados: {found_local} | ausentes: {missing_local})")
    print(f"Vereditos:        {dict(by_verdict)}")
    if missing_local > 0 and not image_index:
        print(f"Aviso: pasta de imagens vazia/inexistente: {args.images_dir}")
    print("Abra o arquivo direto no navegador para revisar e exportar rescue_list.json.")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
