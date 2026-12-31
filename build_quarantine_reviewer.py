#!/usr/bin/env python3
"""Gera uma interface HTML estática local para revisão visual da quarentena.

Lê ``visual_gate_out/visual_gate_report.csv`` (sem dependências externas e com
0 chamadas à API do Gemini), filtra por padrão os vereditos recuperáveis mais
promissores e exibe lado a lado **Original vs. Limpa (OpenCV)** (quando
``--cleaned-dir`` existir).

Vereditos recuperáveis incluídos por padrão:
- ``HIGH_INK_SOLID``
- ``SCALE_OR_CAPTION``
- ``HAS_OTHER_PARTS_OR_APPENDAGES``
- ``CUT_OFF_BODY``

Use ``--include-all`` para exibir todos os registros com ``final_status=REJECT``
(incluindo ``NON_WHOLE_BODY_LABEL``).

Opções de 1 clique por cartão (salvas automaticamente no ``localStorage``):
- **Usar Limpa** (verde)
- **Usar Original** (azul — útil se o OpenCV cortou cerda ou mexeu em foto SEM)
- **Manter em Quarentena** (vermelho/padrão)

O botão **Exportar ``rescue_list.json``** salva:
``{"rescued_filenames": [...], "source_choice": {"arquivo.png": "cleaned"|"original"}, "updated_at": "..."}``
totalmente retrocompatível com ``publish_to_hf.py``.

Exemplos de uso:
    # Local (Original vs. Limpa)
    python build_quarantine_reviewer.py \
      --report-csv visual_gate_out/visual_gate_report.csv \
      --images-dir _dataset_vlm/imagens \
      --cleaned-dir visual_gate_out/cleaned_quarantine

    # Arquivo 100% autocontido (ótimo para abrir no tablet/Android)
    python build_quarantine_reviewer.py \
      --report-csv visual_gate_out/visual_gate_report.csv \
      --images-dir _dataset_vlm/imagens \
      --cleaned-dir visual_gate_out/cleaned_quarantine \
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


def _index_local_images(images_dir: Optional[Path]) -> Dict[str, Path]:
    """Mapeia ``nome_lower -> Path`` recursivamente em ``images_dir``."""
    index: Dict[str, Path] = {}
    if images_dir is None or not images_dir.is_dir():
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


def _load_cleaning_report(cleaned_dir: Optional[Path]) -> Dict[str, Dict[str, str]]:
    if cleaned_dir is None:
        return {}
    rep = cleaned_dir / "cleaning_report.csv"
    if not rep.is_file():
        return {}
    out: Dict[str, Dict[str, str]] = {}
    try:
        with rep.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                fname = Path(_clean_str(row.get("image_file"))).name.lower()
                if fname:
                    out[fname] = {
                        "mode": _clean_str(row.get("mode")),
                        "removed_components": _clean_str(row.get("removed_components")),
                        "removed_area_pct": _clean_str(row.get("removed_area_pct")),
                    }
    except Exception:
        return {}
    return out


def _infer_species_from_filename(filename: str) -> str:
    stem = Path(filename).stem
    m = re.match(
        r"^[0-9a-fA-F]{6,12}_p\d+_(.+?)_(?:lateral_body|dorsal_body|carapace_lateral|carapace_dorsal|scale_bar)",
        stem,
    )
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
    cleaned_index: Dict[str, Path],
    cleaning_meta: Dict[str, Dict[str, str]],
    metadata_map: Dict[str, Dict[str, str]],
    include_all: bool,
    embed_images: bool,
    raw_recrop_index: Optional[Dict[str, Path]] = None,
    locked_index: Optional[Dict[str, Path]] = None,
) -> Tuple[List[Dict[str, object]], int, int, int, int, int]:
    """Filtra registros rejeitados e prepara lista de cartões lado a lado."""
    recoverable: Set[str] = set(DEFAULT_RECOVERABLE_VERDICTS)
    items: List[Dict[str, object]] = []
    seen: Set[str] = set()
    found_orig = 0
    found_clean = 0
    found_raw_recrop = 0
    found_locked = 0
    missing_orig = 0
    r_index = raw_recrop_index or {}
    l_index = locked_index or {}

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

        orig_path = image_index.get(fname.lower())
        orig_src, orig_exists = _resolve_image_src(orig_path, embed_images=embed_images)
        if orig_exists:
            found_orig += 1
        else:
            missing_orig += 1

        locked_path = l_index.get(fname.lower())
        is_locked_hf = False
        if locked_path is not None and locked_path.is_file():
            clean_src, clean_exists = _resolve_image_src(locked_path, embed_images=embed_images)
            is_locked_hf = clean_exists
            if is_locked_hf:
                found_locked += 1
            if clean_exists:
                found_clean += 1
        else:
            clean_path = cleaned_index.get(fname.lower())
            clean_src, clean_exists = _resolve_image_src(clean_path, embed_images=embed_images)
            if clean_exists:
                found_clean += 1

        raw_recrop_src = ""
        raw_recrop_exists = False
        if verdict == "CUT_OFF_BODY":
            rr_path = r_index.get(fname.lower())
            raw_recrop_src, raw_recrop_exists = _resolve_image_src(rr_path, embed_images=embed_images)
            if raw_recrop_exists:
                found_raw_recrop += 1

        meta = metadata_map.get(fname.lower(), {})
        c_meta = cleaning_meta.get(fname.lower(), {})
        species = (
            _clean_str(row.get("species_name"))
            or meta.get("species_name", "")
            or _infer_species_from_filename(fname)
        )
        order = (
            _clean_str(row.get("order_corrected") or row.get("order"))
            or meta.get("order", "")
        )
        if not order and orig_path is not None:
            parent_name = orig_path.parent.name
            if parent_name in {"Amphipoda", "Cumacea", "Isopoda", "Mysida", "Tanaidacea"}:
                order = parent_name

        items.append({
            "filename": fname,
            "verdict": verdict,
            "reason": _clean_str(row.get("phase_b_reason")) or _clean_str(row.get("phase_a_flags")),
            "width_px": _clean_str(row.get("width_px")),
            "height_px": _clean_str(row.get("height_px")),
            "ink_pct": _clean_str(row.get("ink_pct")),
            "species": species,
            "order": order,
            "orig_src": orig_src,
            "orig_found": orig_exists,
            "clean_src": clean_src,
            "clean_found": clean_exists,
            "is_locked_hf": is_locked_hf,
            "raw_recrop_src": raw_recrop_src,
            "raw_recrop_found": raw_recrop_exists,
            "clean_mode": c_meta.get("mode", ""),
            "removed_components": c_meta.get("removed_components", ""),
        })

    items.sort(key=lambda it: (str(it["verdict"]), str(it["order"]), str(it["filename"]).lower()))
    return items, found_orig, found_clean, found_raw_recrop, found_locked, missing_orig


def _load_initial_choices(rescue_list_path: Optional[Path]) -> Dict[str, str]:
    """Pré-carrega escolhas de ``rescue_list.json`` (se existir) sem sobrescrever localStorage."""
    candidates: List[Path] = []
    if rescue_list_path is not None:
        candidates.append(rescue_list_path)
    else:
        candidates.extend([Path("visual_gate_out/rescue_list.json"), Path("rescue_list.json")])

    for cand in candidates:
        if not cand.is_file():
            continue
        try:
            data = json.loads(cand.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
            choices: Dict[str, str] = {}
            src_map = data.get("source_choice") if isinstance(data.get("source_choice"), dict) else {}
            for fn in data.get("rescued_filenames", []):
                name = Path(str(fn).strip()).name
                if name:
                    ch = str(src_map.get(name) or src_map.get(fn) or "cleaned").strip().lower()
                    if ch not in {"cleaned", "original", "recropped_raw"}:
                        ch = "cleaned"
                    choices[name] = ch
            for fn in data.get("rejected_filenames", []):
                name = Path(str(fn).strip()).name
                if name:
                    choices[name] = "rejected"
            return choices
        except Exception:
            continue
    return {}


def render_html(
    items: Sequence[Dict[str, object]],
    report_csv: Path,
    images_dir: Path,
    cleaned_dir: Optional[Path],
    include_all: bool,
    embed_images: bool,
    initial_choices: Optional[Dict[str, str]] = None,
) -> str:
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    verdict_counts = Counter(str(it["verdict"]) for it in items)
    ordered_verdicts = [v for v in DEFAULT_RECOVERABLE_VERDICTS if v in verdict_counts]
    for v in sorted(verdict_counts.keys()):
        if v not in ordered_verdicts:
            ordered_verdicts.append(v)

    items_json = json.dumps(list(items), ensure_ascii=False).replace("</", "<\\/")
    verdicts_json = json.dumps(
        [{"name": v, "count": verdict_counts[v]} for v in ordered_verdicts],
        ensure_ascii=False,
    )
    initial_choices_json = json.dumps(initial_choices or {}, ensure_ascii=False).replace("</", "<\\/")
    mode_label = (
        "Todos os REJECT (--include-all)"
        if include_all
        else "Vereditos recuperáveis"
    )
    src_mode = "Base64 embutido" if embed_images else f"Local ({images_dir})"
    clean_label = str(cleaned_dir) if cleaned_dir else "não informado"

    return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Revisão Visual (Original vs. Limpa) — Peracarida VLM</title>
  <style>
    :root {{
      --bg: #f4f6f9;
      --surface: #ffffff;
      --text: #1f2937;
      --muted: #6b7280;
      --border: #d1d5db;
      --clean: #16a34a;
      --clean-bg: #dcfce7;
      --orig: #2563eb;
      --orig-bg: #dbeafe;
      --bad: #dc2626;
      --bad-bg: #fee2e2;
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
      padding: 12px 16px;
      box-shadow: 0 2px 6px rgba(0,0,0,0.05);
    }}
    .top-row {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
    }}
    h1 {{ margin: 0; font-size: 1.1rem; }}
    .meta {{ font-size: 0.78rem; color: var(--muted); margin-top: 2px; }}
    .stats {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      font-weight: 600;
      font-size: 0.84rem;
    }}
    .pill-clean {{ background: var(--clean-bg); color: #166534; padding: 4px 10px; border-radius: 999px; }}
    .pill-orig {{ background: var(--orig-bg); color: #1e40af; padding: 4px 10px; border-radius: 999px; }}
    .pill-bad {{ background: var(--bad-bg); color: #991b1b; padding: 4px 10px; border-radius: 999px; }}
    .actions {{ display: flex; gap: 8px; flex-wrap: wrap; }}
    button {{
      cursor: pointer;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text);
      border-radius: 8px;
      padding: 6px 10px;
      font-size: 0.8rem;
      font-weight: 600;
      transition: transform 0.05s ease, background 0.15s ease, border-color 0.15s ease;
    }}
    button:active {{ transform: scale(0.98); }}
    .btn-export {{ background: #111827; border-color: #111827; color: #fff; }}
    .btn-clear:hover {{ background: #f3f4f6; }}
    .filters {{
      margin-top: 9px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
    }}
    .chip {{
      padding: 4px 9px;
      border-radius: 999px;
      font-size: 0.76rem;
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
      font-size: 0.8rem;
      min-width: 210px;
      margin-left: auto;
    }}
    main {{
      padding: 14px 16px 40px;
      max-width: 1700px;
      margin: 0 auto;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(430px, 1fr));
      gap: 14px;
    }}
    @media (max-width: 520px) {{
      .grid {{ grid-template-columns: 1fr; }}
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
    .card.choice-cleaned {{ border-color: var(--clean); }}
    .card.choice-original {{ border-color: var(--orig); }}
    .compare {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 1px;
      background: #e5e7eb;
      border-bottom: 1px solid #e5e7eb;
    }}
    .pane {{
      background: #f9fafb;
      display: flex;
      flex-direction: column;
    }}
    .pane-label {{
      font-size: 0.7rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.03em;
      color: var(--muted);
      padding: 4px 8px;
      background: #f3f4f6;
      border-bottom: 1px solid #e5e7eb;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }}
    .thumb-wrap {{
      height: 210px;
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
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
      font-size: 0.76rem;
      text-align: center;
      padding: 10px;
    }}
    .body {{
      padding: 10px 12px;
      display: flex;
      flex-direction: column;
      gap: 5px;
      flex: 1;
    }}
    .badge-row {{ display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }}
    .badge {{
      display: inline-block;
      background: #eef2ff;
      color: #3730a3;
      font-size: 0.71rem;
      font-weight: 700;
      padding: 2px 8px;
      border-radius: 999px;
    }}
    .badge-sem {{ background: #fef3c7; color: #92400e; }}
    .sp {{ font-size: 0.85rem; font-weight: 600; }}
    .fname {{
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.7rem;
      color: var(--muted);
      word-break: break-all;
    }}
    .reason {{ font-size: 0.74rem; color: #4b5563; }}
    .btn-row {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 6px;
      margin-top: auto;
      padding-top: 8px;
    }}
    .btn-clean.selected {{ background: var(--clean); border-color: var(--clean); color: #fff; }}
    .btn-orig.selected {{ background: var(--orig); border-color: var(--orig); color: #fff; }}
    .btn-bad.selected {{ background: var(--bad); border-color: var(--bad); color: #fff; }}
    .btn-reject {{ background: #f3f4f6; border-color: #4b5563; color: #111827; }}
    .btn-reject.selected {{ background: #111827; border-color: #111827; color: #fff; }}
    .btn-edit {{
      grid-column: 1 / -1;
      background: #fefce8;
      border-color: #ca8a04;
      color: #854d0e;
    }}
    .btn-edit:hover {{ background: #fef08a; }}
    .card.choice-rejected {{ border-color: #374151; opacity: 0.72; }}
    .card.locked-hf {{ border-color: #0f766e; }}
    .badge-locked {{ background: #0f766e; color: #ffffff; }}
    .locked-note {{
      grid-column: 1 / -1;
      font-size: 0.74rem;
      font-weight: 700;
      color: #0f766e;
      background: #ccfbf1;
      border: 1px solid #5eead4;
      padding: 6px 8px;
      border-radius: 8px;
      text-align: center;
    }}
    .pill-reject {{ background: #1f2937; color: #f9fafb; padding: 4px 10px; border-radius: 999px; }}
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
      background: rgba(0,0,0,0.84);
      z-index: 50;
      align-items: center;
      justify-content: center;
      padding: 18px;
      flex-direction: column;
      gap: 8px;
    }}
    .modal.open {{ display: flex; }}
    .modal-caption {{ color: #fff; font-size: 0.85rem; font-weight: 600; }}
    .modal img {{
      max-width: 95vw;
      max-height: 85vh;
      background: #fff;
      border-radius: 8px;
      padding: 6px;
    }}
    .editor-box {{
      background: #ffffff;
      color: var(--text);
      border-radius: 12px;
      max-width: 96vw;
      max-height: 94vh;
      display: flex;
      flex-direction: column;
      overflow: hidden;
      box-shadow: 0 20px 50px rgba(0,0,0,0.35);
    }}
    .editor-toolbar {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      padding: 10px 14px;
      background: #f3f4f6;
      border-bottom: 1px solid var(--border);
      font-size: 0.8rem;
    }}
    .editor-toolbar .active-tool {{
      background: #111827;
      border-color: #111827;
      color: #fff;
    }}
    .editor-swatch {{
      width: 24px;
      height: 24px;
      border-radius: 6px;
      border: 1px solid #9ca3af;
      display: inline-block;
      vertical-align: middle;
    }}
    .editor-canvas-wrap {{
      overflow: auto;
      padding: 12px;
      background: #e5e7eb;
      display: flex;
      justify-content: center;
      align-items: center;
      max-height: 76vh;
    }}
    #brushCanvas {{
      background: #fff;
      border: 1px solid #9ca3af;
      cursor: crosshair;
      touch-action: none;
      max-width: 90vw;
      height: auto;
    }}
  </style>
</head>
<body>
  <header>
    <div class="top-row">
      <div>
        <h1>Revisão Visual da Quarentena — Fila Pendente + Editor</h1>
        <div class="meta">
          Gerado em {generated_at} · Fonte: <code>{report_csv.name}</code> · Imagens: {src_mode} · Limpas: <code>{clean_label}</code> · Padrão: apenas pendentes
        </div>
      </div>
      <div class="stats">
        <span class="pill-clean" id="statClean">Usar Limpa: 0</span>
        <span class="pill-orig" id="statOrig">Usar Original/Bruta: 0</span>
        <span class="pill-bad" id="statQuarantined">Pendentes: {len(items)}</span>
        <span class="pill-reject" id="statRejected">Descartados: 0</span>
      </div>
      <div class="actions">
        <button class="btn-export" id="btnExport">Exportar rescue_list.json</button>
        <button class="btn-clear" id="btnClear">Limpar seleção</button>
      </div>
    </div>
    <div class="filters" id="filterBar">
      <button class="chip active" data-verdict="ALL">Todos vereditos ({len(items)})</button>
      <button class="chip active" data-toggle="approved" id="toggleApproved" style="display:none;"></button>
      <button class="chip" data-status="approved">Mostrar aprovadas</button>
      <button class="chip" data-status="rejected">Mostrar descartados</button>
      <input type="search" id="searchBox" placeholder="Buscar por arquivo, espécie ou ordem..." />
    </div>
  </header>

  <main>
    <div class="grid" id="cardGrid"></div>
    <div class="empty" id="emptyState" style="display:none;">Nenhum recorte pendente corresponde ao filtro atual.</div>
  </main>

  <div class="modal" id="zoomModal" title="Clique para fechar">
    <div class="modal-caption" id="zoomCaption"></div>
    <img id="zoomImg" src="" alt="Preview ampliado" />
  </div>

  <div class="modal" id="brushModal">
    <div class="editor-box">
      <div class="editor-toolbar">
        <strong id="editorTitle">Editar (Pincel)</strong>
        <button type="button" id="toolBrush" class="active-tool">Pincel</button>
        <button type="button" id="toolEyedrop">Conta-gotas</button>
        <span class="editor-swatch" id="colorSwatch" style="background:#ffffff" title="Cor ativa"></span>
        <label>Tamanho: <input type="range" id="brushSize" min="2" max="60" value="14" /> <span id="brushSizeVal">14px</span></label>
        <button type="button" id="btnUndo">Desfazer (Ctrl+Z)</button>
        <button type="button" id="btnSaveEdit" class="btn-export">Salvar PNG editado</button>
        <button type="button" id="btnCloseEdit">Fechar</button>
      </div>
      <div class="editor-canvas-wrap">
        <canvas id="brushCanvas"></canvas>
      </div>
    </div>
  </div>

  <script>
    const ITEMS = {items_json};
    const VERDICTS = {verdicts_json};
    const INITIAL_CHOICES = {initial_choices_json};
    const STORAGE_KEY = "peracarida_quarantine_rescue_v2";

    // Mapa filename -> "cleaned" | "original" | "recropped_raw" | "rejected" (ausente = quarentena)
    let choiceMap = {{}};
    if (INITIAL_CHOICES && typeof INITIAL_CHOICES === "object") {{
      choiceMap = {{ ...INITIAL_CHOICES }};
    }}
    try {{
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}");
      if (saved && typeof saved === "object" && !Array.isArray(saved)) {{
        // localStorage sempre tem prioridade sobre os defaults pré-carregados
        choiceMap = {{ ...choiceMap, ...saved }};
      }} else {{
        // Migração opcional de versão v1 (apenas lista)
        const v1 = JSON.parse(localStorage.getItem("peracarida_quarantine_rescue_v1") || "[]");
        if (Array.isArray(v1)) {{
          v1.forEach((fn) => {{ if (!(fn in choiceMap)) choiceMap[fn] = "original"; }});
        }}
      }}
    }} catch (_) {{}}

    const ITEM_MAP = new Map(ITEMS.map((it) => [it.filename, it]));
    for (const it of ITEMS) {{
      if (it.is_locked_hf) {{
        choiceMap[it.filename] = (INITIAL_CHOICES && INITIAL_CHOICES[it.filename]) || "cleaned";
      }}
    }}

    let activeVerdict = "ALL";
    let activeStatus = "ALL";
    let searchQuery = "";

    const grid = document.getElementById("cardGrid");
    const emptyState = document.getElementById("emptyState");
    const filterBar = document.getElementById("filterBar");
    const searchBox = document.getElementById("searchBox");
    const statClean = document.getElementById("statClean");
    const statOrig = document.getElementById("statOrig");
    const statQuarantined = document.getElementById("statQuarantined");
    const statRejected = document.getElementById("statRejected");
    const zoomModal = document.getElementById("zoomModal");
    const zoomImg = document.getElementById("zoomImg");
    const zoomCaption = document.getElementById("zoomCaption");

    function persist() {{
      localStorage.setItem(STORAGE_KEY, JSON.stringify(choiceMap));
    }}

    function updateCounters() {{
      let cClean = 0, cOrig = 0, cQ = 0, cRej = 0;
      for (const it of ITEMS) {{
        const ch = choiceMap[it.filename];
        if (ch === "cleaned") cClean++;
        else if (ch === "original" || ch === "recropped_raw") cOrig++;
        else if (ch === "rejected") cRej++;
        else cQ++;
      }}
      statClean.textContent = `Usar Limpa: ${{cClean}}`;
      statOrig.textContent = `Usar Original/Bruta: ${{cOrig}}`;
      statQuarantined.textContent = `Pendentes: ${{cQ}}`;
      statRejected.textContent = `Descartados: ${{cRej}}`;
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

    function setChoice(filename, choice) {{
      const item = ITEM_MAP.get(filename);
      if (item && item.is_locked_hf) return;
      if (choice === "quarantined") delete choiceMap[filename];
      else choiceMap[filename] = choice;
      persist();
      updateCounters();
      render();
    }}

    // Estado do editor de pincel (HTML5 canvas)
    const brushModal = document.getElementById("brushModal");
    const brushCanvas = document.getElementById("brushCanvas");
    const brushCtx = brushCanvas.getContext("2d", {{ willReadFrequently: true }});
    const editorTitle = document.getElementById("editorTitle");
    const toolBrush = document.getElementById("toolBrush");
    const toolEyedrop = document.getElementById("toolEyedrop");
    const colorSwatch = document.getElementById("colorSwatch");
    const brushSizeInput = document.getElementById("brushSize");
    const brushSizeVal = document.getElementById("brushSizeVal");
    let activeEditItem = null;
    let editorTool = "brush";
    let brushColor = "#ffffff";
    let isDrawing = false;
    let undoStack = [];
    const editedFilenames = new Set();

    function setEditorTool(t) {{
      editorTool = t;
      toolBrush.classList.toggle("active-tool", t === "brush");
      toolEyedrop.classList.toggle("active-tool", t === "eyedrop");
    }}

    function openBrushEditor(item) {{
      if (item && item.is_locked_hf) return;
      const src = item.clean_found ? item.clean_src : (item.raw_recrop_found ? item.raw_recrop_src : item.orig_src);
      if (!src) return;
      activeEditItem = item;
      editorTitle.textContent = `Editar: ${{item.filename}}`;
      undoStack = [];
      // Branco para line_drawing; conta-gotas sugerido para photo_or_sem
      if (item.clean_mode === "photo_or_sem" || item.clean_mode === "sem_preserved") {{
        brushColor = "#808080";
        setEditorTool("eyedrop");
      }} else {{
        brushColor = "#ffffff";
        setEditorTool("brush");
      }}
      colorSwatch.style.background = brushColor;

      const img = new Image();
      img.onload = () => {{
        brushCanvas.width = img.naturalWidth || img.width;
        brushCanvas.height = img.naturalHeight || img.height;
        brushCtx.clearRect(0, 0, brushCanvas.width, brushCanvas.height);
        brushCtx.drawImage(img, 0, 0);
        brushModal.classList.add("open");
      }};
      img.src = src;
    }}

    function canvasPos(ev) {{
      const rect = brushCanvas.getBoundingClientRect();
      return {{
        x: (ev.clientX - rect.left) * (brushCanvas.width / rect.width),
        y: (ev.clientY - rect.top) * (brushCanvas.height / rect.height),
      }};
    }}

    function pushUndo() {{
      try {{
        undoStack.push(brushCtx.getImageData(0, 0, brushCanvas.width, brushCanvas.height));
        if (undoStack.length > 25) undoStack.shift();
      }} catch (_) {{}}
    }}

    function performUndo() {{
      if (!undoStack.length) return;
      const snap = undoStack.pop();
      brushCtx.putImageData(snap, 0, 0);
    }}

    function paintAt(x, y) {{
      const r = Number(brushSizeInput.value) / 2;
      brushCtx.fillStyle = brushColor;
      brushCtx.beginPath();
      brushCtx.arc(x, y, r, 0, Math.PI * 2);
      brushCtx.fill();
    }}

    brushCanvas.addEventListener("pointerdown", (ev) => {{
      if (!activeEditItem) return;
      ev.preventDefault();
      const pos = canvasPos(ev);
      if (editorTool === "eyedrop") {{
        const px = brushCtx.getImageData(Math.floor(pos.x), Math.floor(pos.y), 1, 1).data;
        const hex = "#" + [px[0], px[1], px[2]].map((c) => c.toString(16).padStart(2, "0")).join("");
        brushColor = hex;
        colorSwatch.style.background = hex;
        setEditorTool("brush");
        return;
      }}
      pushUndo();
      isDrawing = true;
      paintAt(pos.x, pos.y);
      brushCanvas.setPointerCapture(ev.pointerId);
    }});

    brushCanvas.addEventListener("pointermove", (ev) => {{
      if (!isDrawing || editorTool !== "brush") return;
      ev.preventDefault();
      const pos = canvasPos(ev);
      paintAt(pos.x, pos.y);
    }});

    brushCanvas.addEventListener("pointerup", () => {{ isDrawing = false; }});
    brushCanvas.addEventListener("pointercancel", () => {{ isDrawing = false; }});

    toolBrush.addEventListener("click", () => setEditorTool("brush"));
    toolEyedrop.addEventListener("click", () => setEditorTool("eyedrop"));
    brushSizeInput.addEventListener("input", () => {{ brushSizeVal.textContent = `${{brushSizeInput.value}}px`; }});
    document.getElementById("btnUndo").addEventListener("click", performUndo);
    document.getElementById("btnCloseEdit").addEventListener("click", () => {{
      brushModal.classList.remove("open");
      activeEditItem = null;
    }});
    document.getElementById("btnSaveEdit").addEventListener("click", () => {{
      if (!activeEditItem) return;
      const dataUrl = brushCanvas.toDataURL("image/png");
      activeEditItem.clean_src = dataUrl;
      activeEditItem.clean_found = true;
      editedFilenames.add(activeEditItem.filename);

      const a = document.createElement("a");
      a.href = dataUrl;
      a.download = activeEditItem.filename;
      document.body.appendChild(a);
      a.click();
      a.remove();

      const fn = activeEditItem.filename;
      brushModal.classList.remove("open");
      activeEditItem = null;
      setChoice(fn, "cleaned");
    }});

    function render() {{
      const q = searchQuery.trim().toLowerCase();
      const filtered = ITEMS.filter((it) => {{
        if (activeVerdict !== "ALL" && it.verdict !== activeVerdict) return false;
        const ch = choiceMap[it.filename] || "quarantined";
        const isApproved = (ch === "cleaned" || ch === "original" || ch === "recropped_raw");
        if (activeStatus === "ALL") {{
          // Fila padrão: mostra APENAS pendentes (oculta aprovadas e descartadas)
          if (ch !== "quarantined") return false;
        }} else if (activeStatus === "approved") {{
          if (!isApproved) return false;
        }} else if (activeStatus === "rejected") {{
          if (ch !== "rejected") return false;
        }}
        if (q) {{
          const hay = `${{it.filename}} ${{it.species}} ${{it.order}} ${{it.verdict}} ${{it.reason}}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }}
        return true;
      }});

      grid.innerHTML = "";
      emptyState.style.display = filtered.length ? "none" : "block";

      for (const it of filtered) {{
        const ch = choiceMap[it.filename] || "quarantined";
        const useRawRecrop = it.verdict === "CUT_OFF_BODY" && it.raw_recrop_found;
        const leftChoiceKey = useRawRecrop ? "recropped_raw" : "original";
        const leftLabel = useRawRecrop ? "Re-crop Bruto (PDF +50%/60%)" : "Original";
        const leftBtnLabel = useRawRecrop ? "Usar Re-crop Bruto" : "Usar Original";
        const leftSrc = useRawRecrop ? it.raw_recrop_src : it.orig_src;
        const leftFound = useRawRecrop ? it.raw_recrop_found : it.orig_found;

        const isLocked = Boolean(it.is_locked_hf);
        const card = document.createElement("article");
        let cardCls = "card";
        if (isLocked) cardCls += " locked-hf";
        else if (ch === "cleaned") cardCls += " choice-cleaned";
        else if (ch === "original" || ch === "recropped_raw") cardCls += " choice-original";
        else if (ch === "rejected") cardCls += " choice-rejected";
        card.className = cardCls;

        const dims = (it.width_px && it.height_px) ? `${{it.width_px}}×${{it.height_px}} px` : "";
        const ink = it.ink_pct ? ` · tinta: ${{it.ink_pct}}%` : "";
        const metaLine = [it.order, it.species].filter(Boolean).join(" — ") || "Espécie não informada";
        const remTag = (!isLocked && it.removed_components && Number(it.removed_components) > 0)
          ? `<span>-${{escapeHtml(it.removed_components)}} frag.</span>` : "";
        const semBadge = (it.clean_mode === "sem_preserved" || it.clean_mode === "photo_or_sem")
          ? `<span class="badge badge-sem">Foto / SEM (tons preservados)</span>` : "";
        const rawBadge = useRawRecrop
          ? `<span class="badge" style="background:#dbeafe;color:#1e40af;">Re-crop bruto disponível</span>` : "";
        const lockedBadge = isLocked
          ? `<span class="badge badge-locked">TRAVADA NO HF</span>` : "";
        const editBadge = editedFilenames.has(it.filename)
          ? `<span class="badge" style="background:#fef08a;color:#854d0e;">Editada</span>` : "";
        const rightLabel = isLocked ? "HF Travada (fonte da verdade)" : "Limpa (OpenCV)";

        const leftThumb = leftFound
          ? `<img loading="lazy" src="${{escapeHtml(leftSrc)}}" alt="${{escapeHtml(leftLabel)}} ${{escapeHtml(it.filename)}}" />`
          : `<div class="no-img">Original ausente</div>`;
        const cleanThumb = it.clean_found
          ? `<img loading="lazy" src="${{escapeHtml(it.clean_src)}}" alt="${{escapeHtml(rightLabel)}} ${{escapeHtml(it.filename)}}" />`
          : `<div class="no-img">Sem versão limpa</div>`;

        const controlsHtml = isLocked
          ? `<div class="locked-note">TRAVADA NO HF — versão aprovada e congelada (somente leitura)</div>`
          : `
              <button type="button" class="btn-clean ${{ch === "cleaned" ? "selected" : ""}}" ${{it.clean_found ? "" : "disabled"}}>Usar Limpa</button>
              <button type="button" class="btn-orig ${{ch === leftChoiceKey ? "selected" : ""}}">${{escapeHtml(leftBtnLabel)}}</button>
              <button type="button" class="btn-bad ${{ch === "quarantined" ? "selected" : ""}}">Manter em Quarentena</button>
              <button type="button" class="btn-reject ${{ch === "rejected" ? "selected" : ""}}">Descartar (Texto/Lixo)</button>
              <button type="button" class="btn-edit">Editar (Pincel)</button>
            `;

        card.innerHTML = `
          <div class="compare">
            <div class="pane">
              <div class="pane-label"><span>${{escapeHtml(leftLabel)}}</span></div>
              <div class="thumb-wrap" data-role="orig">${{leftThumb}}</div>
            </div>
            <div class="pane">
              <div class="pane-label"><span>${{escapeHtml(rightLabel)}}</span>${{remTag}}</div>
              <div class="thumb-wrap" data-role="clean">${{cleanThumb}}</div>
            </div>
          </div>
          <div class="body">
            <div class="badge-row">
              <span class="badge">${{escapeHtml(it.verdict)}}</span>
              ${{lockedBadge}}
              ${{semBadge}}
              ${{rawBadge}}
              ${{editBadge}}
            </div>
            <div class="sp">${{escapeHtml(metaLine)}}</div>
            <div class="fname">${{escapeHtml(it.filename)}}</div>
            <div class="reason">${{escapeHtml(it.reason || "Sem detalhe adicional")}} ${{dims ? "· " + dims : ""}}${{ink}}</div>
            <div class="btn-row">
              ${{controlsHtml}}
            </div>
          </div>
        `;

        if (leftFound) {{
          card.querySelector('[data-role="orig"]').addEventListener("click", () => {{
            zoomCaption.textContent = `${{leftLabel.toUpperCase()}} — ${{it.filename}}`;
            zoomImg.src = leftSrc;
            zoomModal.classList.add("open");
          }});
        }}
        if (it.clean_found) {{
          card.querySelector('[data-role="clean"]').addEventListener("click", () => {{
            zoomCaption.textContent = `${{isLocked ? "TRAVADA NO HF" : "LIMPA (OpenCV)"}} — ${{it.filename}}`;
            zoomImg.src = it.clean_src;
            zoomModal.classList.add("open");
          }});
        }}

        if (!isLocked) {{
          card.querySelector(".btn-clean").addEventListener("click", () => setChoice(it.filename, "cleaned"));
          card.querySelector(".btn-orig").addEventListener("click", () => setChoice(it.filename, leftChoiceKey));
          card.querySelector(".btn-bad").addEventListener("click", () => setChoice(it.filename, "quarantined"));
          card.querySelector(".btn-reject").addEventListener("click", () => setChoice(it.filename, "rejected"));
          card.querySelector(".btn-edit").addEventListener("click", () => openBrushEditor(it));
        }}
        grid.appendChild(card);
      }}
    }}

    searchBox.addEventListener("input", () => {{
      searchQuery = searchBox.value || "";
      render();
    }});

    zoomModal.addEventListener("click", () => zoomModal.classList.remove("open"));
    document.addEventListener("keydown", (ev) => {{
      if (ev.key === "Escape") {{
        zoomModal.classList.remove("open");
        brushModal.classList.remove("open");
        activeEditItem = null;
      }} else if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "z" && brushModal.classList.contains("open")) {{
        ev.preventDefault();
        performUndo();
      }}
    }});

    document.getElementById("btnClear").addEventListener("click", () => {{
      if (!confirm("Limpar todas as marcações não travadas salvas no navegador?")) return;
      const next = {{}};
      for (const it of ITEMS) {{
        if (it.is_locked_hf) {{
          next[it.filename] = (INITIAL_CHOICES && INITIAL_CHOICES[it.filename]) || "cleaned";
        }}
      }}
      choiceMap = next;
      persist();
      updateCounters();
      render();
    }});

    document.getElementById("btnExport").addEventListener("click", () => {{
      const rescued = [];
      const rejected = [];
      const sourceChoice = {{}};
      for (const it of ITEMS) {{
        const ch = choiceMap[it.filename];
        if (ch === "cleaned" || ch === "original" || ch === "recropped_raw") {{
          rescued.push(it.filename);
          sourceChoice[it.filename] = ch;
        }} else if (ch === "rejected") {{
          rejected.push(it.filename);
        }}
      }}
      rescued.sort();
      rejected.sort();
      const sortedChoice = {{}};
      for (const fn of rescued) sortedChoice[fn] = sourceChoice[fn];

      const payload = {{
        rescued_filenames: rescued,
        source_choice: sortedChoice,
        rejected_filenames: rejected,
        edited_filenames: Array.from(editedFilenames).sort(),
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
        description="Gera review_quarantine.html (Original/Re-crop Bruto vs. Limpa OpenCV, 0 chamadas Gemini) e exporta rescue_list.json."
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
        help="Pasta local com os PNGs originais (ex.: work/imgs ou _dataset_vlm/imagens).",
    )
    parser.add_argument(
        "--cleaned-dir",
        type=Path,
        default=Path("visual_gate_out/cleaned_quarantine"),
        help="Pasta com os PNGs limpos gerados por clean_quarantine_images.py.",
    )
    parser.add_argument(
        "--raw-recrop-dir",
        type=Path,
        default=Path("visual_gate_out/cleaned_quarantine_raw"),
        help="Pasta com os re-crops brutos (sem máscara OpenCV) dos arquivos CUT_OFF_BODY.",
    )
    parser.add_argument(
        "--locked-dir",
        type=Path,
        default=None,
        help="Opcional: pasta protegida com cópias travadas do Hugging Face (ex.: hf_locked_approved/).",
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
        "--rescue-list",
        type=Path,
        default=None,
        help="Opcional: rescue_list.json para pré-carregar escolhas/descartes (padrão: visual_gate_out/rescue_list.json).",
    )
    parser.add_argument(
        "--embed-images",
        action="store_true",
        help="Embute os PNGs em Base64 dentro do HTML (100%% portável, ideal para tablet/Colab).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    rows = _read_csv(args.report_csv)
    image_index = _index_local_images(args.images_dir)
    cleaned_index = _index_local_images(args.cleaned_dir)
    raw_recrop_index = _index_local_images(args.raw_recrop_dir)
    locked_index = _index_local_images(args.locked_dir)
    cleaning_meta = _load_cleaning_report(args.cleaned_dir)
    metadata_map = _load_optional_metadata(args.metadata_csv)
    initial_choices = _load_initial_choices(args.rescue_list)

    items, found_orig, found_clean, found_raw_recrop, found_locked, missing_orig = build_items(
        report_rows=rows,
        image_index=image_index,
        cleaned_index=cleaned_index,
        cleaning_meta=cleaning_meta,
        metadata_map=metadata_map,
        include_all=bool(args.include_all),
        embed_images=bool(args.embed_images),
        raw_recrop_index=raw_recrop_index,
        locked_index=locked_index,
    )

    html_doc = render_html(
        items=items,
        report_csv=args.report_csv,
        images_dir=args.images_dir,
        cleaned_dir=args.cleaned_dir if cleaned_index else None,
        include_all=bool(args.include_all),
        embed_images=bool(args.embed_images),
        initial_choices=initial_choices,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html_doc, encoding="utf-8")

    by_verdict = Counter(str(it["verdict"]) for it in items)
    print("=" * 68)
    print("REVISOR HTML (ORIGINAL / RE-CROP BRUTO vs. LIMPA) — 0 GEMINI")
    print("=" * 68)
    print(f"Arquivo:          {args.output.resolve()}")
    print(f"Cartões exibidos: {len(items)} (originais: {found_orig} | limpas/HF: {found_clean} | travadas HF: {found_locked} | recrops brutos CUT_OFF_BODY: {found_raw_recrop} | ausentes: {missing_orig})")
    print(f"Vereditos:        {dict(by_verdict)}")
    print("Abra o arquivo no navegador para revisar e exportar rescue_list.json.")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
