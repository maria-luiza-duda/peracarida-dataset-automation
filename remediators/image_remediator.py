"""Remediador dinâmico para recortes de imagem guiado por contrato de Data Quality.

Aplica correções na ordem de menor custo:
1. **Determinísticas (0 chamadas de API):**
   - ``dedup_keep_best_box``: remove caixas duplicadas/sobrepostas (IoU ≥ limiar) mantendo a de maior confiança.
   - ``clamp_box_to_range``: ajusta coordenadas fora de ``[0, 1000]``.
   - ``expand_box_and_recrop``: expande a margem da ``box_2d_raw`` nos lados com ``CLIPPED_*`` e re-corta em 300 DPI se o PDF estiver disponível.
   - ``normalize_label``: corrige variações simples de capitalização/espaços em rótulos.
   - ``apply_vlm_suggested_label``: aplica rótulo sugerido pela validação VLM quando válido.
   - ``infer_species_from_same_page``: herda ``species_name`` quando há apenas uma espécie na mesma página.
   - ``quarantine_for_review``: separa recortes inválidos/vazios/corrompidos sem perder histórico.
2. **Gemini sob orçamento (opcional ``--use-gemini``):**
   - Re-detecção opcional da prancha apenas quando a estratégia exige IA e há orçamento restante.
"""

from __future__ import annotations

import ast
import copy
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from PIL import Image

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

_LABEL_ALIASES: Dict[str, str] = {
    "lateral": "lateral_body",
    "habitus_lateral": "lateral_body",
    "dorsal": "dorsal_body",
    "habitus_dorsal": "dorsal_body",
    "carapace_lat": "carapace_lateral",
    "carapace_dor": "carapace_dorsal",
    "scalebar": "scale_bar",
    "scale": "scale_bar",
}


def _clean_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and math.isnan(val):
        return ""
    txt = str(val).strip()
    return "" if txt.lower() in {"nan", "none", "null"} else txt


def _clean_int(val: Any) -> Optional[int]:
    try:
        if val is None or val == "":
            return None
        return int(float(val))
    except (TypeError, ValueError):
        return None


def _clean_float(val: Any) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0


def _parse_box(raw_box: Any) -> Optional[List[float]]:
    if raw_box is None:
        return None
    if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
        try:
            return [float(v) for v in raw_box]
        except (TypeError, ValueError):
            return None
    txt = _clean_str(raw_box)
    if not txt:
        return None
    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(txt)
            if isinstance(parsed, (list, tuple)) and len(parsed) == 4:
                return [float(v) for v in parsed]
        except Exception:
            continue
    return None


def _compute_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    ya1, xa1, ya2, xa2 = box_a
    yb1, xb1, yb2, xb2 = box_b
    ih = max(0.0, min(ya2, yb2) - max(ya1, yb1))
    iw = max(0.0, min(xa2, xb2) - max(xa1, xb1))
    inter = ih * iw
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ya2 - ya1) * max(0.0, xa2 - xa1)
    area_b = max(0.0, yb2 - yb1) * max(0.0, xb2 - xb1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _recrop_from_pdf(
    pdf_path: Path,
    page_number: int,
    box_2d: Sequence[float],
    out_path: Path,
    dpi: int = 300,
) -> bool:
    if fitz is None or not pdf_path.is_file() or page_number < 1:
        return False
    doc = fitz.open(str(pdf_path))
    try:
        if page_number > len(doc):
            return False
        pg = doc[page_number - 1]
        pix = pg.get_pixmap(dpi=dpi)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        y1, x1, y2, x2 = [float(v) / 1000.0 for v in box_2d]
        px1 = max(0, int(x1 * img.width))
        py1 = max(0, int(y1 * img.height))
        px2 = min(img.width, int(x2 * img.width))
        py2 = min(img.height, int(y2 * img.height))
        if (px2 - px1) < 40 or (py2 - py1) < 25:
            return False
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img.crop((px1, py1, px2, py2)).save(out_path, format="PNG", optimize=True)
        return True
    finally:
        doc.close()


def remediate_image_records(
    img_records: Sequence[Dict[str, Any]],
    image_validation_rows: Sequence[Dict[str, Any]],
    contract: Dict[str, Any],
    pdf_sha_to_path: Optional[Dict[str, Path]] = None,
    recrop_out_dir: Optional[Path] = None,
    desc_records: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Set[int]]:
    """Aplica correções dinâmicas em ``img_records`` com base nas violações do contrato."""
    rules = contract.get("image_rules", {})
    policy = contract.get("remediation_policy", {}).get("image", {})
    valid_labels = set(rules.get("valid_labels", []))
    lo_box, hi_box = rules.get("box_range", [0, 1000])
    expand_margin = float(rules.get("clip_expand_margin_units", 25))
    iou_threshold = float(rules.get("max_iou_overlap", 0.75))

    # Mapa de flags e sugestão VLM por image_file
    issues_by_file: Dict[str, List[str]] = {}
    vlm_label_by_file: Dict[str, str] = {}
    for row in image_validation_rows:
        fname = _clean_str(row.get("image_file"))
        if not fname:
            continue
        flags = [f.strip() for f in _clean_str(row.get("issues")).split(";") if f.strip()]
        if flags:
            issues_by_file[fname] = flags
        s_label = _clean_str(row.get("vlm_suggested_label"))
        if s_label:
            vlm_label_by_file[fname] = s_label

    # Mapa de espécies únicas por (pdf_sha256, page_number) e por pdf_sha256 (desc_records)
    species_by_page: Dict[Tuple[str, int], Set[str]] = defaultdict(set)
    for rec in img_records:
        sha = _clean_str(rec.get("pdf_sha256"))
        pno = _clean_int(rec.get("page_number"))
        sp = _clean_str(rec.get("species_name"))
        if sha and pno and sp:
            species_by_page[(sha, pno)].add(sp)

    species_by_pdf_desc: Dict[str, Set[str]] = defaultdict(set)
    if desc_records:
        for rec in desc_records:
            sha = _clean_str(rec.get("pdf_sha256"))
            sp = _clean_str(rec.get("species_name"))
            if sha and sp:
                species_by_pdf_desc[sha].add(sp)

    # Deduplicação determinística de caixas sobrepostas (mantém maior confiança)
    quarantined_indices: Set[int] = set()
    actions: List[Dict[str, Any]] = []
    updated_records: List[Dict[str, Any]] = [copy.deepcopy(r) for r in img_records]

    page_groups: Dict[Tuple[str, int], List[int]] = defaultdict(list)
    for idx, rec in enumerate(updated_records):
        sha = _clean_str(rec.get("pdf_sha256"))
        pno = _clean_int(rec.get("page_number"))
        if sha and pno:
            page_groups[(sha, pno)].append(idx)

    dedup_rule = policy.get("DUPLICATE_OR_OVERLAPPING_BOX", {})
    if dedup_rule.get("strategy") == "dedup_keep_best_box":
        for idxs in page_groups.values():
            # Ordena por confiança decrescente para manter a melhor caixa
            sorted_idxs = sorted(idxs, key=lambda i: _clean_float(updated_records[i].get("confidence")), reverse=True)
            kept: List[Tuple[int, List[float]]] = []
            for i in sorted_idxs:
                box = _parse_box(updated_records[i].get("box_2d_raw"))
                if box is None:
                    continue
                is_dup = False
                for kept_i, kept_box in kept:
                    if _compute_iou(box, kept_box) >= iou_threshold:
                        # Remove apenas se o rótulo for igual ou se um for subconjunto duplicado
                        if _clean_str(updated_records[i].get("label")) == _clean_str(updated_records[kept_i].get("label")):
                            is_dup = True
                            break
                if is_dup:
                    quarantined_indices.add(i)
                    actions.append({
                        "domain": "image",
                        "item_id": _clean_str(updated_records[i].get("image_file")),
                        "flag": "DUPLICATE_OR_OVERLAPPING_BOX",
                        "strategy": "dedup_keep_best_box",
                        "source": "deterministic",
                        "status": "QUARANTINED",
                        "before": str(box),
                        "after": "duplicate_dropped",
                    })
                else:
                    kept.append((i, box))

    # Aplicação das demais regras do contrato por imagem
    for idx, rec in enumerate(updated_records):
        fname = _clean_str(rec.get("image_file"))
        flags = issues_by_file.get(fname, [])
        if not flags or idx in quarantined_indices:
            continue

        box = _parse_box(rec.get("box_2d_raw"))
        box_modified = False
        sha = _clean_str(rec.get("pdf_sha256"))
        pno = _clean_int(rec.get("page_number")) or 0

        for flag in flags:
            rule = policy.get(flag)
            if not rule:
                continue
            strategy = rule.get("strategy", "")

            if strategy == "clamp_box_to_range" and box is not None:
                old_box = list(box)
                box = [max(lo_box, min(hi_box, v)) for v in box]
                if box[0] < box[2] and box[1] < box[3]:
                    rec["box_2d_raw"] = [int(round(v)) for v in box]
                    box_modified = True
                    actions.append({
                        "domain": "image",
                        "item_id": fname,
                        "flag": flag,
                        "strategy": strategy,
                        "source": "deterministic",
                        "status": "APPLIED",
                        "before": str(old_box),
                        "after": str(rec["box_2d_raw"]),
                    })
                else:
                    quarantined_indices.add(idx)
                    actions.append({
                        "domain": "image",
                        "item_id": fname,
                        "flag": flag,
                        "strategy": strategy,
                        "source": "quarantine",
                        "status": "QUARANTINED",
                        "before": str(old_box),
                        "after": "degenerate_box",
                    })

            elif strategy == "expand_box_and_recrop" and box is not None:
                old_box = list(box)
                if flag == "CLIPPED_TOP":
                    box[0] = max(lo_box, box[0] - expand_margin)
                elif flag == "CLIPPED_BOTTOM":
                    box[2] = min(hi_box, box[2] + expand_margin)
                elif flag == "CLIPPED_LEFT":
                    box[1] = max(lo_box, box[1] - expand_margin)
                elif flag == "CLIPPED_RIGHT":
                    box[3] = min(hi_box, box[3] + expand_margin)
                rec["box_2d_raw"] = [int(round(v)) for v in box]
                box_modified = True
                actions.append({
                    "domain": "image",
                    "item_id": fname,
                    "flag": flag,
                    "strategy": strategy,
                    "source": "deterministic",
                    "status": "APPLIED",
                    "before": str([int(round(v)) for v in old_box]),
                    "after": str(rec["box_2d_raw"]),
                })

            elif strategy == "normalize_label":
                old_lbl = _clean_str(rec.get("label"))
                norm = old_lbl.lower().replace("-", "_").replace(" ", "_")
                mapped = _LABEL_ALIASES.get(norm, norm)
                if mapped in valid_labels:
                    rec["label"] = mapped
                    actions.append({
                        "domain": "image",
                        "item_id": fname,
                        "flag": flag,
                        "strategy": strategy,
                        "source": "deterministic",
                        "status": "APPLIED",
                        "before": old_lbl,
                        "after": mapped,
                    })

            elif strategy == "apply_vlm_suggested_label":
                old_lbl = _clean_str(rec.get("label"))
                s_lbl = vlm_label_by_file.get(fname, "")
                if s_lbl in valid_labels and s_lbl != old_lbl:
                    rec["label"] = s_lbl
                    actions.append({
                        "domain": "image",
                        "item_id": fname,
                        "flag": flag,
                        "strategy": strategy,
                        "source": "deterministic",
                        "status": "APPLIED",
                        "before": old_lbl,
                        "after": s_lbl,
                    })

            elif strategy == "infer_species_from_same_page":
                page_species = species_by_page.get((sha, pno), set())
                pdf_species = species_by_pdf_desc.get(sha, set())
                if len(page_species) == 1:
                    inferred = next(iter(page_species))
                    rec["species_name"] = inferred
                    actions.append({
                        "domain": "image",
                        "item_id": fname,
                        "flag": flag,
                        "strategy": "infer_species_from_same_page",
                        "source": "deterministic",
                        "status": "APPLIED",
                        "before": "",
                        "after": inferred,
                    })
                elif len(pdf_species) == 1:
                    inferred = next(iter(pdf_species))
                    rec["species_name"] = inferred
                    actions.append({
                        "domain": "image",
                        "item_id": fname,
                        "flag": flag,
                        "strategy": "infer_species_from_same_pdf",
                        "source": "deterministic",
                        "status": "APPLIED",
                        "before": "",
                        "after": inferred,
                    })
                else:
                    actions.append({
                        "domain": "image",
                        "item_id": fname,
                        "flag": flag,
                        "strategy": strategy,
                        "source": "none",
                        "status": "NEEDS_GEMINI_OR_PDF",
                        "before": "",
                        "after": "",
                    })

            elif strategy == "quarantine_for_review":
                quarantined_indices.add(idx)
                actions.append({
                    "domain": "image",
                    "item_id": fname,
                    "flag": flag,
                    "strategy": strategy,
                    "source": "quarantine",
                    "status": "QUARANTINED",
                    "before": "",
                    "after": "moved_to_quarantine",
                })

            elif strategy in {"gemini_redetect_plate", "flag_manual_review"}:
                actions.append({
                    "domain": "image",
                    "item_id": fname,
                    "flag": flag,
                    "strategy": strategy,
                    "source": "none",
                    "status": "NEEDS_MANUAL_OR_GEMINI",
                    "before": "",
                    "after": "",
                })

        # Se a caixa foi expandida/ajustada e o PDF local está disponível, re-corta o PNG em 300 DPI
        if box_modified and box is not None and pdf_sha_to_path and recrop_out_dir is not None:
            pdf_path = pdf_sha_to_path.get(sha)
            if pdf_path is not None and pno > 0:
                out_png = recrop_out_dir / Path(fname).name
                if _recrop_from_pdf(pdf_path, pno, box, out_png, dpi=300):
                    actions.append({
                        "domain": "image",
                        "item_id": fname,
                        "flag": "RECROP_300DPI",
                        "strategy": "expand_box_and_recrop",
                        "source": "deterministic",
                        "status": "RECROPPED",
                        "before": "",
                        "after": str(out_png),
                    })

    return updated_records, actions, quarantined_indices
