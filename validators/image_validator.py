"""Validador especialista para recortes de imagem (PNG × prancha PDF).

Executa duas camadas complementares:
1. **Validação determinística de visão computacional (offline, sem custo de API):**
   - Validade de ``box_2d_raw`` (4 coordenadas em ``[0, 1000]``, ``ymin < ymax``, ``xmin < xmax``).
   - Dimensões mínimas, razão de aspecto plausível e razão de área frente à prancha.
   - **Detecção de corte rente / truncamento nas bordas** (densidade de pixels
     escuros nas margens superior, inferior, esquerda e direita — detecta partes
     do corpo/carapaça cortadas).
   - Cobertura de tinta (``ink_coverage``): detecta recortes quase em branco ou
     blocos escuros sólidos.
   - Detecção de sobreposição/duplicação excessiva (IoU ≥ 0,75) entre caixas da
     mesma página.
   - Geração opcional de **overlays visuais** nas pranchas do PDF com caixas
     coloridas por veredito (verde=`PASS`, laranja=`REVIEW`, vermelho=`FAIL`).
2. **Validação visual profunda opcional (``--use-gemini``):**
   - Inspeciona o recorte real com Gemini VLM usando schema Pydantic
     (:class:`ImageAuditVerdict`) para confirmar se nenhuma parte foi cortada,
     se não há contaminação por apêndices dissecados e se o rótulo confere.
"""

from __future__ import annotations

import ast
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

VALID_LABELS = {
    "lateral_body",
    "dorsal_body",
    "carapace_lateral",
    "carapace_dorsal",
    "scale_bar",
}

_STATUS_COLORS = {
    "PASS": (22, 163, 74),     # verde
    "REVIEW": (234, 138, 12),  # laranja
    "FAIL": (220, 38, 38),     # vermelho
}


class ImageAuditVerdict(BaseModel):
    """Resultado estruturado da auditoria visual VLM de um recorte PNG."""

    is_properly_cropped: bool = Field(
        description="True se toda a vista solicitada está íntegra dentro do recorte sem cortes."
    )
    body_parts_cut_off: List[str] = Field(
        default_factory=list,
        description="Partes cortadas pelas bordas (ex.: rostro, telson, antenas base, dorso).",
    )
    contains_dissected_appendages: bool = Field(
        default=False,
        description="True se o recorte inclui apêndices dissecados/peças bucais fora da vista principal.",
    )
    contains_text_or_label_overlap: bool = Field(
        default=False,
        description="True se há legenda/texto grande atrapalhando o contorno do espécime.",
    )
    label_matches_content: bool = Field(
        default=True,
        description="True se o rótulo (lateral_body, dorsal_body, etc.) corresponde à imagem.",
    )
    suggested_label: str = Field(
        default="",
        description="Rótulo sugerido caso label_matches_content seja False.",
    )
    recommended_action: str = Field(
        default="approve",
        description="Uma de: approve, recrop, discard.",
    )
    rationale: str = Field(
        default="",
        description="Justificativa curta e objetiva em português.",
    )


def _clean_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"nan", "none", "null"} else text


def _clean_int(value: Any) -> Optional[int]:
    try:
        if value is None or value == "":
            return None
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _clean_float(value: Any) -> Optional[float]:
    try:
        if value is None or value == "":
            return None
        num = float(value)
        return None if math.isnan(num) else num
    except (TypeError, ValueError):
        return None


def parse_box_2d(raw_box: Any) -> Optional[List[float]]:
    """Converte ``box_2d_raw`` (lista ou string '[y1, x1, y2, x2]') em 4 floats."""
    if raw_box is None:
        return None
    if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
        try:
            return [float(v) for v in raw_box]
        except (TypeError, ValueError):
            return None
    text = _clean_str(raw_box)
    if not text:
        return None
    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(text)
            if isinstance(parsed, (list, tuple)) and len(parsed) == 4:
                return [float(v) for v in parsed]
        except Exception:
            continue
    return None


def compute_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Calcula IoU entre duas caixas ``[ymin, xmin, ymax, xmax]``."""
    ya1, xa1, ya2, xa2 = box_a
    yb1, xb1, yb2, xb2 = box_b
    inter_y1 = max(ya1, yb1)
    inter_x1 = max(xa1, xb1)
    inter_y2 = min(ya2, yb2)
    inter_x2 = min(xa2, xb2)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter = inter_h * inter_w
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ya2 - ya1) * max(0.0, xa2 - xa1)
    area_b = max(0.0, yb2 - yb1) * max(0.0, xb2 - xb1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def analyze_image_crop_pixels(img: Image.Image, threshold: int = 200, border_px: int = 3) -> Dict[str, Any]:
    """Analisa dimensões, cobertura de tinta e risco de corte rente nas 4 bordas."""
    gray = img.convert("L")
    w, h = gray.size
    if w == 0 or h == 0:
        return {
            "width": w,
            "height": h,
            "aspect_ratio": None,
            "ink_coverage": 0.0,
            "border_top_ink": 0.0,
            "border_bottom_ink": 0.0,
            "border_left_ink": 0.0,
            "border_right_ink": 0.0,
        }

    pixels = list(gray.getdata())
    dark = [1 if p < threshold else 0 for p in pixels]
    ink_coverage = sum(dark) / len(dark)

    band = max(1, min(border_px, h // 4 if h >= 4 else 1, w // 4 if w >= 4 else 1))

    top_vals = []
    bottom_vals = []
    for y in range(band):
        row_start = y * w
        top_vals.extend(dark[row_start : row_start + w])
        bot_start = (h - 1 - y) * w
        bottom_vals.extend(dark[bot_start : bot_start + w])

    left_vals = []
    right_vals = []
    for y in range(h):
        row_start = y * w
        left_vals.extend(dark[row_start : row_start + band])
        right_vals.extend(dark[row_start + w - band : row_start + w])

    return {
        "width": w,
        "height": h,
        "aspect_ratio": round(w / h, 2),
        "ink_coverage": round(ink_coverage * 100.0, 2),
        "border_top_ink": round((sum(top_vals) / len(top_vals)) * 100.0, 2) if top_vals else 0.0,
        "border_bottom_ink": round((sum(bottom_vals) / len(bottom_vals)) * 100.0, 2) if bottom_vals else 0.0,
        "border_left_ink": round((sum(left_vals) / len(left_vals)) * 100.0, 2) if left_vals else 0.0,
        "border_right_ink": round((sum(right_vals) / len(right_vals)) * 100.0, 2) if right_vals else 0.0,
    }


def _index_images(images_dir: Optional[Path]) -> Dict[str, Path]:
    if images_dir is None or not images_dir.is_dir():
        return {}
    index: Dict[str, Path] = {}
    for ext in ("*.png", "*.jpg", "*.jpeg"):
        for path in images_dir.rglob(ext):
            index[path.name.lower()] = path
    return index


def _index_pdfs_by_sha_prefix(pdf_dir: Optional[Path], img_records: Sequence[Dict[str, Any]]) -> Dict[str, Path]:
    if pdf_dir is None or not pdf_dir.is_dir():
        return {}
    # Mapeia por nome do arquivo se disponível; para lookup por sha prefixo,
    # o orquestrador também pode passar pdf_sha_map.
    index: Dict[str, Path] = {}
    for path in pdf_dir.rglob("*.pdf"):
        index[path.name.lower()] = path
    return index


def _run_gemini_image_audit(
    img: Image.Image,
    record: Dict[str, Any],
    gemini_caller: Callable[..., Any],
    model: str,
    sleep_sec: float,
) -> Optional[ImageAuditVerdict]:
    label = _clean_str(record.get("label"))
    species = _clean_str(record.get("species_name"))
    prompt = (
        "Você é um auditor especialista em segmentação de pranchas científicas de crustáceos Peracarida.\n"
        f"Este recorte foi rotulado como '{label}' para a espécie '{species}'.\n"
        "Inspecione a imagem e verifique:\n"
        "1. O recorte está íntegro ou alguma parte do corpo/carapaça foi cortada pelas bordas?\n"
        "2. Há apêndices dissecados/peças bucais misturados indevidamente?\n"
        "3. Há sobreposição excessiva de texto/legenda?\n"
        "4. O rótulo corresponde ao conteúdo?\n"
        "Responda em português no schema JSON solicitado."
    )
    resp = gemini_caller(
        contents=[img, prompt],
        model=model,
        config={"response_mime_type": "application/json", "response_schema": ImageAuditVerdict},
    )
    if sleep_sec > 0:
        time.sleep(sleep_sec)
    raw = getattr(resp, "text", None) if resp is not None else None
    if not raw or not str(raw).strip():
        return None
    return ImageAuditVerdict.model_validate_json(raw)


def _save_plate_overlays(
    results: Sequence[Dict[str, Any]],
    pdf_sha_to_path: Dict[str, Path],
    overlay_dir: Path,
    dpi: int = 120,
) -> int:
    if fitz is None or not pdf_sha_to_path:
        return 0
    overlay_dir.mkdir(parents=True, exist_ok=True)
    grouped: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
    for row in results:
        sha = _clean_str(row.get("pdf_sha256"))
        pno = _clean_int(row.get("page_number"))
        if sha and pno and sha in pdf_sha_to_path:
            grouped[(sha, pno)].append(row)

    saved = 0
    for (sha, pno), items in grouped.items():
        pdf_path = pdf_sha_to_path[sha]
        if not pdf_path.is_file():
            continue
        doc = fitz.open(str(pdf_path))
        try:
            if pno < 1 or pno > len(doc):
                continue
            pg = doc[pno - 1]
            pix = pg.get_pixmap(dpi=dpi)
            canvas = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            draw = ImageDraw.Draw(canvas)
            for item in items:
                box = parse_box_2d(item.get("box_2d_raw"))
                if not box:
                    continue
                y1, x1, y2, x2 = [v / 1000.0 for v in box]
                px1 = max(0, int(x1 * canvas.width))
                py1 = max(0, int(y1 * canvas.height))
                px2 = min(canvas.width, int(x2 * canvas.width))
                py2 = min(canvas.height, int(y2 * canvas.height))
                color = _STATUS_COLORS.get(item.get("status", "REVIEW"), (234, 138, 12))
                draw.rectangle([px1, py1, px2, py2], outline=color, width=3)
                tag = f"{item.get('label', '?')} [{item.get('status', '?')}]"
                draw.text((px1 + 3, max(0, py1 - 14)), tag, fill=color)
            out_path = overlay_dir / f"{sha[:8]}_p{pno:03d}_overlay.png"
            canvas.save(out_path, format="PNG", optimize=True)
            saved += 1
        finally:
            doc.close()
    return saved


def validate_image_records(
    img_records: Sequence[Dict[str, Any]],
    images_dir: Optional[Path] = None,
    pdf_sha_to_path: Optional[Dict[str, Path]] = None,
    gemini_caller: Optional[Callable[..., Any]] = None,
    gemini_model: str = "gemini-3.1-flash-lite",
    sleep_sec: float = 0.0,
    limit: Optional[int] = None,
    save_overlays_dir: Optional[Path] = None,
    clip_edge_threshold_pct: float = 8.0,
    iou_overlap_threshold: float = 0.75,
) -> Tuple[List[Dict[str, Any]], int]:
    """Valida recortes de imagem (box, bordas, tinta, IoU e VLM opcional)."""
    img_index = _index_images(images_dir)
    records = list(img_records)[:limit] if limit is not None else list(img_records)

    # Agrupa caixas por (pdf_sha256, page_number) para detecção de sobreposição/duplicidade
    page_boxes: Dict[Tuple[str, int], List[Tuple[int, List[float]]]] = defaultdict(list)
    parsed_boxes: List[Optional[List[float]]] = []
    for idx, rec in enumerate(records):
        box = parse_box_2d(rec.get("box_2d_raw"))
        parsed_boxes.append(box)
        sha = _clean_str(rec.get("pdf_sha256"))
        pno = _clean_int(rec.get("page_number"))
        if box and sha and pno:
            page_boxes[(sha, pno)].append((idx, box))

    max_iou_by_idx: Dict[int, float] = {}
    for items in page_boxes.values():
        for i in range(len(items)):
            idx_a, box_a = items[i]
            for j in range(i + 1, len(items)):
                idx_b, box_b = items[j]
                iou = compute_iou(box_a, box_b)
                if iou > max_iou_by_idx.get(idx_a, 0.0):
                    max_iou_by_idx[idx_a] = iou
                if iou > max_iou_by_idx.get(idx_b, 0.0):
                    max_iou_by_idx[idx_b] = iou

    results: List[Dict[str, Any]] = []
    for idx, rec in enumerate(records):
        image_file = _clean_str(rec.get("image_file"))
        pdf_sha = _clean_str(rec.get("pdf_sha256"))
        order = _clean_str(rec.get("order_corrected"))
        page_number = _clean_int(rec.get("page_number"))
        label = _clean_str(rec.get("label"))
        species_name = _clean_str(rec.get("species_name"))
        conf = _clean_float(rec.get("confidence"))
        box = parsed_boxes[idx]

        issues: List[str] = []
        score = 100.0

        # 1. Validação do rótulo e confiança
        if label not in VALID_LABELS:
            issues.append("INVALID_LABEL")
            score -= 30.0
        if not species_name and label != "scale_bar":
            issues.append("MISSING_SPECIES_NAME")
            score -= 10.0
        if conf is not None and conf < 0.6:
            issues.append("LOW_MODEL_CONFIDENCE")
            score -= 15.0

        # 2. Validação da bounding box [ymin, xmin, ymax, xmax]
        area_ratio: Optional[float] = None
        if box is None:
            issues.append("INVALID_BOX_2D")
            score -= 50.0
        else:
            y1, x1, y2, x2 = box
            if not (0.0 <= y1 < y2 <= 1000.0 and 0.0 <= x1 < x2 <= 1000.0):
                issues.append("BOX_OUT_OF_RANGE")
                score -= 40.0
            else:
                h_norm = (y2 - y1) / 1000.0
                w_norm = (x2 - x1) / 1000.0
                area_ratio = round(h_norm * w_norm, 4)
                if label != "scale_bar" and area_ratio > 0.72:
                    issues.append("POSSIBLE_FULL_PLATE_CROP")
                    score -= 25.0
                if area_ratio < 0.002 and label != "scale_bar":
                    issues.append("TINY_CROP_AREA")
                    score -= 25.0

        # 3. Sobreposição / duplicação com outro recorte na mesma página
        max_iou = round(max_iou_by_idx.get(idx, 0.0), 3)
        if max_iou >= iou_overlap_threshold:
            issues.append("DUPLICATE_OR_OVERLAPPING_BOX")
            score -= 20.0

        # 4. Análise de pixels do PNG local (corte rente nas bordas & tinta)
        local_path = img_index.get(Path(image_file).name.lower()) if image_file else None
        image_available = local_path is not None and local_path.is_file()
        pixel_metrics: Dict[str, Any] = {
            "width": None,
            "height": None,
            "aspect_ratio": None,
            "ink_coverage": None,
            "border_top_ink": None,
            "border_bottom_ink": None,
            "border_left_ink": None,
            "border_right_ink": None,
        }
        vlm_verdict: Optional[ImageAuditVerdict] = None

        if not image_available:
            issues.append("IMAGE_FILE_NOT_AVAILABLE")
        else:
            try:
                with Image.open(local_path) as im:
                    pixel_metrics = analyze_image_crop_pixels(im)
                    w, h = pixel_metrics["width"], pixel_metrics["height"]
                    ink = pixel_metrics["ink_coverage"]
                    ar = pixel_metrics["aspect_ratio"]

                    if w < 40 or h < 25:
                        issues.append("IMAGE_TOO_SMALL")
                        score -= 35.0
                    if ar is not None and label != "scale_bar" and (ar > 8.0 or ar < 0.12):
                        issues.append("EXTREME_ASPECT_RATIO")
                        score -= 20.0
                    if ink < 0.3:
                        issues.append("BLANK_OR_EMPTY_CROP")
                        score -= 50.0
                    elif ink > 65.0:
                        issues.append("EXCESSIVELY_DARK_CROP")
                        score -= 35.0

                    # Checagem de corte rente nas 4 bordas
                    if label != "scale_bar":
                        for side, key in (
                            ("TOP", "border_top_ink"),
                            ("BOTTOM", "border_bottom_ink"),
                            ("LEFT", "border_left_ink"),
                            ("RIGHT", "border_right_ink"),
                        ):
                            edge_val = pixel_metrics[key]
                            if edge_val is not None and edge_val >= clip_edge_threshold_pct:
                                issues.append(f"CLIPPED_{side}")
                                score -= 12.0

                    # Auditoria visual VLM opcional via Gemini
                    if gemini_caller is not None:
                        vlm_verdict = _run_gemini_image_audit(
                            img=im.copy(),
                            record=rec,
                            gemini_caller=gemini_caller,
                            model=gemini_model,
                            sleep_sec=sleep_sec,
                        )
            except Exception as exc:
                issues.append("CORRUPTED_IMAGE_FILE")
                score -= 60.0
                pixel_metrics["aspect_ratio"] = None
                _ = exc

        score = round(max(0.0, min(100.0, score)), 1)

        hard_fails = {
            "INVALID_BOX_2D",
            "BOX_OUT_OF_RANGE",
            "INVALID_LABEL",
            "BLANK_OR_EMPTY_CROP",
            "CORRUPTED_IMAGE_FILE",
        }
        has_hard_fail = any(flag in hard_fails for flag in issues)
        review_flags = [f for f in issues if f != "IMAGE_FILE_NOT_AVAILABLE"]

        if has_hard_fail:
            status = "FAIL"
        elif review_flags:
            status = "REVIEW"
        else:
            status = "PASS"

        if vlm_verdict is not None:
            if not vlm_verdict.is_properly_cropped or vlm_verdict.recommended_action in {"recrop", "discard"}:
                if vlm_verdict.recommended_action == "discard":
                    status = "FAIL"
                elif status == "PASS":
                    status = "REVIEW"
                issues.append("VLM_FLAGGED_CROP_ISSUE")
            if not vlm_verdict.label_matches_content:
                issues.append("VLM_LABEL_MISMATCH")
                if status == "PASS":
                    status = "REVIEW"
            if vlm_verdict.contains_dissected_appendages:
                issues.append("VLM_CONTAINS_APPENDAGES")
                if status == "PASS":
                    status = "REVIEW"

        results.append({
            "image_file": image_file,
            "pdf_sha256": pdf_sha,
            "order_corrected": order,
            "page_number": page_number,
            "label": label,
            "species_name": species_name,
            "confidence": conf,
            "box_2d_raw": _clean_str(rec.get("box_2d_raw")),
            "area_ratio": area_ratio,
            "max_iou_same_page": max_iou,
            "image_available": image_available,
            "width_px": pixel_metrics["width"],
            "height_px": pixel_metrics["height"],
            "aspect_ratio": pixel_metrics["aspect_ratio"],
            "ink_coverage_pct": pixel_metrics["ink_coverage"],
            "border_top_ink_pct": pixel_metrics["border_top_ink"],
            "border_bottom_ink_pct": pixel_metrics["border_bottom_ink"],
            "border_left_ink_pct": pixel_metrics["border_left_ink"],
            "border_right_ink_pct": pixel_metrics["border_right_ink"],
            "crop_quality_score": score,
            "status": status,
            "issues": ";".join(issues),
            "vlm_is_properly_cropped": vlm_verdict.is_properly_cropped if vlm_verdict else None,
            "vlm_body_parts_cut_off": ";".join(vlm_verdict.body_parts_cut_off) if vlm_verdict else "",
            "vlm_contains_appendages": vlm_verdict.contains_dissected_appendages if vlm_verdict else None,
            "vlm_label_matches": vlm_verdict.label_matches_content if vlm_verdict else None,
            "vlm_suggested_label": vlm_verdict.suggested_label if vlm_verdict else "",
            "vlm_recommended_action": vlm_verdict.recommended_action if vlm_verdict else "",
            "vlm_rationale": vlm_verdict.rationale if vlm_verdict else "",
        })

    overlays_saved = 0
    if save_overlays_dir is not None and pdf_sha_to_path:
        overlays_saved = _save_plate_overlays(
            results=results,
            pdf_sha_to_path=pdf_sha_to_path,
            overlay_dir=save_overlays_dir,
        )

    return results, overlays_saved
