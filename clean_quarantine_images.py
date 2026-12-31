#!/usr/bin/env python3
"""Limpeza corretiva não-generativa com dois pipelines (line_drawing vs. photo_or_sem).

Executa localmente com **0 chamadas à API do Gemini** e custo $0. Nunca
sobrescreve os arquivos originais: salva as versões limpas em ``--output-dir``
(padrão: ``visual_gate_out/cleaned_quarantine/``).

Detecção automática de modalidade:
- **Pipeline A — ``line_drawing`` (ilustrações científicas):**
  - Normalização muito suave de fundo amarelado (sem binarizar traços).
  - Remoção explícita de barras de escala (segmentos retos e finos com razão de
    aspecto extrema) e pequenos componentes de texto/letras isolados nos
    cantos/margens.
  - Kernel morfológico reduzido (padrão ``3x3``, sem dilatação agressiva) para
    não fundir letras (``A``, ``B``, ``1``) e barras de escala ao corpo.
  - Proteção total do interior (``cv2.findContours(..., RETR_EXTERNAL)`` +
    ``cv2.drawContours(..., thickness=cv2.FILLED)``): nenhum ocelo, olho,
    pontilhado ou sombra interna é apagado.
  - *Tight crop* final com margem branca uniforme de ``14px`` (12–16px).
- **Pipeline B — ``photo_or_sem`` (fotografias e microscopia eletrônica SEM):**
  - Não força fundo branco nem binariza o corpo do animal.
  - Recorta margens/faixas externas uniformes de prancha.
  - Detecta letras/barras de escala isoladas nos cantos/bordas externas e
    preenche apenas essas caixas com a mediana da cor de fundo local, sem
    alterar os pixels do espécime.

Suporta ``--rescue-list`` para pular automaticamente ``rejected_filenames`` e
``--recrop-cutoff`` para re-recorte amplo (+50% / +60% no eixo longo, 300 DPI)
dos casos ``CUT_OFF_BODY`` salvando também ``cleaned_quarantine_raw/``.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, deque
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None

try:
    import fitz  # type: ignore  # PyMuPDF
except ImportError:
    fitz = None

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
    index: Dict[str, Path] = {}
    if not images_dir.is_dir():
        return index
    for p in sorted(images_dir.rglob("*.png")):
        if p.is_file():
            index.setdefault(p.name.lower(), p)
    return index


def _index_pdfs(pdf_dir: Optional[Path]) -> Dict[str, Path]:
    index: Dict[str, Path] = {}
    if pdf_dir is None or not pdf_dir.is_dir():
        return index
    for p in sorted(pdf_dir.rglob("*.pdf")):
        if p.is_file():
            index.setdefault(p.name.lower(), p)
    return index


def _load_rescue_sets(rescue_list_path: Optional[Path]) -> Tuple[Set[str], Set[str]]:
    """Retorna ``(rescued_lower, rejected_lower)`` a partir de ``rescue_list.json``."""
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
            rescued = {Path(str(n).strip()).name.lower() for n in data.get("rescued_filenames", []) if str(n).strip()}
            rejected = {Path(str(n).strip()).name.lower() for n in data.get("rejected_filenames", []) if str(n).strip()}
            return rescued, rejected
        except Exception:
            continue
    return set(), set()


def _load_checkpoint_img_lookup(checkpoint_path: Optional[Path]) -> Dict[str, Dict[str, object]]:
    candidates: List[Path] = []
    if checkpoint_path is not None:
        candidates.append(checkpoint_path)
    else:
        candidates.extend([
            Path("remediated_out/checkpoint_vlm_remediated.json"),
            Path("healed_out/checkpoint_vlm_healed.json"),
            Path("work/checkpoint_vlm.json"),
            Path("checkpoint_vlm_remediated.json"),
            Path("checkpoint_vlm.json"),
        ])

    chosen: Optional[Path] = None
    for cand in candidates:
        if cand.is_file():
            chosen = cand
            break
    if chosen is None:
        return {}

    data = json.loads(chosen.read_text(encoding="utf-8"))
    desc_pdf_by_sha: Dict[str, str] = {}
    for dr in data.get("desc_records", []):
        sha = _clean_str(dr.get("pdf_sha256"))
        pf = _clean_str(dr.get("pdf_file"))
        if sha and pf:
            desc_pdf_by_sha[sha] = Path(pf).name

    lookup: Dict[str, Dict[str, object]] = {}
    for rec in data.get("img_records", []):
        fname = Path(_clean_str(rec.get("image_file"))).name.lower()
        if not fname:
            continue
        sha = _clean_str(rec.get("pdf_sha256"))
        pdf_file = _clean_str(rec.get("pdf_file")) or desc_pdf_by_sha.get(sha, "")
        box = rec.get("box_2d_raw")
        page_num = rec.get("page_number")
        if pdf_file and page_num and isinstance(box, list) and len(box) == 4:
            lookup[fname] = {
                "pdf_file": Path(pdf_file).name,
                "page_number": int(page_num),
                "box_2d_raw": [float(v) for v in box],
            }
    return lookup


def _recrop_from_pdf(
    pdf_path: Path,
    page_number: int,
    box_2d_raw: Sequence[float],
    padding_ratio: float = 0.50,
    long_axis_padding: float = 0.60,
    dpi: int = 300,
) -> Optional[np.ndarray]:
    if fitz is None or not pdf_path.is_file():
        return None
    doc = fitz.open(str(pdf_path))
    try:
        idx = int(page_number) - 1
        if idx < 0 or idx >= len(doc):
            return None
        page = doc[idx]
        pix = page.get_pixmap(dpi=int(dpi))
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        w, h = img.size

        y1, x1, y2, x2 = [float(v) / 1000.0 for v in box_2d_raw]
        rx1, ry1 = x1 * w, y1 * h
        rx2, ry2 = x2 * w, y2 * h
        if rx2 <= rx1 or ry2 <= ry1:
            return None

        bw = rx2 - rx1
        bh = ry2 - ry1
        if bw >= bh:
            pad_x = bw * float(long_axis_padding)
            pad_y = bh * float(padding_ratio)
        else:
            pad_x = bw * float(padding_ratio)
            pad_y = bh * float(long_axis_padding)

        nx1 = max(0, int(round(rx1 - pad_x)))
        ny1 = max(0, int(round(ry1 - pad_y)))
        nx2 = min(w, int(round(rx2 + pad_x)))
        ny2 = min(h, int(round(ry2 + pad_y)))
        if (nx2 - nx1) < 20 or (ny2 - ny1) < 20:
            return None

        return np.array(img.crop((nx1, ny1, nx2, ny2)), dtype=np.uint8)
    finally:
        doc.close()


def _detect_modality(rgb: np.ndarray) -> str:
    """Classifica automaticamente em ``photo_or_sem`` ou ``line_drawing``."""
    arr = rgb.astype(np.float32)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    median_luma = float(np.median(gray))
    dark_ratio = float(np.mean(gray < 100.0))
    if median_luma < 145.0 or dark_ratio > 0.35:
        return "photo_or_sem"

    # Fotos coloridas com fundo contínuo (ex.: espécime em estereomicroscópio)
    c_max = arr.max(axis=2)
    c_min = arr.min(axis=2)
    sat = np.where(c_max > 0, (c_max - c_min) / np.maximum(c_max, 1.0), 0.0)
    mean_sat = float(np.mean(sat))
    midtone_ratio = float(np.mean((gray > 60.0) & (gray < 215.0)))
    if mean_sat > 0.14 and midtone_ratio > 0.22:
        return "photo_or_sem"
    return "line_drawing"


def _otsu_threshold(gray: np.ndarray) -> int:
    if cv2 is not None:
        thr, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return int(min(max(thr, 110), 228))
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    total = gray.size
    sum_total = float(np.dot(np.arange(256), hist))
    sum_bg = 0.0
    w_bg = 0
    max_var = -1.0
    best_thr = 200
    for t in range(256):
        w_bg += int(hist[t])
        if w_bg == 0:
            continue
        w_fg = total - w_bg
        if w_fg == 0:
            break
        sum_bg += float(t * hist[t])
        var_between = w_bg * w_fg * ((sum_bg / w_bg) - ((sum_total - sum_bg) / w_fg)) ** 2
        if var_between > max_var:
            max_var = var_between
            best_thr = t
    return int(min(max(best_thr, 110), 228))


def _connected_components_fallback(mask: np.ndarray) -> Tuple[int, np.ndarray, np.ndarray]:
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    stats_list: List[List[int]] = [[0, 0, w, h, int(np.sum(mask == 0))]]
    cur_label = 0
    for y in range(h):
        for x in range(w):
            if mask[y, x] == 0 or labels[y, x] != 0:
                continue
            cur_label += 1
            q = deque([(y, x)])
            labels[y, x] = cur_label
            min_x = max_x = x
            min_y = max_y = y
            area = 0
            while q:
                cy, cx = q.popleft()
                area += 1
                if cx < min_x:
                    min_x = cx
                if cx > max_x:
                    max_x = cx
                if cy < min_y:
                    min_y = cy
                if cy > max_y:
                    max_y = cy
                for ny in range(max(0, cy - 1), min(h, cy + 2)):
                    for nx in range(max(0, cx - 1), min(w, cx + 2)):
                        if mask[ny, nx] != 0 and labels[ny, nx] == 0:
                            labels[ny, nx] = cur_label
                            q.append((ny, nx))
            stats_list.append([min_x, min_y, max_x - min_x + 1, max_y - min_y + 1, area])
    return cur_label + 1, labels, np.array(stats_list, dtype=np.int32)


def _connected_components(mask: np.ndarray) -> Tuple[int, np.ndarray, np.ndarray]:
    if cv2 is not None:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        return int(num_labels), labels, stats
    return _connected_components_fallback(mask)


def _gentle_background_normalize(rgb: np.ndarray) -> np.ndarray:
    """Normalização suave de fundo amarelado preservando ocelos e degradês."""
    arr = rgb.astype(np.float32)
    bg = np.percentile(arr, 94, axis=(0, 1))
    bg = np.clip(bg, 175.0, 255.0)
    scale = np.clip(255.0 / bg, 1.0, 1.45)
    return np.clip(arr * scale, 0.0, 255.0).astype(np.uint8)


def _remove_bars_and_corner_text_from_mask(ink_mask: np.ndarray) -> Tuple[np.ndarray, int, int]:
    """Remove barras de escala (AR >= 12) e letras isoladas nos cantos/margens na máscara."""
    h, w = ink_mask.shape
    num_labels, labels, stats = _connected_components(ink_mask)
    if num_labels <= 1:
        return ink_mask, 0, 0

    comp_areas = stats[1:, 4]
    max_area = int(comp_areas.max()) if comp_areas.size else 0
    band_y = max(14, int(h * 0.22))
    band_x = max(14, int(w * 0.22))
    corner_y = max(18, int(h * 0.25))
    corner_x = max(18, int(w * 0.25))

    bar_ids: List[int] = []
    letter_ids: List[int] = []
    for lbl in range(1, num_labels):
        x, y, bw, bh, area = [int(v) for v in stats[lbl]]
        if bw <= 0 or bh <= 0 or area < 4:
            continue
        is_horiz_bar = bw >= 12 * bh and bw >= max(30, int(w * 0.07))
        is_vert_bar = bh >= 12 * bw and bh >= max(30, int(h * 0.07))
        in_border_band = (
            (y + bh) <= band_y or y >= (h - band_y) or (x + bw) <= band_x or x >= (w - band_x)
        )
        if (is_horiz_bar or is_vert_bar) and in_border_band:
            bar_ids.append(lbl)
            continue

        # Pequenos componentes de texto/letras isolados nos cantos ou margens extremas
        in_corner = (
            (x + bw <= corner_x or x >= w - corner_x)
            and (y + bh <= corner_y or y >= h - corner_y)
        )
        in_tight_margin = (
            (y + bh) <= max(12, int(h * 0.12))
            or y >= (h - max(12, int(h * 0.12)))
            or (x + bw) <= max(12, int(w * 0.12))
            or x >= (w - max(12, int(w * 0.12)))
        )
        is_small_glyph = (
            area <= max(650, int(max_area * 0.025))
            and max(bw, bh) <= max(48, int(min(h, w) * 0.14))
        )
        if is_small_glyph and (in_corner or in_tight_margin):
            letter_ids.append(lbl)

    if not bar_ids and not letter_ids:
        return ink_mask, 0, 0
    out = ink_mask.copy()
    if bar_ids:
        out[np.isin(labels, bar_ids)] = 0
    if letter_ids:
        out[np.isin(labels, letter_ids)] = 0
    return out, len(bar_ids), len(letter_ids)


def _tight_crop_by_mask(rgb: np.ndarray, mask: np.ndarray, margin_px: int = 14) -> np.ndarray:
    ys, xs = np.where(mask > 0)
    if xs.size == 0 or ys.size == 0:
        return rgb
    h, w = mask.shape
    m = max(0, int(margin_px))
    return rgb[max(0, int(ys.min()) - m) : min(h, int(ys.max()) + 1 + m), max(0, int(xs.min()) - m) : min(w, int(xs.max()) + 1 + m)]


def _classify_junk_or_text(rgb: np.ndarray) -> str:
    """Filtro determinístico pré-limpeza para detectar página em branco, bloco de texto ou tabela."""
    arr = rgb.astype(np.float32)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    h, w = gray.shape
    if h < 16 or w < 16:
        return "SUSPECT_TINY_OR_BLANK"

    std_all = float(np.std(gray))
    mean_all = float(np.mean(gray))
    ink_ratio = float(np.mean(gray < 215.0))
    if std_all < 6.0 and (mean_all > 240.0 or ink_ratio < 0.004):
        return "SUSPECT_BLANK_PAGE"

    # Só aplica heurística de bloco de texto/tabela em fundos claros (evita falsos positivos em SEM escuro)
    if float(np.median(gray)) < 160.0 or cv2 is None:
        return "OK"

    gray_u8 = gray.astype(np.uint8)
    _, bin_inv = cv2.threshold(gray_u8, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(bin_inv, connectivity=8)
    if num_labels <= 1:
        return "SUSPECT_BLANK_PAGE"

    small_glyphs = 0
    glyph_heights: List[int] = []
    max_comp_area = int(stats[1:, 4].max()) if num_labels > 1 else 0
    for lbl in range(1, num_labels):
        _, _, bw, bh, area = [int(v) for v in stats[lbl]]
        if area < 4:
            continue
        if 6 <= bh <= 34 and 2 <= bw <= 65 and area <= 500:
            small_glyphs += 1
            glyph_heights.append(bh)

    # Muitos caracteres pequenos de altura uniforme sem um grande corpo de espécime = bloco de texto
    if small_glyphs >= 35 and max_comp_area < (h * w * 0.04):
        med_gh = float(np.median(glyph_heights))
        if med_gh > 0 and float(np.std(glyph_heights)) / med_gh < 0.65:
            return "SUSPECT_TEXT_BLOCK"

    # Grade de tabela: múltiplas linhas horizontais e verticais longas cruzando a imagem
    horiz_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, w // 4), 1))
    vert_k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(25, h // 4)))
    h_lines = cv2.morphologyEx(bin_inv, cv2.MORPH_OPEN, horiz_k)
    v_lines = cv2.morphologyEx(bin_inv, cv2.MORPH_OPEN, vert_k)
    h_cov = float(np.mean(h_lines > 0))
    v_cov = float(np.mean(v_lines > 0))
    if h_cov > 0.015 and v_cov > 0.015:
        return "SUSPECT_TABLE_GRID"

    return "OK"


def _clean_line_drawing(
    rgb: np.ndarray,
    kernel_size: int = 9,
    crop_margin_px: int = 14,
) -> Dict[str, object]:
    """Pipeline A (line_drawing): fechamento auxiliar 9x9, união estrutural e preservação interna absoluta.

    Regras estritas:
    - O fechamento morfológico ocorre APENAS em uma cópia de máscara (nunca altera pixels originais).
    - Mantém a união de todos os componentes estruturais próximos ao corpo principal
      (antenas, patas, urópodes, cerdas) usando bounding box expandida / convex hull.
    - NUNCA apaga qualquer componente (ocelo, ponto, hachura ou linha curta) que esteja
      dentro ou sobrepondo a máscara/caixa fechada do animal.
    - Apaga SOMENTE:
      (a) letras/números isolados nas margens externas (bem separados do corpo);
      (b) barras de escala retas e isoladas fora da máscara do animal (AR >= 12).
    """
    norm = _gentle_background_normalize(rgb)
    gray_u8 = (0.299 * norm[:, :, 0] + 0.587 * norm[:, :, 1] + 0.114 * norm[:, :, 2]).astype(np.uint8)
    h, w = gray_u8.shape

    thr = max(_otsu_threshold(gray_u8), 210)
    ink_mask = (gray_u8 < thr).astype(np.uint8)

    # Fechamento morfológico auxiliar (APENAS na cópia de máscara) para fechar micro-lacunas de contorno
    k = max(7, int(kernel_size) | 1)
    if cv2 is not None:
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        closed_mask = cv2.morphologyEx(ink_mask, cv2.MORPH_CLOSE, close_kernel, iterations=1)
        num_labels, labels, stats = _connected_components(closed_mask)
    else:
        closed_mask = ink_mask.copy()
        num_labels, labels, stats = _connected_components(closed_mask)

    if num_labels <= 1:
        return {
            "image": norm,
            "mode": "line_drawing",
            "removed_components": 0,
            "removed_bars": 0,
            "removed_letters": 0,
            "removed_pixels": 0,
            "removed_area_pct": 0.0,
        }

    img_cx, img_cy = w / 2.0, h / 2.0
    max_dist = float(np.hypot(img_cx, img_cy)) or 1.0

    # Seleciona o componente principal do corpo (área + centralidade, penalizando linhas de borda/escala)
    main_lbl = 1
    best_score = -1.0
    for lbl in range(1, num_labels):
        x, y, bw, bh, area = [int(v) for v in stats[lbl]]
        if area < 25 or bw <= 0 or bh <= 0:
            continue
        ar = max(bw / float(bh), bh / float(bw))
        if ar >= 12.0 and area < (h * w * 0.08):
            continue
        cx = x + bw / 2.0
        cy = y + bh / 2.0
        dist_norm = float(np.hypot(cx - img_cx, cy - img_cy)) / max_dist
        center_weight = max(0.20, 1.0 - 0.80 * dist_norm)
        fill_ratio = area / float(max(1, bw * bh))
        border_pen = 0.25 if (fill_ratio < 0.03 and (bw >= int(w * 0.88) or bh >= int(h * 0.88))) else 1.0
        score = float(area) * center_weight * border_pen
        if score > best_score:
            best_score = score
            main_lbl = lbl

    mx, my, mbw, mbh, m_area = [int(v) for v in stats[main_lbl]]
    # Caixa do corpo expandida (garante preservação de antenas, patas, urópodes, cerdas e todos os ocelos internos)
    prox_x = max(18, int(mbw * 0.14))
    prox_y = max(18, int(mbh * 0.14))
    animal_x1 = max(0, mx - prox_x)
    animal_y1 = max(0, my - prox_y)
    animal_x2 = min(w, mx + mbw + prox_x)
    animal_y2 = min(h, my + mbh + prox_y)

    # Identifica o contorno fechado do corpo principal + união de componentes estruturais próximos
    keep_labels: List[int] = [main_lbl]
    for lbl in range(1, num_labels):
        if lbl == main_lbl:
            continue
        x, y, bw, bh, area = [int(v) for v in stats[lbl]]
        if area < 2 or bw <= 0 or bh <= 0:
            continue
        ar = max(bw / float(bh), bh / float(bw))
        is_scale_bar = ar >= 12.0 and max(bw, bh) >= max(28, int(min(h, w) * 0.07))
        overlaps_body_box = not (
            (x + bw) < animal_x1 or x > animal_x2 or (y + bh) < animal_y1 or y > animal_y2
        )
        # Regra absoluta: qualquer componente que sobreponha a caixa expandida do animal é preservado,
        # exceto barras de escala isoladas muito finas claramente nas extremidades externas.
        in_outer_strip = (
            (y + bh) <= max(14, int(h * 0.12))
            or y >= (h - max(14, int(h * 0.12)))
            or (x + bw) <= max(14, int(w * 0.12))
            or x >= (w - max(14, int(w * 0.12)))
        )
        if overlaps_body_box and not (is_scale_bar and in_outer_strip):
            keep_labels.append(lbl)

    # Constrói máscara protegida preenchendo os contornos externos de todos os componentes mantidos
    # (garante que 100% do interior — ocelos, olhos, hachuras, pontilhados e depressões — fique intocado).
    union_mask = np.isin(labels, keep_labels).astype(np.uint8)
    mask_protegida = np.zeros((h, w), dtype=np.uint8)
    if cv2 is not None:
        contours, _ = cv2.findContours(union_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(mask_protegida, contours, -1, 255, thickness=cv2.FILLED)
        else:
            mask_protegida[union_mask > 0] = 255
    else:
        mask_protegida[union_mask > 0] = 255

    # Reforça a regra de preservação absoluta: protege toda a área da caixa do corpo principal
    # (ocelos/olhos/pontos nunca são removidos mesmo que estejam isolados dentro da carapaça).
    mask_protegida[my : my + mbh, mx : mx + mbw] = 255

    # Agora inspeciona APENAS os componentes ORIGINAIS fora da máscara protegida:
    # apaga SOMENTE letras/números isolados em margens externas e barras de escala (AR >= 12).
    # Na dúvida, PRESERVA o pixel original.
    orig_num, orig_labels, orig_stats = _connected_components(ink_mask)
    erase_ids: List[int] = []
    removed_bars = 0
    removed_letters = 0

    margin_y = max(18, int(h * 0.22))
    margin_x = max(18, int(w * 0.22))
    corner_y = max(24, int(h * 0.28))
    corner_x = max(24, int(w * 0.28))

    for lbl in range(1, orig_num):
        x, y, bw, bh, area = [int(v) for v in orig_stats[lbl]]
        if bw <= 0 or bh <= 0 or area < 2:
            continue
        # Se qualquer pixel desse componente toca/sobrepõe a máscara protegida do animal -> PRESERVAR
        roi_prot = mask_protegida[y : y + bh, x : x + bw]
        roi_comp = (orig_labels[y : y + bh, x : x + bw] == lbl)
        if np.any(roi_prot[roi_comp] > 0):
            continue

        ar = max(bw / float(bh), bh / float(bw))
        is_scale_bar = ar >= 12.0 and max(bw, bh) >= max(24, int(min(h, w) * 0.06))
        in_outer_margin = (
            (y + bh) <= margin_y
            or y >= (h - margin_y)
            or (x + bw) <= margin_x
            or x >= (w - margin_x)
        )
        in_corner = (
            (x + bw <= corner_x or x >= (w - corner_x))
            and (y + bh <= corner_y or y >= (h - corner_y))
        )
        is_isolated_letter = (
            area <= max(750, int(m_area * 0.03))
            and max(bw, bh) <= max(52, int(min(h, w) * 0.14))
            and (in_outer_margin or in_corner)
        )

        if is_scale_bar:
            erase_ids.append(lbl)
            removed_bars += 1
        elif is_isolated_letter:
            erase_ids.append(lbl)
            removed_letters += 1
        # Caso contrário: na dúvida, PRESERVA o pixel original (não apaga!)

    erase_mask = np.isin(orig_labels, erase_ids) if erase_ids else np.zeros((h, w), dtype=bool)
    # Garantia final: nunca apagar dentro de mask_protegida
    erase_mask[mask_protegida > 0] = False

    ink_ref = (gray_u8 < 220).astype(np.uint8)
    total_ink = int(ink_ref.sum())
    removed_px = int(ink_ref[erase_mask].sum())
    removed_pct = (removed_px / float(total_ink) * 100.0) if total_ink > 0 else 0.0

    cleaned_full = norm.copy()
    cleaned_full[erase_mask] = 255

    # Tight crop usa a união do que sobrou (máscara protegida + traços preservados), nunca cortando apêndices
    final_keep_mask = ((mask_protegida > 0) | ((ink_mask > 0) & (~erase_mask))).astype(np.uint8)
    cleaned = _tight_crop_by_mask(cleaned_full, final_keep_mask, margin_px=crop_margin_px)
    return {
        "image": cleaned,
        "mode": "line_drawing",
        "removed_components": removed_bars + removed_letters,
        "removed_bars": removed_bars,
        "removed_letters": removed_letters,
        "removed_pixels": removed_px,
        "removed_area_pct": round(removed_pct, 2),
    }


def _auto_trim_uniform_plate_borders(rgb: np.ndarray, margin_px: int = 8) -> np.ndarray:
    """Recorta apenas faixas externas uniformes de prancha (sem alterar o espécime)."""
    h, w, _ = rgb.shape
    if h < 40 or w < 40:
        return rgb
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    def _is_uniform_strip(line_vals: np.ndarray) -> bool:
        return float(np.std(line_vals)) < 8.5 and (float(np.mean(line_vals)) > 235.0 or float(np.mean(line_vals)) < 22.0)

    top = 0
    while top < int(h * 0.18) and _is_uniform_strip(gray[top, :]):
        top += 1
    bottom = h - 1
    while bottom > int(h * 0.82) and _is_uniform_strip(gray[bottom, :]):
        bottom -= 1
    left = 0
    while left < int(w * 0.18) and _is_uniform_strip(gray[:, left]):
        left += 1
    right = w - 1
    while right > int(w * 0.82) and _is_uniform_strip(gray[:, right]):
        right -= 1

    y1 = max(0, top - margin_px)
    y2 = min(h, bottom + 1 + margin_px)
    x1 = max(0, left - margin_px)
    x2 = min(w, right + 1 + margin_px)
    if (y2 - y1) < int(h * 0.4) or (x2 - x1) < int(w * 0.4):
        return rgb
    return rgb[y1:y2, x1:x2]


def _clean_photo_or_sem(rgb: np.ndarray) -> Dict[str, object]:
    """Pipeline B (photo_or_sem) — 100% isolado do Pipeline A.

    Detecta barras de escala (retas H/V) e letras/rótulos em cantos e bordas usando
    contraste LOCAL (top-hat / black-hat morfológico), removendo-os com
    ``cv2.inpaint(..., INPAINT_TELEA)`` (ou mediana local no fallback) sem forçar
    fundo branco, sem binarizar e sem tocar no espécime.
    """
    trimmed = _auto_trim_uniform_plate_borders(rgb, margin_px=6)
    out = trimmed.copy()
    h, w, _ = out.shape
    gray_u8 = (0.299 * out[:, :, 0] + 0.587 * out[:, :, 1] + 0.114 * out[:, :, 2]).astype(np.uint8)

    # Faixas de borda e cantos (mais generosas para pegar rótulos levemente afastados do canto)
    corner_x = max(28, int(w * 0.28))
    corner_y = max(28, int(h * 0.28))
    edge_band = max(20, int(min(h, w) * 0.20))

    if cv2 is not None:
        # Contraste local: destaca anotações claras em fundo escuro/degradê (top-hat)
        # e anotações escuras em fundo claro/degradê (black-hat)
        local_k = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 19))
        tophat = cv2.morphologyEx(gray_u8, cv2.MORPH_TOPHAT, local_k)
        blackhat = cv2.morphologyEx(gray_u8, cv2.MORPH_BLACKHAT, local_k)
        local_resp = cv2.max(tophat, blackhat)

        thr_local = max(48, int(np.percentile(local_resp, 96)))
        annot_mask = (local_resp >= thr_local).astype(np.uint8) * 255
    else:
        median_bg = float(np.median(gray_u8))
        if median_bg < 145.0:
            annot_mask = (gray_u8 > max(205.0, median_bg + 65.0)).astype(np.uint8) * 255
        else:
            annot_mask = (gray_u8 < min(55.0, median_bg - 85.0)).astype(np.uint8) * 255

    num_labels, _, stats = _connected_components((annot_mask > 0).astype(np.uint8))
    inpaint_mask = np.zeros((h, w), dtype=np.uint8)

    removed_bars = 0
    removed_letters = 0
    removed_px = 0

    for lbl in range(1, num_labels):
        x, y, bw, bh, area = [int(v) for v in stats[lbl]]
        if area < 8 or bw <= 0 or bh <= 0:
            continue

        # Ignora componentes enormes que possam ser parte do espécime
        if area > int(h * w * 0.04):
            continue

        in_corner = (
            (x + bw <= corner_x or x >= (w - corner_x))
            and (y + bh <= corner_y or y >= (h - corner_y))
        )
        in_edge = (
            (y + bh) <= edge_band
            or y >= (h - edge_band)
            or (x + bw) <= edge_band
            or x >= (w - edge_band)
        )
        ar = max(bw / float(bh), bh / float(bw))
        is_scale_bar = ar >= 10.0 and max(bw, bh) >= max(24, int(min(h, w) * 0.08))
        is_letter = (
            area <= 1400
            and max(bw, bh) <= max(54, int(min(h, w) * 0.14))
            and ar < 8.0
        )

        # Remove SOMENTE nas zonas de borda/canto (nunca no interior do espécime)
        if (is_scale_bar and in_edge) or (is_letter and (in_corner or in_edge)):
            # Ignora blocos que avancem demais para o centro da imagem
            cx = x + bw / 2.0
            cy = y + bh / 2.0
            if (0.28 * w < cx < 0.72 * w) and (0.28 * h < cy < 0.72 * h):
                continue
            pad = 2
            x1, y1 = max(0, x - pad), max(0, y - pad)
            x2, y2 = min(w, x + bw + pad), min(h, y + bh + pad)
            inpaint_mask[y1:y2, x1:x2] = 255
            removed_px += area
            if is_scale_bar:
                removed_bars += 1
            else:
                removed_letters += 1

    if removed_px > 0:
        if cv2 is not None:
            bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
            inpainted_bgr = cv2.inpaint(bgr, inpaint_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
            out = cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)
        else:
            # Fallback sem OpenCV: preenchimento pela mediana local da borda
            ys, xs = np.where(inpaint_mask > 0)
            if ys.size > 0:
                rx1, ry1 = max(0, int(xs.min()) - 6), max(0, int(ys.min()) - 6)
                rx2, ry2 = min(w, int(xs.max()) + 6), min(h, int(ys.max()) + 6)
                ring_mask = inpaint_mask[ry1:ry2, rx1:rx2] == 0
                ring_pixels = out[ry1:ry2, rx1:rx2][ring_mask]
                if ring_pixels.size > 0:
                    out[inpaint_mask > 0] = np.median(ring_pixels, axis=0).astype(np.uint8)

    total_px = max(1, h * w)
    return {
        "image": out,
        "mode": "photo_or_sem",
        "removed_components": removed_bars + removed_letters,
        "removed_bars": removed_bars,
        "removed_letters": removed_letters,
        "removed_pixels": removed_px,
        "removed_area_pct": round(removed_px / float(total_px) * 100.0, 2),
    }


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Limpeza corretiva não-generativa com dois pipelines (line_drawing vs. photo_or_sem)."
    )
    parser.add_argument("--report-csv", type=Path, default=Path("visual_gate_out/visual_gate_report.csv"))
    parser.add_argument("--images-dir", type=Path, default=Path("work/imgs"))
    parser.add_argument("--output-dir", type=Path, default=Path("visual_gate_out/cleaned_quarantine"))
    parser.add_argument("--raw-recrop-dir", type=Path, default=Path("visual_gate_out/cleaned_quarantine_raw"))
    parser.add_argument("--rescue-list", type=Path, default=None, help="Opcional: rescue_list.json (pula rejected_filenames e inclui rescued_filenames).")
    parser.add_argument("--include-all", action="store_true")
    parser.add_argument("--kernel-size", type=int, default=9, help="Kernel morfológico auxiliar (cópia de máscara) para line_drawing (padrão: 9).")
    parser.add_argument("--crop-margin-px", type=int, default=14, help="Margem branca final do tight crop (12–16px).")
    parser.add_argument("--recrop-cutoff", action="store_true")
    parser.add_argument(
        "--generous-raw-only",
        action="store_true",
        help="Re-extrai TODAS as pendentes do PDF (300 DPI) com margem ampla e ZERO tight crop / limpeza destrutiva (acabamento manual no pincel).",
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--pdf-dir", type=Path, default=Path("work/pdfs"))
    parser.add_argument("--recrop-padding", type=float, default=0.65)
    parser.add_argument("--recrop-long-axis-padding", type=float, default=0.80)
    parser.add_argument("--recrop-dpi", type=int, default=300)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    rows = _read_csv(args.report_csv)
    image_index = _index_local_images(args.images_dir)
    rescued_lower, rejected_lower = _load_rescue_sets(args.rescue_list)
    recoverable: Set[str] = set(DEFAULT_RECOVERABLE_VERDICTS)

    # Remove permanentemente da pasta de saída qualquer arquivo já em rejected_filenames
    purged_rejected = 0
    if not args.dry_run and rejected_lower:
        for out_dir in (args.output_dir, args.raw_recrop_dir):
            if not out_dir.is_dir():
                continue
            for p in list(out_dir.glob("*.png")):
                if p.name.lower() in rejected_lower:
                    p.unlink(missing_ok=True)
                    purged_rejected += 1

    ckpt_lookup: Dict[str, Dict[str, object]] = {}
    pdf_index: Dict[str, Path] = {}
    if args.recrop_cutoff or args.generous_raw_only:
        ckpt_lookup = _load_checkpoint_img_lookup(args.checkpoint)
        pdf_index = _index_pdfs(args.pdf_dir)

    seen: Set[str] = set()
    targets: List[Tuple[str, str, Path]] = []
    skipped_rescued = 0
    skipped_rejected = 0
    missing = 0
    for row in rows:
        status = _clean_str(row.get("final_status")).upper()
        verdict = _clean_str(row.get("final_verdict")).upper() or "UNKNOWN"
        fname = Path(_clean_str(row.get("image_file"))).name
        if not fname:
            continue
        low = fname.lower()
        if low in seen:
            continue

        # Trava de segurança: nunca reprocessar arquivos já aprovados (rescued) ou descartados (rejected)
        if low in rescued_lower:
            skipped_rescued += 1
            seen.add(low)
            continue
        if low in rejected_lower:
            skipped_rejected += 1
            seen.add(low)
            continue

        if status != "REJECT":
            continue
        if not args.include_all and verdict not in recoverable:
            continue

        src = image_index.get(low)
        if src is None:
            missing += 1
            seen.add(low)
            continue
        seen.add(low)
        targets.append((fname, verdict, src))

    engine = f"OpenCV {cv2.__version__}" if cv2 is not None else "NumPy fallback"
    mode_desc = (
        f"GENEROUS_RAW_ONLY (+{int(args.recrop_padding*100)}% / +{int(args.recrop_long_axis_padding*100)}% eixo longo, {args.recrop_dpi} DPI, ZERO tight crop)"
        if args.generous_raw_only
        else f"Pipeline A/B | kernel={args.kernel_size} | margin={args.crop_margin_px}px"
    )
    print(
        f"🧼 Modo ativo: {mode_desc} | {len(targets)} PNG(s) pendentes | "
        f"pulados (rescued_filenames): {skipped_rescued} | "
        f"pulados (rejected_filenames): {skipped_rejected} | "
        f"purgados da saída: {purged_rejected} | motor: {engine}"
    )

    report_out: List[Dict[str, object]] = []
    modes: Counter[str] = Counter()
    junk_counts: Counter[str] = Counter()
    recrop_status_counts: Counter[str] = Counter()
    bars_by_mode: Counter[str] = Counter()
    letters_by_mode: Counter[str] = Counter()
    total_comps = 0
    total_bars = 0
    total_letters = 0
    total_pixels = 0

    for idx, (fname, verdict, src) in enumerate(targets, 1):
        with Image.open(src) as im_orig:
            orig_size_str = f"{im_orig.size[0]}x{im_orig.size[1]}"
            orig_rgb = np.array(im_orig.convert("RGB"), dtype=np.uint8)

        recropped = False
        recrop_status = "N/A"
        raw_recrop_size = ""
        rgb_in = orig_rgb

        should_recrop = args.generous_raw_only or (args.recrop_cutoff and verdict == "CUT_OFF_BODY")
        if should_recrop:
            meta = ckpt_lookup.get(fname.lower())
            if not meta:
                recrop_status = "RECROP_SKIP_NOT_IN_CHECKPOINT"
                print(f"  ⚠️ RECROP_SKIP_NOT_IN_CHECKPOINT | {fname}")
            else:
                pdf_name = str(meta["pdf_file"])
                pdf_path = pdf_index.get(pdf_name.lower())
                if pdf_path is None:
                    recrop_status = "RECROP_SKIP_PDF_MISSING"
                    print(f"  ⚠️ RECROP_SKIP_PDF_MISSING | {fname} | pdf={pdf_name}")
                else:
                    recrop_arr = _recrop_from_pdf(
                        pdf_path=pdf_path,
                        page_number=int(meta["page_number"]),
                        box_2d_raw=meta["box_2d_raw"],  # type: ignore[arg-type]
                        padding_ratio=args.recrop_padding,
                        long_axis_padding=args.recrop_long_axis_padding,
                        dpi=args.recrop_dpi,
                    )
                    if recrop_arr is not None:
                        rgb_in = recrop_arr
                        recropped = True
                        recrop_status = "RECROP_OK"
                        raw_recrop_size = f"{recrop_arr.shape[1]}x{recrop_arr.shape[0]}"
                        if not args.dry_run and (args.generous_raw_only or verdict == "CUT_OFF_BODY"):
                            args.raw_recrop_dir.mkdir(parents=True, exist_ok=True)
                            Image.fromarray(recrop_arr, mode="RGB").save(
                                args.raw_recrop_dir / fname, format="PNG", optimize=True
                            )
                    else:
                        recrop_status = "RECROP_SKIP_RENDER_ERROR"
            recrop_status_counts[recrop_status] += 1

        # Filtro determinístico pré-limpeza (bloco de texto / tabela / página em branco)
        junk_flag = _classify_junk_or_text(rgb_in)
        junk_counts[junk_flag] += 1

        modality = _detect_modality(rgb_in)
        if args.generous_raw_only:
            # ZERO tight crop, ZERO limpeza destrutiva: preserva 100% dos pixels para acabamento no pincel
            res = {
                "image": rgb_in,
                "mode": f"{modality}_raw_generous",
                "removed_components": 0,
                "removed_bars": 0,
                "removed_letters": 0,
                "removed_pixels": 0,
                "removed_area_pct": 0.0,
            }
        elif modality == "photo_or_sem":
            res = _clean_photo_or_sem(rgb_in)
        else:
            res = _clean_line_drawing(rgb_in, kernel_size=args.kernel_size, crop_margin_px=args.crop_margin_px)

        cleaned: np.ndarray = res["image"]  # type: ignore[assignment]
        clean_size_str = f"{cleaned.shape[1]}x{cleaned.shape[0]}"
        dst = args.output_dir / fname
        if not args.dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(cleaned, mode="RGB").save(dst, format="PNG", optimize=True)

        mode = str(res["mode"])
        modes[mode] += 1
        r_bars = int(res["removed_bars"])
        r_letters = int(res["removed_letters"])
        bars_by_mode[mode] += r_bars
        letters_by_mode[mode] += r_letters
        total_comps += int(res["removed_components"])
        total_bars += r_bars
        total_letters += r_letters
        total_pixels += int(res["removed_pixels"])

        if args.recrop_cutoff and verdict == "CUT_OFF_BODY" and recrop_status == "RECROP_OK":
            print(
                f"  ✅ RECROP_OK | {fname} | {mode} | old={orig_size_str} -> raw={raw_recrop_size} -> clean={clean_size_str}"
            )

        report_out.append({
            "image_file": fname,
            "verdict": verdict,
            "mode": mode,
            "junk_flag": junk_flag,
            "is_rescued": "SIM" if fname.lower() in rescued_lower else "NÃO",
            "recropped_cutoff": "SIM" if recropped else "NÃO",
            "recrop_status": recrop_status,
            "orig_size": orig_size_str,
            "raw_recrop_size": raw_recrop_size,
            "removed_components": res["removed_components"],
            "removed_bars": r_bars,
            "removed_letters": r_letters,
            "removed_pixels": res["removed_pixels"],
            "removed_area_pct": res["removed_area_pct"],
            "output_size": clean_size_str,
            "output_path": str(dst),
        })
        if idx % 50 == 0 or idx == len(targets):
            print(f"  Progresso: {idx}/{len(targets)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_out = args.output_dir / "cleaning_report.csv"
    with csv_out.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "image_file",
                "verdict",
                "mode",
                "junk_flag",
                "is_rescued",
                "recropped_cutoff",
                "recrop_status",
                "orig_size",
                "raw_recrop_size",
                "removed_components",
                "removed_bars",
                "removed_letters",
                "removed_pixels",
                "removed_area_pct",
                "output_size",
                "output_path",
            ],
        )
        writer.writeheader()
        writer.writerows(report_out)

    print("=" * 68)
    print("LIMPEZA A/B CONCLUÍDA (0 CHAMADAS GEMINI)")
    print("=" * 68)
    print(f"Processadas: {len(targets)} | Puladas (aprovadas): {skipped_rescued} | Puladas (descartadas): {skipped_rejected} | Purgadas da saída: {purged_rejected}")
    print(f"Modalidades: line_drawing={modes['line_drawing']} | photo_or_sem={modes['photo_or_sem']}")
    print(f"Filtro texto/lixo: {dict(junk_counts)}")
    if args.recrop_cutoff:
        print(f"Status CUT_OFF_BODY: {dict(recrop_status_counts)}")
    print(f"Pipeline A (line_drawing): barras={bars_by_mode['line_drawing']} | letras={letters_by_mode['line_drawing']} (preservação interna ATIVA)")
    print(f"Pipeline B (photo_or_sem): barras={bars_by_mode['photo_or_sem']} | letras={letters_by_mode['photo_or_sem']} (cv2.inpaint TELEA)")
    print(f"Total de componentes removidos:   {total_comps}")
    print(f"Total de pixels removidos:        {total_pixels:,}")
    print(f"Relatório: {csv_out}")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
