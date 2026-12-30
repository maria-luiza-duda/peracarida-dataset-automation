#!/usr/bin/env python3
"""Limpeza decisiva com proteção total do interior + re-crop cirúrgico de CUT_OFF_BODY.

Executa localmente com **0 chamadas à API do Gemini** e custo $0. Nunca
sobrescreve os arquivos originais: salva as versões limpas em ``--output-dir``
(padrão: ``visual_gate_out/cleaned_quarantine/``).

Pipeline determinístico (sem reconstrução generativa):
1. **Re-recorte cirúrgico (``--recrop-cutoff``):** para PNGs com veredito
   ``CUT_OFF_BODY``, localiza PDF/página/``box_2d_raw`` no checkpoint, abre
   apenas esses PDFs com PyMuPDF (``fitz``), expande a bounding box (+25% na
   largura e altura, limitado às bordas da página) e renderiza em 300 DPI.
2. **SEM / fundos escuros intencionais:** detecta e preserva os tons sem
   binarizar nem apagar bordas.
3. **Normalização suave de fundo:** clareia apenas papel amarelado/sujo com
   ganho leve, sem threshold agressivo nem binarização que apague degradês,
   hachuras, pontilhados ou ocelos.
4. **Proteção total do interior (``mask_protegida``):**
   - Cria máscara binária temporária (Otsu) apenas para achar o contorno externo.
   - Remove barras de escala finas periféricas (AR > 15) apenas na máscara.
   - Aplica fechamento/dilatação morfológica moderada apenas na máscara.
   - Usa ``cv2.findContours(..., RETR_EXTERNAL, CHAIN_APPROX_SIMPLE)`` e preenche
     o contorno principal com ``cv2.drawContours(..., thickness=cv2.FILLED)``.
   - **Trava obrigatória:** dentro de ``mask_protegida``, **nenhum pixel** é
     apagado (olhos/ocelos, sombreamento, relevo e depressões permanecem
     100% intactos). Fora de ``mask_protegida``, pinta de branco puro ``(255,255,255)``.
5. *Tight crop* final ao redor de ``mask_protegida`` com margem branca de ``16px``.

Exemplos de uso:
    python -u clean_quarantine_images.py \
      --report-csv visual_gate_out/visual_gate_report.csv \
      --images-dir _dataset_vlm/imagens \
      --output-dir visual_gate_out/cleaned_quarantine \
      --recrop-cutoff \
      --checkpoint remediated_out/checkpoint_vlm_remediated.json \
      --pdf-dir work/pdfs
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


def _load_checkpoint_img_lookup(checkpoint_path: Optional[Path]) -> Dict[str, Dict[str, object]]:
    """Mapeia ``nome_png_lower -> {pdf_file, page_number, box_2d_raw}``."""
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
    """Reabre o PDF original, expande a bbox (+50% cada lado / +60% no eixo longo) e renderiza em RGB."""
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

        crop = img.crop((nx1, ny1, nx2, ny2))
        return np.array(crop, dtype=np.uint8)
    finally:
        doc.close()


def _is_dark_or_sem(gray: np.ndarray) -> bool:
    """Detecta fotos SEM ou recortes com fundo escuro intencional."""
    median_luma = float(np.median(gray))
    dark_ratio = float(np.mean(gray < 100))
    return median_luma < 145.0 or dark_ratio > 0.35


def _gentle_sem_preserve(rgb: np.ndarray) -> np.ndarray:
    """Preserva tons de micrografia SEM / fundo escuro sem binarizar."""
    arr = rgb.astype(np.float32)
    p2 = float(np.percentile(arr, 2))
    p98 = float(np.percentile(arr, 98))
    if p98 - p2 < 20.0 or (p2 <= 10.0 and p98 >= 245.0):
        return rgb.copy()
    stretched = np.clip((arr - p2) * (255.0 / (p98 - p2)), 0.0, 255.0)
    return np.clip(0.75 * arr + 0.25 * stretched, 0.0, 255.0).astype(np.uint8)


def _gentle_background_normalize(rgb: np.ndarray) -> np.ndarray:
    """Normalização MUITO suave apenas do fundo amarelado, preservando degradê/ocelos."""
    arr = rgb.astype(np.float32)
    bg = np.percentile(arr, 94, axis=(0, 1))
    bg = np.clip(bg, 175.0, 255.0)
    scale = np.clip(255.0 / bg, 1.0, 1.45)
    # Sem threshold agressivo que coma pontilhados, sombras ou ocelos internos
    return np.clip(arr * scale, 0.0, 255.0).astype(np.uint8)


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


def _strip_peripheral_scale_bars_from_mask(ink_mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """Remove retas longas e finas (AR > 15) apenas na máscara temporária."""
    h, w = ink_mask.shape
    num_labels, labels, stats = _connected_components(ink_mask)
    if num_labels <= 1:
        return ink_mask, 0

    band_y = max(12, int(h * 0.22))
    band_x = max(12, int(w * 0.22))
    remove_ids: List[int] = []
    for lbl in range(1, num_labels):
        x, y, bw, bh, _ = [int(v) for v in stats[lbl]]
        if bw <= 0 or bh <= 0:
            continue
        is_horiz = bw >= 15 * bh and bw >= max(35, int(w * 0.08))
        is_vert = bh >= 15 * bw and bh >= max(35, int(h * 0.08))
        if not (is_horiz or is_vert):
            continue
        if (y + bh) <= band_y or y >= (h - band_y) or (x + bw) <= band_x or x >= (w - band_x):
            remove_ids.append(lbl)

    if not remove_ids:
        return ink_mask, 0
    out = ink_mask.copy()
    out[np.isin(labels, remove_ids)] = 0
    return out, len(remove_ids)


def _build_protected_interior_mask(
    gray: np.ndarray,
    kernel_size: int = 7,
) -> Tuple[np.ndarray, int, int]:
    """Constrói ``mask_protegida`` (contorno externo preenchido com RETR_EXTERNAL).

    Retorna ``(mask_protegida_uint8, removed_bars, other_components_count)``.
    Dentro de ``mask_protegida == 255``, nenhum pixel do animal pode ser apagado.
    """
    h, w = gray.shape
    thr = max(_otsu_threshold(gray), 210)
    ink_mask = (gray < thr).astype(np.uint8)
    ink_no_bars, removed_bars = _strip_peripheral_scale_bars_from_mask(ink_mask)

    k = max(3, int(kernel_size) | 1)
    if cv2 is not None:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        closed = cv2.morphologyEx(ink_no_bars, cv2.MORPH_CLOSE, kernel, iterations=1)
        dil_k = max(3, (k - 2) | 1)
        dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k))
        connected = cv2.dilate(closed, dil_kernel, iterations=1)

        contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return np.full((h, w), 255, dtype=np.uint8), removed_bars, 0

        img_cx, img_cy = w / 2.0, h / 2.0
        max_dist = float(np.hypot(img_cx, img_cy)) or 1.0
        best_idx = 0
        best_score = -1.0
        for idx, cnt in enumerate(contours):
            area = float(cv2.contourArea(cnt))
            if area < 20.0:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            ar = bw / float(max(1, bh))
            if (ar > 20.0 or ar < 0.05) and area < (h * w * 0.08):
                continue
            cx = x + bw / 2.0
            cy = y + bh / 2.0
            dist_norm = float(np.hypot(cx - img_cx, cy - img_cy)) / max_dist
            center_weight = max(0.15, 1.0 - 0.85 * dist_norm)
            fill_ratio = area / float(max(1, bw * bh))
            border_pen = 0.2 if (fill_ratio < 0.04 and (bw >= int(w * 0.85) or bh >= int(h * 0.85))) else 1.0
            score = area * center_weight * border_pen
            if score > best_score:
                best_score = score
                best_idx = idx

        mask_protegida = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(mask_protegida, [contours[best_idx]], -1, 255, thickness=cv2.FILLED)
        other_count = max(0, len(contours) - 1) + removed_bars
        return mask_protegida, removed_bars, other_count

    # Fallback sem OpenCV: mantém maior componente (não ideal, avisa usuário)
    num_labels, labels, stats = _connected_components(ink_no_bars)
    if num_labels <= 1:
        return np.full((h, w), 255, dtype=np.uint8), removed_bars, 0
    areas = stats[1:, 4]
    main_lbl = int(np.argmax(areas)) + 1
    mask_protegida = ((labels == main_lbl).astype(np.uint8)) * 255
    other_count = max(0, num_labels - 2) + removed_bars
    return mask_protegida, removed_bars, other_count


def _tight_crop_by_mask(rgb: np.ndarray, mask_protegida: np.ndarray, margin_px: int = 16) -> np.ndarray:
    """Recorta o branco excedente usando ``mask_protegida`` com margem limpa."""
    ys, xs = np.where(mask_protegida > 0)
    if xs.size == 0 or ys.size == 0:
        return rgb
    h, w = mask_protegida.shape
    m = max(0, int(margin_px))
    x1 = max(0, int(xs.min()) - m)
    y1 = max(0, int(ys.min()) - m)
    x2 = min(w, int(xs.max()) + 1 + m)
    y2 = min(h, int(ys.max()) + 1 + m)
    return rgb[y1:y2, x1:x2]


def clean_array_preserve_interior(
    rgb: np.ndarray,
    kernel_size: int = 7,
    crop_margin_px: int = 16,
) -> Tuple[np.ndarray, str, int, int, int, float]:
    """Limpa apenas fora de ``mask_protegida`` mantendo o interior 100% intacto."""
    gray_orig = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    if _is_dark_or_sem(gray_orig):
        return _gentle_sem_preserve(rgb), "sem_preserved", 0, 0, 0, 0.0

    # Normalização suave: preserva ocelos, pontilhados, hachuras e degradês
    norm = _gentle_background_normalize(rgb)
    gray_u8 = (0.299 * norm[:, :, 0] + 0.587 * norm[:, :, 1] + 0.114 * norm[:, :, 2]).astype(np.uint8)
    mask_protegida, removed_bars, other_comps = _build_protected_interior_mask(gray_u8, kernel_size=kernel_size)

    # Trava obrigatória: fora de mask_protegida -> branco puro; dentro -> tons originais suaves
    ink_ref = (gray_u8 < 220).astype(np.uint8)
    total_ink_before = int(ink_ref.sum())
    outside = mask_protegida == 0
    removed_pixels = int(ink_ref[outside].sum())
    removed_pct = (removed_pixels / float(total_ink_before) * 100.0) if total_ink_before > 0 else 0.0

    cleaned_full = norm.copy()
    cleaned_full[outside] = 255
    cleaned = _tight_crop_by_mask(cleaned_full, mask_protegida, margin_px=crop_margin_px)
    return cleaned, "cleaned_interior_protected", other_comps, removed_bars, removed_pixels, removed_pct


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Limpeza decisiva com proteção total do interior (RETR_EXTERNAL+FILLED) e re-crop cirúrgico de CUT_OFF_BODY."
    )
    parser.add_argument("--report-csv", type=Path, default=Path("visual_gate_out/visual_gate_report.csv"))
    parser.add_argument("--images-dir", type=Path, default=Path("work/imgs"))
    parser.add_argument("--output-dir", type=Path, default=Path("visual_gate_out/cleaned_quarantine"))
    parser.add_argument("--raw-recrop-dir", type=Path, default=Path("visual_gate_out/cleaned_quarantine_raw"), help="Pasta onde os re-crops brutos (sem máscara OpenCV) de CUT_OFF_BODY são salvos.")
    parser.add_argument("--include-all", action="store_true", help="Inclui todos os REJECT (inclusive NON_WHOLE_BODY_LABEL).")
    parser.add_argument("--kernel-size", type=int, default=7, help="Kernel morfológico (ex.: 5, 7 ou 9).")
    parser.add_argument("--crop-margin-px", type=int, default=16, help="Margem branca final do tight crop (12–20px).")
    parser.add_argument("--recrop-cutoff", action="store_true", help="Reabre apenas os PDFs de CUT_OFF_BODY e re-recorta com padding amplo adaptativo.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint JSON (com img_records e box_2d_raw) para --recrop-cutoff.")
    parser.add_argument("--pdf-dir", type=Path, default=Path("work/pdfs"), help="Pasta com os PDFs originais para --recrop-cutoff.")
    parser.add_argument("--recrop-padding", type=float, default=0.50, help="Padding extra em cada lado no eixo curto (padrão: 0.50 = +50%%).")
    parser.add_argument("--recrop-long-axis-padding", type=float, default=0.60, help="Padding extra em cada lado no eixo mais longo (padrão: 0.60 = +60%%).")
    parser.add_argument("--recrop-dpi", type=int, default=300, help="Resolução de renderização no re-crop (padrão: 300 DPI).")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    rows = _read_csv(args.report_csv)
    image_index = _index_local_images(args.images_dir)
    recoverable: Set[str] = set(DEFAULT_RECOVERABLE_VERDICTS)

    ckpt_lookup: Dict[str, Dict[str, object]] = {}
    pdf_index: Dict[str, Path] = {}
    if args.recrop_cutoff:
        ckpt_lookup = _load_checkpoint_img_lookup(args.checkpoint)
        pdf_index = _index_pdfs(args.pdf_dir)
        print(
            f"🔎 Re-crop CUT_OFF_BODY ativo: {len(ckpt_lookup)} registros no checkpoint | "
            f"{len(pdf_index)} PDFs em {args.pdf_dir} | "
            f"padding=+{int(args.recrop_padding * 100)}% / +{int(args.recrop_long_axis_padding * 100)}% eixo longo | "
            f"raw_out={args.raw_recrop_dir}"
        )

    seen: Set[str] = set()
    targets: List[Tuple[str, str, Path]] = []
    missing = 0
    for row in rows:
        status = _clean_str(row.get("final_status")).upper()
        verdict = _clean_str(row.get("final_verdict")).upper() or "UNKNOWN"
        if status != "REJECT":
            continue
        if not args.include_all and verdict not in recoverable:
            continue
        fname = Path(_clean_str(row.get("image_file"))).name
        if not fname or fname.lower() in seen:
            continue
        seen.add(fname.lower())
        src = image_index.get(fname.lower())
        if src is None:
            missing += 1
            continue
        targets.append((fname, verdict, src))

    engine = f"OpenCV {cv2.__version__}" if cv2 is not None else "NumPy fallback"
    print(
        f"🧼 Limpeza com proteção total do interior: {len(targets)} PNG(s) | motor: {engine} "
        f"| kernel={args.kernel_size} | margin={args.crop_margin_px}px | ausentes: {missing}"
    )

    report_out: List[Dict[str, object]] = []
    modes: Counter[str] = Counter()
    recrop_status_counts: Counter[str] = Counter()
    total_comps = 0
    total_bars = 0
    total_pixels = 0
    total_pct = 0.0
    cleaned_count = 0
    recropped_count = 0

    for idx, (fname, verdict, src) in enumerate(targets, 1):
        with Image.open(src) as im_orig:
            orig_w, orig_h = im_orig.size
            orig_size_str = f"{orig_w}x{orig_h}"
            orig_rgb = np.array(im_orig.convert("RGB"), dtype=np.uint8)

        recropped = False
        recrop_status = "N/A"
        raw_recrop_size = ""
        rgb_in = orig_rgb

        if args.recrop_cutoff and verdict == "CUT_OFF_BODY":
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
                        recropped_count += 1
                        raw_recrop_size = f"{recrop_arr.shape[1]}x{recrop_arr.shape[0]}"
                        if not args.dry_run:
                            args.raw_recrop_dir.mkdir(parents=True, exist_ok=True)
                            Image.fromarray(recrop_arr, mode="RGB").save(
                                args.raw_recrop_dir / fname, format="PNG", optimize=True
                            )
                    else:
                        recrop_status = "RECROP_SKIP_RENDER_ERROR"
                        print(f"  ⚠️ RECROP_SKIP_RENDER_ERROR | {fname} | pdf={pdf_name} p.{meta['page_number']}")
            recrop_status_counts[recrop_status] += 1

        cleaned, mode, other_comps, removed_bars, removed_px, removed_pct = clean_array_preserve_interior(
            rgb_in,
            kernel_size=args.kernel_size,
            crop_margin_px=args.crop_margin_px,
        )
        clean_size_str = f"{cleaned.shape[1]}x{cleaned.shape[0]}"

        if args.recrop_cutoff and verdict == "CUT_OFF_BODY" and recrop_status == "RECROP_OK":
            print(
                f"  ✅ RECROP_OK | {fname} | old={orig_size_str} -> raw={raw_recrop_size} -> "
                f"clean={clean_size_str} (tinta_removida={removed_pct:.1f}%)"
            )

        dst = args.output_dir / fname
        if not args.dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(cleaned, mode="RGB").save(dst, format="PNG", optimize=True)

        modes[mode] += 1
        total_comps += other_comps
        total_bars += removed_bars
        total_pixels += removed_px
        if mode == "cleaned_interior_protected":
            cleaned_count += 1
            total_pct += removed_pct

        report_out.append({
            "image_file": fname,
            "verdict": verdict,
            "mode": mode,
            "recropped_cutoff": "SIM" if recropped else "NÃO",
            "recrop_status": recrop_status,
            "orig_size": orig_size_str,
            "raw_recrop_size": raw_recrop_size,
            "removed_components": other_comps,
            "removed_bars": removed_bars,
            "removed_pixels": removed_px,
            "removed_area_pct": round(removed_pct, 2),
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
                "recropped_cutoff",
                "recrop_status",
                "orig_size",
                "raw_recrop_size",
                "removed_components",
                "removed_bars",
                "removed_pixels",
                "removed_area_pct",
                "output_size",
                "output_path",
            ],
        )
        writer.writeheader()
        writer.writerows(report_out)

    avg_comps = (total_comps / cleaned_count) if cleaned_count else 0.0
    avg_px = (total_pixels / cleaned_count) if cleaned_count else 0.0
    avg_pct = (total_pct / cleaned_count) if cleaned_count else 0.0

    print("=" * 68)
    print("LIMPEZA CONCLUÍDA — INTERIOR 100% PROTEGIDO (0 CHAMADAS GEMINI)")
    print("=" * 68)
    print(f"Processadas: {len(targets)} | Modos: {dict(modes)}")
    if args.recrop_cutoff:
        print(f"Status CUT_OFF_BODY: {dict(recrop_status_counts)}")
        print(f"Re-crops brutos salvos em: {args.raw_recrop_dir} ({recropped_count})")
    print(f"Contornos externos removidos:       {total_comps} (média: {avg_comps:.1f} / img limpa)")
    print(f"Barras de escala explícitas:        {total_bars}")
    print(f"Pixels de tinta removidos (fora):   {total_pixels:,} (média: {avg_px:,.0f} px / img | {avg_pct:.1f}%)")
    print(f"Saída:     {args.output_dir}")
    print(f"Relatório: {csv_out}")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
