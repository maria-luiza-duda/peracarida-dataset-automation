#!/usr/bin/env python3
"""Limpeza decisiva e não-generativa (OpenCV + Pillow) dos PNGs da quarentena.

Executa localmente com **0 chamadas à API do Gemini** e custo $0. Nunca
sobrescreve os arquivos originais: salva as versões limpas em ``--output-dir``
(padrão: ``visual_gate_out/cleaned_quarantine/``).

Pipeline determinístico (sem reconstrução generativa):
1. Detecta micrografias eletrônicas (SEM) ou fundos escuros intencionais e
   preserva os tons sem binarizar nem apagar bordas.
2. Normaliza fundo amarelado/sujo de scan → branco puro preservando traços,
   hachuras e sombreamento originais do animal.
3. Remoção explícita de barras de escala e molduras periféricas (retas longas
   e finas com razão de aspecto > 15 nas faixas externas).
4. Máscara binária via Otsu + closing/dilatação morfológica moderada (``7x7``
   por padrão, **somente na máscara**) para conectar antenas, pernas e cerdas
   ao corpo principal sem fundir letras/desenhos distantes.
5. ``cv2.connectedComponentsWithStats`` na máscara: seleciona o componente
   principal do animal (maior área ponderada pela proximidade ao centro,
   evitando linhas de borda) e pinta de branco puro ``(255, 255, 255)`` **tudo**
   que não pertencer a esse componente.
6. *Tight crop* final ao redor do animal limpo com margem branca de ``16px``.

Exemplos de uso:
    python -u clean_quarantine_images.py \
      --report-csv visual_gate_out/visual_gate_report.csv \
      --images-dir _dataset_vlm/imagens \
      --output-dir visual_gate_out/cleaned_quarantine
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, deque
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None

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


def _normalize_scan_background(rgb: np.ndarray) -> np.ndarray:
    """Normaliza fundo amarelado/sujo de scan → branco puro sem apagar traços."""
    arr = rgb.astype(np.float32)
    bg = np.percentile(arr, 90, axis=(0, 1))
    bg = np.clip(bg, 155.0, 255.0)
    scale = np.clip(255.0 / bg, 1.0, 1.65)
    norm = np.clip(arr * scale, 0.0, 255.0)

    gray_norm = 0.299 * norm[:, :, 0] + 0.587 * norm[:, :, 1] + 0.114 * norm[:, :, 2]
    norm[gray_norm >= 232.0] = 255.0
    return norm.astype(np.uint8)


def _otsu_threshold(gray: np.ndarray) -> int:
    """Limiar de Otsu (usa ``cv2.threshold`` quando disponível; fallback NumPy)."""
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
        m_bg = sum_bg / w_bg
        m_fg = (sum_total - sum_bg) / w_fg
        var_between = w_bg * w_fg * (m_bg - m_fg) ** 2
        if var_between > max_var:
            max_var = var_between
            best_thr = t
    return int(min(max(best_thr, 110), 228))


def _binary_ink_mask(gray: np.ndarray) -> np.ndarray:
    """Máscara binária de tinta (1 = tinta, 0 = fundo) via Otsu."""
    thr = _otsu_threshold(gray)
    # Garante que traços cinza-claros/hachuras também sejam capturados
    eff_thr = max(thr, 210)
    return (gray < eff_thr).astype(np.uint8)


def _connected_components_fallback(mask: np.ndarray) -> Tuple[int, np.ndarray, np.ndarray]:
    """Fallback 8-conectado em Python/NumPy caso ``cv2`` não esteja instalado."""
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


def _remove_peripheral_scale_bars(
    rgb: np.ndarray,
    ink_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Apaga retas isoladas longas e finas (AR > 15) nas faixas externas."""
    h, w = ink_mask.shape
    num_labels, labels, stats = _connected_components(ink_mask)
    if num_labels <= 1:
        return rgb, ink_mask, 0, 0

    band_y = max(12, int(h * 0.22))
    band_x = max(12, int(w * 0.22))

    remove_ids: List[int] = []
    removed_px = 0
    for lbl in range(1, num_labels):
        x, y, bw, bh, area = [int(v) for v in stats[lbl]]
        if bw <= 0 or bh <= 0:
            continue
        is_horiz_bar = bw >= 15 * bh and bw >= max(35, int(w * 0.08))
        is_vert_bar = bh >= 15 * bw and bh >= max(35, int(h * 0.08))
        if not (is_horiz_bar or is_vert_bar):
            continue

        in_top = (y + bh) <= band_y
        in_bottom = y >= (h - band_y)
        in_left = (x + bw) <= band_x
        in_right = x >= (w - band_x)
        if in_top or in_bottom or in_left or in_right:
            remove_ids.append(lbl)
            removed_px += area

    if not remove_ids:
        return rgb, ink_mask, 0, 0

    bar_mask = np.isin(labels, remove_ids)
    out_rgb = rgb.copy()
    out_rgb[bar_mask] = 255
    out_mask = ink_mask.copy()
    out_mask[bar_mask] = 0
    return out_rgb, out_mask, len(remove_ids), removed_px


def _morph_connect_mask(ink_mask: np.ndarray, kernel_size: int = 7) -> np.ndarray:
    """Closing + dilatação moderada apenas na máscara para conectar antenas/cerdas."""
    k = max(3, int(kernel_size) | 1)  # ímpar
    if cv2 is not None:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        closed = cv2.morphologyEx(ink_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        dil_k = max(3, (k - 2) | 1)
        dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k))
        return cv2.dilate(closed, dil_kernel, iterations=1)
    # Fallback simples caso cv2 não esteja disponível
    pad = k // 2
    padded = np.pad(ink_mask, pad, mode="constant", constant_values=0)
    out = np.zeros_like(ink_mask)
    for dy in range(k):
        for dx in range(k):
            out |= padded[dy : dy + ink_mask.shape[0], dx : dx + ink_mask.shape[1]]
    return out


def _select_main_component(
    num_labels: int,
    stats: np.ndarray,
    h: int,
    w: int,
) -> Optional[int]:
    """Escolhe o componente principal do animal (área × proximidade ao centro).

    Evita selecionar molduras/linhas de borda muito compridas e vazias.
    """
    if num_labels <= 1:
        return None
    img_cx, img_cy = w / 2.0, h / 2.0
    max_dist = float(np.hypot(img_cx, img_cy)) or 1.0

    best_lbl: Optional[int] = None
    best_score = -1.0
    for lbl in range(1, num_labels):
        x, y, bw, bh, area = [int(v) for v in stats[lbl]]
        if area < 20:
            continue
        # Penaliza linhas/bordas extremas que cruzam quase toda a imagem sendo muito finas
        ar = bw / float(max(1, bh))
        if (ar > 20.0 or ar < 0.05) and area < (h * w * 0.08):
            continue
        comp_cx = x + bw / 2.0
        comp_cy = y + bh / 2.0
        dist_norm = float(np.hypot(comp_cx - img_cx, comp_cy - img_cy)) / max_dist
        # Peso forte na proximidade ao centro sem ignorar área dominante
        center_weight = max(0.15, 1.0 - 0.85 * dist_norm)
        # Penaliza componentes que tocam simultaneamente duas bordas opostas e ocupam pouco
        touches_border_penalty = 1.0
        fill_ratio = area / float(max(1, bw * bh))
        if fill_ratio < 0.04 and (bw >= int(w * 0.85) or bh >= int(h * 0.85)):
            touches_border_penalty = 0.2

        score = float(area) * center_weight * touches_border_penalty
        if score > best_score:
            best_score = score
            best_lbl = lbl
    return best_lbl


def _tight_crop_white(rgb: np.ndarray, margin_px: int = 16) -> np.ndarray:
    """Recorta o excesso de branco ao redor do animal deixando margem limpa."""
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    ys, xs = np.where(gray < 245.0)
    if xs.size == 0 or ys.size == 0:
        return rgb
    h, w = gray.shape
    m = max(0, int(margin_px))
    x1 = max(0, int(xs.min()) - m)
    y1 = max(0, int(ys.min()) - m)
    x2 = min(w, int(xs.max()) + 1 + m)
    y2 = min(h, int(ys.max()) + 1 + m)
    return rgb[y1:y2, x1:x2]


def clean_single_image(
    src_path: Path,
    dst_path: Path,
    kernel_size: int = 7,
    crop_margin_px: int = 16,
    dry_run: bool = False,
) -> Dict[str, object]:
    """Aplica o pipeline decisivo em um PNG sem sobrescrever o original."""
    with Image.open(src_path) as im:
        rgb = np.array(im.convert("RGB"), dtype=np.uint8)

    gray_orig = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    if _is_dark_or_sem(gray_orig):
        cleaned = _gentle_sem_preserve(rgb)
        mode = "sem_preserved"
        removed_components = 0
        removed_bars = 0
        removed_pixels = 0
        removed_area_pct = 0.0
    else:
        norm = _normalize_scan_background(rgb)
        gray = (0.299 * norm[:, :, 0] + 0.587 * norm[:, :, 1] + 0.114 * norm[:, :, 2]).astype(np.uint8)
        ink_mask = _binary_ink_mask(gray)
        total_ink_before = int(ink_mask.sum())

        # Passo 4 (executado antes para nunca fundir barra de escala com o corpo)
        norm_no_bars, mask_no_bars, removed_bars, bar_px = _remove_peripheral_scale_bars(norm, ink_mask)

        # Passo 3: closing/dilatação apenas na máscara + seleção do maior bloco conectado
        connected_mask = _morph_connect_mask(mask_no_bars, kernel_size=kernel_size)
        num_labels, labels, stats = _connected_components(connected_mask)
        h, w = connected_mask.shape
        main_lbl = _select_main_component(num_labels, stats, h, w)

        if main_lbl is not None and num_labels > 2:
            keep_mask = labels == main_lbl
            # Tudo fora do componente principal vira branco puro (sem alterar pixels internos)
            drop_mask = ~keep_mask
            removed_pixels = int(mask_no_bars[drop_mask].sum()) + bar_px
            removed_components = (num_labels - 2) + removed_bars
            cleaned_full = norm_no_bars.copy()
            cleaned_full[drop_mask] = 255
        else:
            cleaned_full = norm_no_bars
            removed_pixels = bar_px
            removed_components = removed_bars

        removed_area_pct = (removed_pixels / float(total_ink_before) * 100.0) if total_ink_before > 0 else 0.0

        # Passo 5: tight crop com margem branca limpa de 12–20px
        cleaned = _tight_crop_white(cleaned_full, margin_px=crop_margin_px)
        mode = "cleaned"

    if not dry_run:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(cleaned, mode="RGB").save(dst_path, format="PNG", optimize=True)

    return {
        "mode": mode,
        "removed_components": int(removed_components),
        "removed_bars": int(removed_bars),
        "removed_pixels": int(removed_pixels),
        "removed_area_pct": round(float(removed_area_pct), 2),
        "output_size": f"{cleaned.shape[1]}x{cleaned.shape[0]}",
        "output_path": str(dst_path),
    }


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Limpeza decisiva e não-generativa (OpenCV/Pillow, 0 cota Gemini) dos PNGs recuperáveis da quarentena."
    )
    parser.add_argument(
        "--report-csv",
        type=Path,
        default=Path("visual_gate_out/visual_gate_report.csv"),
        help="Caminho do visual_gate_report.csv.",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path("work/imgs"),
        help="Pasta com os PNGs originais (busca recursiva).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("visual_gate_out/cleaned_quarantine"),
        help="Pasta de saída para os PNGs limpos (nunca sobrescreve os originais).",
    )
    parser.add_argument(
        "--include-all",
        action="store_true",
        help="Inclui todos os REJECT (inclusive NON_WHOLE_BODY_LABEL).",
    )
    parser.add_argument(
        "--kernel-size",
        type=int,
        default=7,
        help="Tamanho do kernel morfológico (ex.: 5, 7 ou 9) para conectar antenas/cerdas na máscara.",
    )
    parser.add_argument(
        "--crop-margin-px",
        type=int,
        default=16,
        help="Margem branca final ao redor do tight crop (padrão: 16px).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Apenas simula sem gravar PNGs.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    rows = _read_csv(args.report_csv)
    image_index = _index_local_images(args.images_dir)
    recoverable: Set[str] = set(DEFAULT_RECOVERABLE_VERDICTS)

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
        f"🧼 Limpeza decisiva de {len(targets)} PNG(s) | motor: {engine} "
        f"| kernel={args.kernel_size} | margin={args.crop_margin_px}px | ausentes: {missing}"
    )

    report_out: List[Dict[str, object]] = []
    modes: Counter[str] = Counter()
    total_comps = 0
    total_bars = 0
    total_pixels = 0
    total_pct = 0.0
    cleaned_count = 0

    for idx, (fname, verdict, src) in enumerate(targets, 1):
        dst = args.output_dir / fname
        res = clean_single_image(
            src_path=src,
            dst_path=dst,
            kernel_size=args.kernel_size,
            crop_margin_px=args.crop_margin_px,
            dry_run=bool(args.dry_run),
        )
        modes[str(res["mode"])] += 1
        total_comps += int(res["removed_components"])
        total_bars += int(res["removed_bars"])
        total_pixels += int(res["removed_pixels"])
        if res["mode"] == "cleaned":
            cleaned_count += 1
            total_pct += float(res["removed_area_pct"])

        report_out.append({
            "image_file": fname,
            "verdict": verdict,
            "mode": res["mode"],
            "removed_components": res["removed_components"],
            "removed_bars": res["removed_bars"],
            "removed_pixels": res["removed_pixels"],
            "removed_area_pct": res["removed_area_pct"],
            "output_size": res["output_size"],
            "output_path": res["output_path"],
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
    print("LIMPEZA DECISIVA CONCLUÍDA (0 CHAMADAS GEMINI)")
    print("=" * 68)
    print(f"Processadas: {len(targets)} | Modos: {dict(modes)}")
    print(f"Total de componentes removidos:     {total_comps} (média: {avg_comps:.1f} / img limpa)")
    print(f"Barras de escala explícitas:        {total_bars}")
    print(f"Total de pixels de tinta removidos: {total_pixels:,} (média: {avg_px:,.0f} px / img | {avg_pct:.1f}% da tinta)")
    print(f"Saída:     {args.output_dir}")
    print(f"Relatório: {csv_out}")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
