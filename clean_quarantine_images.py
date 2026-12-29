#!/usr/bin/env python3
"""Limpeza conservadora e não-generativa dos PNGs recuperáveis da quarentena.

Executa localmente com OpenCV (``cv2.connectedComponentsWithStats``) e Pillow
(com fallback NumPy caso ``cv2`` não esteja instalado), **0 chamadas à API do
Gemini** e custo $0. Nunca sobrescreve os arquivos originais: salva as versões
limpas em ``--output-dir`` (padrão: ``visual_gate_out/cleaned_quarantine/``).

Operações aplicadas (determinísticas e não-generativas):
1. Normalização suave de fundo amarelado/sujo de scan → branco, preservando
   traços, hachuras e sombreamento (sem binarizar).
2. Detecção de micrografias eletrônicas (SEM) ou fundos escuros intencionais:
   preserva os tons sem clarear agressivamente nem remover bordas.
3. Remoção conservadora de componentes isolados e periféricos (letras soltas,
   números, barras de escala e fragmentos desconectados nas bordas), mantendo
   o componente principal do animal e qualquer componente próximo a ele para
   não cortar cerdas ou antenas.

Exemplos de uso:
    python clean_quarantine_images.py \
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


def _normalize_scan_background(rgb: np.ndarray) -> np.ndarray:
    """Clareia suavemente fundo amarelado/sujo de scan sem binarizar traços."""
    arr = rgb.astype(np.float32)
    h, w, _ = arr.shape
    # Estimativa robusta do papel/fundo usando o percentil 92 por canal
    bg = np.percentile(arr, 92, axis=(0, 1))
    bg = np.clip(bg, 165.0, 255.0)
    scale = 255.0 / bg
    # Limita o ganho para não estourar sombras ou hachuras delicadas
    scale = np.clip(scale, 1.0, 1.55)
    norm = np.clip(arr * scale, 0.0, 255.0)

    # Leve clareamento apenas em pixels quase brancos (ruído de papel)
    gray_norm = 0.299 * norm[:, :, 0] + 0.587 * norm[:, :, 1] + 0.114 * norm[:, :, 2]
    near_white = gray_norm >= 238.0
    norm[near_white] = 255.0

    # Preserva contraste tonal suave quando há área suficientemente grande
    if h >= 32 and w >= 32:
        low_pct = float(np.percentile(gray_norm, 2))
        if 40.0 < low_pct < 120.0:
            # Pequeno ajuste suave de preto apenas se o scan estiver muito lavado
            norm = np.clip((norm - (low_pct * 0.25)) * (255.0 / (255.0 - low_pct * 0.25)), 0.0, 255.0)

    return norm.astype(np.uint8)


def _gentle_sem_preserve(rgb: np.ndarray) -> np.ndarray:
    """Preserva tons de micrografia SEM / fundo escuro sem binarizar."""
    arr = rgb.astype(np.float32)
    p2 = float(np.percentile(arr, 2))
    p98 = float(np.percentile(arr, 98))
    if p98 - p2 < 20.0 or (p2 <= 10.0 and p98 >= 245.0):
        return rgb.copy()
    stretched = np.clip((arr - p2) * (255.0 / (p98 - p2)), 0.0, 255.0)
    # Mistura conservadora (70% original + 30% normalizado) para não distorcer tons SEM
    return np.clip(0.70 * arr + 0.30 * stretched, 0.0, 255.0).astype(np.uint8)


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


def _remove_isolated_border_components(
    rgb: np.ndarray,
    keep_margin_px: int = 28,
    min_component_area: int = 20,
) -> Tuple[np.ndarray, int, float]:
    """Remove letras/números/barras/fragmentos claramente isolados e periféricos."""
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    h, w = gray.shape
    mask = (gray < 218.0).astype(np.uint8)
    total_fg = int(mask.sum())
    if total_fg < 50:
        return rgb.copy(), 0, 0.0

    if cv2 is not None:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    else:
        num_labels, labels, stats = _connected_components_fallback(mask)

    if num_labels <= 2:
        return rgb.copy(), 0, 0.0

    # Ignora label 0 (fundo)
    comp_areas = stats[1:, 4]  # coluna 4 = area
    max_area = int(comp_areas.max())
    if max_area <= 0:
        return rgb.copy(), 0, 0.0

    # Define região central para proteger partes desconectadas próximas ao eixo do animal
    cx1, cx2 = int(w * 0.20), int(w * 0.80)
    cy1, cy2 = int(h * 0.20), int(h * 0.80)

    main_ids: Set[int] = set()
    for lbl in range(1, num_labels):
        x, y, bw, bh, area = [int(v) for v in stats[lbl]]
        if area == max_area or area >= max(150, int(max_area * 0.20)):
            main_ids.add(lbl)
            continue
        # Se tem tamanho razoável e sobrepõe a região central, considera parte do animal
        in_center = not (x + bw < cx1 or x > cx2 or y + bh < cy1 or y > cy2)
        if in_center and area >= max(min_component_area, int(max_area * 0.03)):
            main_ids.add(lbl)

    if not main_ids:
        return rgb.copy(), 0, 0.0

    # Zona de proximidade ao redor das caixas principais (protege cerdas/antenas soltas)
    pad = max(int(keep_margin_px), int(min(h, w) * 0.05))
    main_zones: List[Tuple[int, int, int, int]] = []
    for lbl in main_ids:
        x, y, bw, bh, _ = [int(v) for v in stats[lbl]]
        main_zones.append((max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad)))

    def _overlaps_main_zone(bx: int, by: int, bw: int, bh: int) -> bool:
        bx2, by2 = bx + bw, by + bh
        for zx1, zy1, zx2, zy2 in main_zones:
            if not (bx2 < zx1 or bx > zx2 or by2 < zy1 or by > zy2):
                return True
        return False

    border_band_x = max(8, int(w * 0.12))
    border_band_y = max(8, int(h * 0.12))

    remove_ids: List[int] = []
    removed_area = 0
    for lbl in range(1, num_labels):
        if lbl in main_ids:
            continue
        x, y, bw, bh, area = [int(v) for v in stats[lbl]]
        # Nunca remove componentes muito grandes (pode ser parte do espécime)
        if area >= int(max_area * 0.18):
            continue
        # Identifica se está na periferia/borda da imagem
        near_border = (
            x <= border_band_x
            or y <= border_band_y
            or (x + bw) >= (w - border_band_x)
            or (y + bh) >= (h - border_band_y)
        )
        # Barra fina horizontal/vertical típica de escala isolada
        ar = bw / float(max(1, bh))
        looks_like_scale = (ar >= 5.0 or ar <= 0.20) and area <= int(max_area * 0.12)
        isolated = not _overlaps_main_zone(x, y, bw, bh)

        if isolated and (near_border or looks_like_scale or area <= max(min_component_area, int(max_area * 0.025))):
            remove_ids.append(lbl)
            removed_area += area

    if not remove_ids:
        return rgb.copy(), 0, 0.0

    # Proteção final: nunca apaga mais de 22% da tinta total da imagem
    removed_pct = (removed_area / float(total_fg)) * 100.0
    if removed_pct > 22.0:
        return rgb.copy(), 0, 0.0

    out = rgb.copy()
    remove_mask = np.isin(labels, remove_ids)
    out[remove_mask] = 255
    return out, len(remove_ids), round(removed_pct, 2)


def clean_single_image(
    src_path: Path,
    dst_path: Path,
    keep_margin_px: int = 28,
    min_component_area: int = 20,
    dry_run: bool = False,
) -> Dict[str, object]:
    """Aplica limpeza conservadora em um PNG sem modificar o original."""
    with Image.open(src_path) as im:
        rgb = np.array(im.convert("RGB"), dtype=np.uint8)

    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    if _is_dark_or_sem(gray):
        cleaned = _gentle_sem_preserve(rgb)
        mode = "sem_preserved"
        removed_count = 0
        removed_pct = 0.0
    else:
        norm = _normalize_scan_background(rgb)
        cleaned, removed_count, removed_pct = _remove_isolated_border_components(
            norm,
            keep_margin_px=keep_margin_px,
            min_component_area=min_component_area,
        )
        mode = "cleaned"

    if not dry_run:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(cleaned, mode="RGB").save(dst_path, format="PNG", optimize=True)

    return {
        "mode": mode,
        "removed_components": removed_count,
        "removed_area_pct": removed_pct,
        "output_path": str(dst_path),
    }


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Limpa de forma conservadora e não-generativa (OpenCV/Pillow, 0 cota Gemini) os PNGs recuperáveis da quarentena."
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
        help="Pasta onde os PNGs limpos serão salvos (nunca sobrescreve os originais).",
    )
    parser.add_argument(
        "--include-all",
        action="store_true",
        help="Inclui todos os REJECT (inclusive NON_WHOLE_BODY_LABEL).",
    )
    parser.add_argument(
        "--keep-margin-px",
        type=int,
        default=28,
        help="Margem (px) de proteção ao redor do componente principal para preservar cerdas/antenas.",
    )
    parser.add_argument(
        "--min-component-area",
        type=int,
        default=20,
        help="Área mínima (px) para avaliação de pequenos fragmentos.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Apenas simula a limpeza sem gravar PNGs.",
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

    engine = f"OpenCV {cv2.__version__}" if cv2 is not None else "NumPy fallback (instale opencv-python-headless para acelerar)"
    print(f"🧼 Limpando {len(targets)} PNG(s) recuperáveis | motor: {engine} | ausentes: {missing} | dry_run={args.dry_run}")

    report_out: List[Dict[str, object]] = []
    modes: Counter[str] = Counter()
    total_removed_comps = 0
    for idx, (fname, verdict, src) in enumerate(targets, 1):
        dst = args.output_dir / fname
        res = clean_single_image(
            src_path=src,
            dst_path=dst,
            keep_margin_px=args.keep_margin_px,
            min_component_area=args.min_component_area,
            dry_run=bool(args.dry_run),
        )
        modes[str(res["mode"])] += 1
        total_removed_comps += int(res["removed_components"])
        report_out.append({
            "image_file": fname,
            "verdict": verdict,
            "mode": res["mode"],
            "removed_components": res["removed_components"],
            "removed_area_pct": res["removed_area_pct"],
            "output_path": res["output_path"],
        })
        if idx % 50 == 0 or idx == len(targets):
            print(f"  Progresso: {idx}/{len(targets)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_out = args.output_dir / "cleaning_report.csv"
    with csv_out.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["image_file", "verdict", "mode", "removed_components", "removed_area_pct", "output_path"],
        )
        writer.writeheader()
        writer.writerows(report_out)

    print("=" * 68)
    print("LIMPEZA CONSERVADORA CONCLUÍDA (0 CHAMADAS GEMINI)")
    print("=" * 68)
    print(f"Processadas: {len(targets)} | Modos: {dict(modes)}")
    print(f"Componentes isolados removidos: {total_removed_comps}")
    print(f"Saída: {args.output_dir}")
    print(f"Relatório: {csv_out}")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
