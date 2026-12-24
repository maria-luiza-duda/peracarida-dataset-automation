#!/usr/bin/env python3
"""Pipeline especialista de validação do dataset Peracarida VLM (texto + imagem).

Orquestra os dois validadores especialistas:
- :mod:`validators.text_validator`: confere descrições extraídas contra os artigos
  PDF originais (completude, grounding lexical, comprimento, proveniência, figuras
  citadas e auditoria semântica opcional via Gemini).
- :mod:`validators.image_validator`: confere qualidade e enquadramento dos recortes
  de prancha (``box_2d_raw``, dimensões, corte rente nas 4 bordas, cobertura de
  tinta, sobreposição IoU, overlays opcionais e auditoria visual opcional via Gemini).

Saídas geradas em ``--output-dir`` (padrão: ``validation_out/``):
- ``validation_text_report.csv`` (UTF-8-SIG)
- ``validation_image_report.csv`` (UTF-8-SIG)
- ``validation_summary.md``
- ``overlays/*.png`` (quando ``--save-overlays`` é informado e há PDFs locais)

Exemplos de uso:
    # Auditoria rápida offline (sem custo de API)
    python validate_dataset_vlm.py --data-dir ./work --pdf-dir ./pdfs --images-dir ./work/imgs

    # Auditoria profunda com Gemini (reutilizando retry/empty check de run_daily_batch)
    python validate_dataset_vlm.py --data-dir ./work --pdf-dir ./pdfs --images-dir ./work/imgs --use-gemini --limit-text 20 --limit-images 20

    # Filtrar apenas uma ordem e gerar overlays visuais das pranchas
    python validate_dataset_vlm.py --checkpoint checkpoint_vlm.json --pdf-dir ./pdfs --order Cumacea --save-overlays
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from validators.image_validator import validate_image_records
from validators.text_validator import validate_text_records


def _clean_str(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _read_csv_records(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_csv_records(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _find_first(base_dir: Path, candidates: Sequence[str]) -> Optional[Path]:
    for rel in candidates:
        p = (base_dir / rel).resolve()
        if p.is_file():
            return p
    return None


def load_vlm_records(
    data_dir: Path,
    checkpoint_path: Optional[Path] = None,
    prefer_csv: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    """Carrega ``desc_records`` e ``img_records`` do checkpoint ou CSVs locais."""
    base = data_dir.resolve()
    ckpt_file = checkpoint_path.resolve() if checkpoint_path else _find_first(
        base, ("checkpoint_vlm.json", "_dataset_vlm/checkpoint_vlm.json")
    )
    desc_csv = _find_first(
        base,
        (
            "peracarida_descricoes_vlm.csv",
            "descricoes/peracarida_descricoes_vlm.csv",
            "_dataset_vlm/descricoes/peracarida_descricoes_vlm.csv",
        ),
    )
    img_csv = _find_first(
        base,
        (
            "peracarida_imagens_vlm.csv",
            "imagens/peracarida_imagens_vlm.csv",
            "_dataset_vlm/imagens/peracarida_imagens_vlm.csv",
        ),
    )

    if ckpt_file is not None and ckpt_file.is_file() and not prefer_csv:
        with ckpt_file.open("r", encoding="utf-8") as fh:
            ckpt = json.load(fh)
        return (
            list(ckpt.get("desc_records", [])),
            list(ckpt.get("img_records", [])),
            f"checkpoint ({ckpt_file.name})",
        )

    if desc_csv is None and img_csv is None:
        raise FileNotFoundError(
            f"Nenhum checkpoint_vlm.json nem CSVs VLM encontrados em: {base}"
        )

    desc_records = _read_csv_records(desc_csv) if desc_csv else []
    img_records = _read_csv_records(img_csv) if img_csv else []
    src = ", ".join(p.name for p in (desc_csv, img_csv) if p is not None)
    return desc_records, img_records, f"CSVs locais ({src})"


def _build_pdf_sha_map(desc_records: Sequence[Dict[str, Any]], pdf_dir: Optional[Path]) -> Dict[str, Path]:
    if pdf_dir is None or not pdf_dir.is_dir():
        return {}
    by_name = {p.name.lower(): p for p in pdf_dir.rglob("*.pdf")}
    sha_map: Dict[str, Path] = {}
    for rec in desc_records:
        sha = _clean_str(rec.get("pdf_sha256"))
        pdf_name = Path(_clean_str(rec.get("pdf_file"))).name.lower()
        if sha and pdf_name in by_name:
            sha_map[sha] = by_name[pdf_name]
    return sha_map


def _build_gemini_caller(model: str) -> Callable[..., Any]:
    """Cria caller Gemini com retry progressivo e verificação de resposta vazia."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY não definida no ambiente. Exporte a chave ou rode sem --use-gemini."
        )
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError("Pacote google-genai não instalado.") from exc

    client = genai.Client(api_key=api_key)

    def _call(contents: Any, model: str = model, config: Optional[Dict[str, Any]] = None) -> Any:
        import time

        delays = (5, 15)
        for attempt in range(len(delays) + 1):
            try:
                kwargs: Dict[str, Any] = {"model": model, "contents": contents}
                if config is not None:
                    kwargs["config"] = config
                resp = client.models.generate_content(**kwargs)
                raw = getattr(resp, "text", None) if resp is not None else None
                if raw is None or not str(raw).strip():
                    raise RuntimeError("resposta vazia da API Gemini")
                return resp
            except Exception as exc:
                msg = str(exc).upper()
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    raise RuntimeError("Cota 429 RESOURCE_EXHAUSTED atingida durante validação.") from exc
                if attempt < len(delays):
                    print(f"  ⏳ Retry Gemini validação ({attempt + 1}/{len(delays)}) em {delays[attempt]}s: {str(exc)[:100]}")
                    time.sleep(delays[attempt])
                    continue
                raise

    return _call


def _count_flags(rows: Sequence[Dict[str, Any]]) -> List[Tuple[str, int]]:
    counter: Counter[str] = Counter()
    for row in rows:
        for flag in _clean_str(row.get("issues")).split(";"):
            flag = flag.strip()
            if flag:
                counter[flag] += 1
    return counter.most_common(12)


def _avg(values: Sequence[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in values if v is not None]
    return round(sum(clean) / len(clean), 1) if clean else None


def render_validation_summary(
    source_label: str,
    text_results: Sequence[Dict[str, Any]],
    image_results: Sequence[Dict[str, Any]],
    overlays_saved: int,
    used_gemini: bool,
) -> str:
    """Gera relatório executivo em Markdown da validação de texto e imagem."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    t_status = Counter(r["status"] for r in text_results)
    i_status = Counter(r["status"] for r in image_results)

    t_comp_avg = _avg([r.get("completeness_score") for r in text_results])
    t_grd_avg = _avg([r.get("grounding_score") for r in text_results])
    i_score_avg = _avg([r.get("crop_quality_score") for r in image_results])

    t_pdf_ok = sum(1 for r in text_results if r.get("pdf_available"))
    i_png_ok = sum(1 for r in image_results if r.get("image_available"))

    lines: List[str] = [
        "# Relatório de Validação — Dataset Peracarida VLM",
        "",
        f"- **Gerado em:** {now}",
        f"- **Fonte:** `{source_label}`",
        f"- **Camada semântica/visual Gemini:** {'ativada (`--use-gemini`)' if used_gemini else 'desativada (modo determinístico offline)'}",
        f"- **Overlays de pranchas gerados:** {overlays_saved}",
        "",
        "## 1. Validação de Descrições (Texto × PDF)",
        "",
        f"- Registros avaliados: **{len(text_results)}** (com PDF local disponível: **{t_pdf_ok}**)",
        f"- Completude média: **{t_comp_avg if t_comp_avg is not None else 'N/D'}%**"
        + (f" | Grounding lexical médio: **{t_grd_avg}%**" if t_grd_avg is not None else ""),
        "",
        "| Status | Quantidade |",
        "| :--- | ---: |",
        f"| `PASS` | {t_status['PASS']} |",
        f"| `REVIEW` | {t_status['REVIEW']} |",
        f"| `FAIL` | {t_status['FAIL']} |",
        "",
    ]

    t_flags = _count_flags(text_results)
    if t_flags:
        lines.extend(["### Principais Alertas de Texto", "", "| Flag | Ocorrências |", "| :--- | ---: |"])
        for flag, cnt in t_flags:
            lines.append(f"| `{flag}` | {cnt} |")
        lines.append("")

    lines.extend([
        "## 2. Validação de Recortes de Imagem (PNG × Prancha PDF)",
        "",
        f"- Recortes avaliados: **{len(image_results)}** (com PNG local disponível: **{i_png_ok}**)",
        f"- Score médio de qualidade do recorte: **{i_score_avg if i_score_avg is not None else 'N/D'} / 100**",
        "",
        "| Status | Quantidade |",
        "| :--- | ---: |",
        f"| `PASS` | {i_status['PASS']} |",
        f"| `REVIEW` | {i_status['REVIEW']} |",
        f"| `FAIL` | {i_status['FAIL']} |",
        "",
    ])

    i_flags = _count_flags(image_results)
    if i_flags:
        lines.extend(["### Principais Alertas de Imagem", "", "| Flag | Ocorrências |", "| :--- | ---: |"])
        for flag, cnt in i_flags:
            lines.append(f"| `{flag}` | {cnt} |")
        lines.append("")

    # Quebra por ordem
    orders = sorted(
        {
            _clean_str(r.get("order_corrected")) or "Outras"
            for r in (*text_results, *image_results)
        }
    )
    if orders:
        lines.extend([
            "## 3. Resumo por Ordem",
            "",
            "| Ordem | Texto PASS | Texto REVIEW | Texto FAIL | Imagem PASS | Imagem REVIEW | Imagem FAIL |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for ord_name in orders:
            t_ord = [r for r in text_results if (_clean_str(r.get("order_corrected")) or "Outras") == ord_name]
            i_ord = [r for r in image_results if (_clean_str(r.get("order_corrected")) or "Outras") == ord_name]
            tc = Counter(r["status"] for r in t_ord)
            ic = Counter(r["status"] for r in i_ord)
            lines.append(
                f"| {ord_name} | {tc['PASS']} | {tc['REVIEW']} | {tc['FAIL']} "
                f"| {ic['PASS']} | {ic['REVIEW']} | {ic['FAIL']} |"
            )
        lines.append("")

    lines.extend([
        "## 4. Arquivos Gerados",
        "",
        "- `validation_text_report.csv` — métricas detalhadas por descrição (UTF-8-SIG).",
        "- `validation_image_report.csv` — métricas detalhadas por recorte (UTF-8-SIG).",
        "- `validation_summary.md` — este resumo executivo.",
        "",
    ])
    return "\n".join(lines)


def _filter_by_order(records: Sequence[Dict[str, Any]], orders: Optional[Sequence[str]]) -> List[Dict[str, Any]]:
    if not orders:
        return list(records)
    allowed = {o.strip().lower() for o in orders if o.strip()}
    return [
        r for r in records
        if (_clean_str(r.get("order_corrected")) or _clean_str(r.get("order_original_folder"))).lower() in allowed
    ]


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pipeline especialista de validação de descrições (texto × PDF) e imagens (recorte × prancha)."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("."), help="Pasta com checkpoint_vlm.json ou CSVs.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Caminho explícito para checkpoint_vlm.json.")
    parser.add_argument("--prefer-csv", action="store_true", help="Prioriza CSVs mesmo se checkpoint_vlm.json existir.")
    parser.add_argument("--pdf-dir", type=Path, default=None, help="Pasta com os PDFs originais (busca recursiva).")
    parser.add_argument("--images-dir", type=Path, default=None, help="Pasta com os recortes PNG (busca recursiva).")
    parser.add_argument("--output-dir", type=Path, default=Path("validation_out"), help="Pasta de saída dos relatórios.")
    parser.add_argument("--order", dest="orders", action="append", help="Filtra por ordem (pode repetir).")
    parser.add_argument("--limit-text", type=int, default=None, help="Limita quantidade de descrições auditadas.")
    parser.add_argument("--limit-images", type=int, default=None, help="Limita quantidade de recortes auditados.")
    parser.add_argument("--skip-text", action="store_true", help="Executa apenas a validação de imagens.")
    parser.add_argument("--skip-images", action="store_true", help="Executa apenas a validação de descrições.")
    parser.add_argument("--save-overlays", action="store_true", help="Gera PNGs das pranchas com caixas coloridas por status.")
    parser.add_argument("--use-gemini", action="store_true", help="Ativa auditoria semântica/visual profunda via Gemini.")
    parser.add_argument("--gemini-model", default="gemini-3.1-flash-lite", help="Modelo Gemini para --use-gemini.")
    parser.add_argument("--sleep-sec", type=float, default=1.0, help="Intervalo entre chamadas Gemini (segundos).")
    parser.add_argument("--clip-edge-threshold", type=float, default=8.0, help="Limiar %% de pixels escuros na borda para alerta CLIPPED_*.")
    parser.add_argument("--iou-threshold", type=float, default=0.75, help="Limiar IoU para alerta de caixas duplicadas/sobrepostas.")
    return parser


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    desc_records, img_records, source_label = load_vlm_records(
        data_dir=args.data_dir,
        checkpoint_path=args.checkpoint,
        prefer_csv=args.prefer_csv,
    )
    desc_records = _filter_by_order(desc_records, args.orders)
    img_records = _filter_by_order(img_records, args.orders)

    gemini_caller = _build_gemini_caller(args.gemini_model) if args.use_gemini else None
    pdf_sha_map = _build_pdf_sha_map(desc_records, args.pdf_dir)

    text_results: List[Dict[str, Any]] = []
    image_results: List[Dict[str, Any]] = []
    overlays_saved = 0

    if not args.skip_text:
        print(f"🔎 Validando descrições (texto × PDF): {len(desc_records)} registros...")
        text_results = validate_text_records(
            desc_records=desc_records,
            pdf_dir=args.pdf_dir,
            gemini_caller=gemini_caller,
            gemini_model=args.gemini_model,
            sleep_sec=args.sleep_sec if args.use_gemini else 0.0,
            limit=args.limit_text,
        )

    if not args.skip_images:
        print(f"🖼️  Validando recortes de imagem: {len(img_records)} registros...")
        overlay_dir = (args.output_dir / "overlays") if args.save_overlays else None
        image_results, overlays_saved = validate_image_records(
            img_records=img_records,
            images_dir=args.images_dir,
            pdf_sha_to_path=pdf_sha_map,
            gemini_caller=gemini_caller,
            gemini_model=args.gemini_model,
            sleep_sec=args.sleep_sec if args.use_gemini else 0.0,
            limit=args.limit_images,
            save_overlays_dir=overlay_dir,
            clip_edge_threshold_pct=args.clip_edge_threshold,
            iou_overlap_threshold=args.iou_threshold,
        )

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv_records(out_dir / "validation_text_report.csv", text_results)
    _write_csv_records(out_dir / "validation_image_report.csv", image_results)

    summary_md = render_validation_summary(
        source_label=source_label,
        text_results=text_results,
        image_results=image_results,
        overlays_saved=overlays_saved,
        used_gemini=args.use_gemini,
    )
    (out_dir / "validation_summary.md").write_text(summary_md, encoding="utf-8")

    t_counts = Counter(r["status"] for r in text_results)
    i_counts = Counter(r["status"] for r in image_results)
    print("=" * 68)
    print("RESUMO DA VALIDAÇÃO DO DATASET PERACARIDA VLM")
    print("=" * 68)
    print(f"Fonte:   {source_label}")
    print(f"Texto:   PASS={t_counts['PASS']} | REVIEW={t_counts['REVIEW']} | FAIL={t_counts['FAIL']}")
    print(f"Imagens: PASS={i_counts['PASS']} | REVIEW={i_counts['REVIEW']} | FAIL={i_counts['FAIL']}")
    if overlays_saved:
        print(f"Overlays salvos: {overlays_saved} ({out_dir / 'overlays'})")
    print(f"Relatórios salvos em: {out_dir}")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
