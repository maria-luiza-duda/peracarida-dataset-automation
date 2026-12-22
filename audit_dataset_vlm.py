#!/usr/bin/env python3
"""Auditoria rápida do dataset Peracarida VLM (checkpoint_vlm.json ou CSVs locais).

Lê ``checkpoint_vlm.json`` (ou os CSVs ``peracarida_descricoes_vlm.csv`` e
``peracarida_imagens_vlm.csv`` em uma pasta local informada via ``--data-dir``),
exibe um resumo no terminal e gera um relatório curto em Markdown
(``audit_report.md`` por padrão).

Exemplos de uso:
    python audit_dataset_vlm.py --data-dir ./work
    python audit_dataset_vlm.py --data-dir ./dados_drive --prefer-csv --output audit_report.md
    python audit_dataset_vlm.py --checkpoint ./checkpoint_vlm.json --master-index ./master_index.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

TARGET_ORDERS: Tuple[str, ...] = (
    "Amphipoda",
    "Cumacea",
    "Isopoda",
    "Mysida",
    "Tanaidacea",
)

MACROSCOPIC_FIELDS: Tuple[str, ...] = (
    "diagnosis_habitus",
    "carapace_cephalon",
    "thorax_pereon",
    "abdomen_pleon_telson",
)

CROP_LABELS: Tuple[str, ...] = (
    "lateral_body",
    "dorsal_body",
    "carapace_lateral",
    "carapace_dorsal",
    "scale_bar",
)


def _clean_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "null"}:
        return ""
    return text


def _is_valid_number(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return not math.isnan(float(value))
    text = _clean_str(value)
    if not text:
        return False
    try:
        num = float(text.replace(",", "."))
        return not math.isnan(num)
    except ValueError:
        return False


def _normalize_species_key(name: Any) -> str:
    text = _clean_str(name).lower()
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(
        r"\b(gen\.\s*et\s*sp\.\s*nov\.?|sp\.\s*nov\.?|n\.\s*sp\.?|comb\.\s*nov\.?|stat\.\s*nov\.?)\b",
        "",
        text,
    )
    return re.sub(r"\s+", " ", text).strip(" ,.;:")


def _read_csv_records(csv_path: Path) -> List[Dict[str, Any]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _find_first_existing(base_dir: Path, candidates: Sequence[str]) -> Optional[Path]:
    for rel in candidates:
        candidate = (base_dir / rel).resolve()
        if candidate.is_file():
            return candidate
    return None


def _resolve_order(record: Dict[str, Any]) -> str:
    order = _clean_str(record.get("order_corrected")) or _clean_str(
        record.get("order_original_folder")
    )
    if not order:
        return "Outras / Não classificada"
    for target in TARGET_ORDERS:
        if order.lower() == target.lower():
            return target
    return "Outras / Não classificada"


def load_dataset(
    data_dir: Path,
    checkpoint_path: Optional[Path] = None,
    master_index_path: Optional[Path] = None,
    prefer_csv: bool = False,
) -> Dict[str, Any]:
    """Carrega registros do ``checkpoint_vlm.json`` ou dos CSVs locais."""
    base_dir = data_dir.resolve()

    ckpt_file = checkpoint_path.resolve() if checkpoint_path else _find_first_existing(
        base_dir,
        (
            "checkpoint_vlm.json",
            "_dataset_vlm/checkpoint_vlm.json",
        ),
    )
    desc_csv = _find_first_existing(
        base_dir,
        (
            "peracarida_descricoes_vlm.csv",
            "descricoes/peracarida_descricoes_vlm.csv",
            "_dataset_vlm/descricoes/peracarida_descricoes_vlm.csv",
        ),
    )
    img_csv = _find_first_existing(
        base_dir,
        (
            "peracarida_imagens_vlm.csv",
            "imagens/peracarida_imagens_vlm.csv",
            "_dataset_vlm/imagens/peracarida_imagens_vlm.csv",
        ),
    )
    idx_csv = master_index_path.resolve() if master_index_path else _find_first_existing(
        base_dir,
        (
            "master_index.csv",
            "_pipeline/master_index.csv",
            "../_pipeline/master_index.csv",
        ),
    )

    done_shas: Set[str] = set()
    desc_records: List[Dict[str, Any]] = []
    img_records: List[Dict[str, Any]] = []
    source_label = ""

    use_checkpoint = ckpt_file is not None and ckpt_file.is_file() and not prefer_csv
    if use_checkpoint and ckpt_file is not None:
        with ckpt_file.open("r", encoding="utf-8") as fh:
            ckpt = json.load(fh)
        done_shas = {_clean_str(s) for s in ckpt.get("done_sha", []) if _clean_str(s)}
        desc_records = list(ckpt.get("desc_records", []))
        img_records = list(ckpt.get("img_records", []))
        source_label = f"checkpoint ({ckpt_file.name})"
    else:
        if desc_csv is None and img_csv is None:
            raise FileNotFoundError(
                f"Nenhum checkpoint_vlm.json nem CSVs VLM encontrados em: {base_dir}"
            )
        sources = []
        if desc_csv is not None:
            desc_records = _read_csv_records(desc_csv)
            sources.append(desc_csv.name)
        if img_csv is not None:
            img_records = _read_csv_records(img_csv)
            sources.append(img_csv.name)
        for rec in desc_records:
            sha = _clean_str(rec.get("pdf_sha256"))
            if sha:
                done_shas.add(sha)
        for rec in img_records:
            sha = _clean_str(rec.get("pdf_sha256"))
            if sha:
                done_shas.add(sha)
        source_label = f"CSVs locais ({', '.join(sources)})"

    index_shas: Optional[Set[str]] = None
    if idx_csv is not None and idx_csv.is_file():
        index_rows = _read_csv_records(idx_csv)
        index_shas = {
            _clean_str(row.get("sha256"))
            for row in index_rows
            if _clean_str(row.get("sha256"))
        }

    return {
        "source_label": source_label,
        "done_shas": done_shas,
        "index_shas": index_shas,
        "master_index_path": str(idx_csv) if idx_csv and idx_csv.is_file() else None,
        "desc_records": desc_records,
        "img_records": img_records,
    }


def _pct(count: int, total: int) -> float:
    return (count / total * 100.0) if total > 0 else 0.0


def compute_audit_metrics(dataset: Dict[str, Any]) -> Dict[str, Any]:
    """Calcula estatísticas de progresso, completude e distribuição por ordem."""
    done_shas: Set[str] = dataset["done_shas"]
    index_shas: Optional[Set[str]] = dataset["index_shas"]
    desc_records: List[Dict[str, Any]] = dataset["desc_records"]
    img_records: List[Dict[str, Any]] = dataset["img_records"]

    done_count = len(done_shas)
    total_index_pdfs: Optional[int] = None
    pending_pdfs: Optional[int] = None
    done_in_index: Optional[int] = None
    completion_pct: Optional[float] = None

    if index_shas is not None:
        total_index_pdfs = len(index_shas)
        done_in_index = len(done_shas & index_shas)
        pending_pdfs = len(index_shas - done_shas)
        completion_pct = _pct(done_in_index, total_index_pdfs)

    total_desc = len(desc_records)
    total_imgs = len(img_records)

    fill_counts: Dict[str, int] = {field: 0 for field in MACROSCOPIC_FIELDS}
    body_length_filled = 0
    all_four_blocks_filled = 0
    all_four_plus_length = 0

    species_records_by_order: Counter[str] = Counter()
    unique_species_by_order: Dict[str, Set[Tuple[str, str]]] = {
        order: set() for order in TARGET_ORDERS
    }
    unique_species_by_order["Outras / Não classificada"] = set()

    for rec in desc_records:
        order = _resolve_order(rec)
        species_records_by_order[order] += 1

        sp_key = _normalize_species_key(rec.get("species_name"))
        sha = _clean_str(rec.get("pdf_sha256"))
        if sp_key:
            unique_species_by_order[order].add((sha, sp_key))

        blocks_ok = True
        for field in MACROSCOPIC_FIELDS:
            if _clean_str(rec.get(field)):
                fill_counts[field] += 1
            else:
                blocks_ok = False

        length_ok = _is_valid_number(rec.get("body_length_mm"))
        if length_ok:
            body_length_filled += 1
        if blocks_ok:
            all_four_blocks_filled += 1
            if length_ok:
                all_four_plus_length += 1

    crops_by_order: Counter[str] = Counter()
    crops_by_label: Counter[str] = Counter()
    for rec in img_records:
        order = _resolve_order(rec)
        crops_by_order[order] += 1
        label = _clean_str(rec.get("label")) or "unspecified"
        crops_by_label[label] += 1

    order_rows: List[Dict[str, Any]] = []
    ordered_keys: List[str] = list(TARGET_ORDERS)
    if (
        species_records_by_order["Outras / Não classificada"] > 0
        or crops_by_order["Outras / Não classificada"] > 0
    ):
        ordered_keys.append("Outras / Não classificada")

    for order in ordered_keys:
        order_rows.append(
            {
                "order": order,
                "species_records": species_records_by_order[order],
                "unique_species": len(unique_species_by_order[order]),
                "crops": crops_by_order[order],
            }
        )

    fill_rates: Dict[str, Dict[str, Any]] = {}
    for field in MACROSCOPIC_FIELDS:
        fill_rates[field] = {
            "filled": fill_counts[field],
            "total": total_desc,
            "pct": _pct(fill_counts[field], total_desc),
        }
    fill_rates["body_length_mm"] = {
        "filled": body_length_filled,
        "total": total_desc,
        "pct": _pct(body_length_filled, total_desc),
    }

    return {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "source_label": dataset["source_label"],
        "master_index_found": index_shas is not None,
        "pdfs": {
            "done": done_count,
            "done_in_index": done_in_index,
            "pending": pending_pdfs,
            "total_index": total_index_pdfs,
            "completion_pct": completion_pct,
        },
        "totals": {
            "desc_records": total_desc,
            "unique_species_pairs": sum(len(v) for v in unique_species_by_order.values()),
            "img_records": total_imgs,
            "all_four_blocks_filled": all_four_blocks_filled,
            "all_four_blocks_pct": _pct(all_four_blocks_filled, total_desc),
            "all_four_plus_length_filled": all_four_plus_length,
            "all_four_plus_length_pct": _pct(all_four_plus_length, total_desc),
        },
        "fill_rates": fill_rates,
        "orders": order_rows,
        "crop_labels": dict(crops_by_label),
    }


def render_markdown_report(metrics: Dict[str, Any]) -> str:
    """Renderiza um relatório conciso em Markdown com as métricas de auditoria."""
    pdfs = metrics["pdfs"]
    totals = metrics["totals"]
    fill_rates = metrics["fill_rates"]

    lines: List[str] = [
        "# Relatório de Auditoria — Dataset Peracarida VLM",
        "",
        f"- **Gerado em:** {metrics['generated_at_utc']}",
        f"- **Fonte:** `{metrics['source_label']}`",
        "",
        "## 1. Progresso de PDFs",
        "",
    ]

    if metrics["master_index_found"]:
        lines.extend(
            [
                "| Métrica | Quantidade |",
                "| :--- | ---: |",
                f"| Total no `master_index.csv` | {pdfs['total_index']} |",
                f"| PDFs concluídos | {pdfs['done']} ({pdfs['completion_pct']:.1f}%) |",
                f"| PDFs pendentes | {pdfs['pending']} |",
            ]
        )
    else:
        lines.extend(
            [
                "| Métrica | Quantidade |",
                "| :--- | ---: |",
                f"| PDFs concluídos | {pdfs['done']} |",
                "| PDFs pendentes | N/D (`master_index.csv` não encontrado) |",
            ]
        )

    lines.extend(
        [
            "",
            "## 2. Taxa de Preenchimento das Descrições",
            "",
            f"Base analisada: **{totals['desc_records']}** registros de espécies "
            f"(**{totals['unique_species_pairs']}** pares únicos `pdf_sha256` + espécie).",
            "",
            "| Campo | Preenchidos | Total | Taxa (%) |",
            "| :--- | ---: | ---: | ---: |",
        ]
    )

    for field in (*MACROSCOPIC_FIELDS, "body_length_mm"):
        info = fill_rates[field]
        lines.append(
            f"| `{field}` | {info['filled']} | {info['total']} | {info['pct']:.1f}% |"
        )

    lines.extend(
        [
            f"| **Todos os 4 blocos macroscópicos** | {totals['all_four_blocks_filled']} | "
            f"{totals['desc_records']} | {totals['all_four_blocks_pct']:.1f}% |",
            f"| **4 blocos + `body_length_mm`** | {totals['all_four_plus_length_filled']} | "
            f"{totals['desc_records']} | {totals['all_four_plus_length_pct']:.1f}% |",
            "",
            "## 3. Espécies e Recortes por Ordem",
            "",
            "| Ordem | Registros de Espécies | Espécies Únicas (por PDF) | Recortes (Imagens) |",
            "| :--- | ---: | ---: | ---: |",
        ]
    )

    for row in metrics["orders"]:
        lines.append(
            f"| {row['order']} | {row['species_records']} | "
            f"{row['unique_species']} | {row['crops']} |"
        )

    lines.append(
        f"| **Total** | **{totals['desc_records']}** | "
        f"**{totals['unique_species_pairs']}** | **{totals['img_records']}** |"
    )

    crop_labels = metrics["crop_labels"]
    if crop_labels:
        lines.extend(
            [
                "",
                "### Distribuição de Recortes por Rótulo",
                "",
                "| Rótulo | Quantidade |",
                "| :--- | ---: |",
            ]
        )
        seen_labels = set()
        for label in CROP_LABELS:
            if label in crop_labels:
                lines.append(f"| `{label}` | {crop_labels[label]} |")
                seen_labels.add(label)
        for label, count in sorted(crop_labels.items()):
            if label not in seen_labels:
                lines.append(f"| `{label}` | {count} |")

    lines.append("")
    return "\n".join(lines)


def print_console_summary(metrics: Dict[str, Any], report_path: Path) -> None:
    """Exibe um resumo formatado no terminal."""
    pdfs = metrics["pdfs"]
    totals = metrics["totals"]
    fill_rates = metrics["fill_rates"]

    print("=" * 68)
    print("AUDITORIA DO DATASET PERACARIDA VLM")
    print("=" * 68)
    print(f"Fonte: {metrics['source_label']}")

    if metrics["master_index_found"]:
        print(
            f"PDFs:  {pdfs['done']} concluídos | {pdfs['pending']} pendentes "
            f"| {pdfs['total_index']} total ({pdfs['completion_pct']:.1f}%)"
        )
    else:
        print(f"PDFs:  {pdfs['done']} concluídos | pendentes: N/D (master_index.csv ausente)")

    print(
        f"Dados: {totals['desc_records']} registros de espécies "
        f"({totals['unique_species_pairs']} únicos/PDF) | {totals['img_records']} recortes"
    )
    print("-" * 68)
    print("Taxa de preenchimento:")
    for field in (*MACROSCOPIC_FIELDS, "body_length_mm"):
        info = fill_rates[field]
        print(f"  - {field:<24s}: {info['filled']:4d}/{info['total']:<4d} ({info['pct']:5.1f}%)")
    print(
        f"  - {'4 blocos completos':<24s}: "
        f"{totals['all_four_blocks_filled']:4d}/{totals['desc_records']:<4d} "
        f"({totals['all_four_blocks_pct']:5.1f}%)"
    )

    print("-" * 68)
    print(f"{'Ordem':<26s} {'Espécies':>10s} {'Únicas/PDF':>12s} {'Recortes':>10s}")
    for row in metrics["orders"]:
        print(
            f"{row['order']:<26s} {row['species_records']:>10d} "
            f"{row['unique_species']:>12d} {row['crops']:>10d}"
        )
    print(
        f"{'TOTAL':<26s} {totals['desc_records']:>10d} "
        f"{totals['unique_species_pairs']:>12d} {totals['img_records']:>10d}"
    )
    print("=" * 68)
    print(f"Relatório Markdown salvo em: {report_path}")


def run_audit(
    data_dir: Path,
    output_path: Path = Path("audit_report.md"),
    checkpoint_path: Optional[Path] = None,
    master_index_path: Optional[Path] = None,
    prefer_csv: bool = False,
) -> Dict[str, Any]:
    """Executa a auditoria completa, imprime o resumo e grava o relatório Markdown."""
    dataset = load_dataset(
        data_dir=data_dir,
        checkpoint_path=checkpoint_path,
        master_index_path=master_index_path,
        prefer_csv=prefer_csv,
    )
    metrics = compute_audit_metrics(dataset)
    report_md = render_markdown_report(metrics)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report_md, encoding="utf-8")
    print_console_summary(metrics, output_path)
    return metrics


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Audita checkpoint_vlm.json ou CSVs locais do dataset Peracarida VLM "
            "e gera um relatório resumido em Markdown (audit_report.md)."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("."),
        help="Pasta local contendo checkpoint_vlm.json e/ou CSVs (padrão: diretório atual).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Caminho explícito para checkpoint_vlm.json (opcional).",
    )
    parser.add_argument(
        "--master-index",
        type=Path,
        default=None,
        help="Caminho explícito para master_index.csv para calcular PDFs pendentes (opcional).",
    )
    parser.add_argument(
        "--prefer-csv",
        action="store_true",
        help="Força a leitura dos CSVs mesmo quando checkpoint_vlm.json estiver presente.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("audit_report.md"),
        help="Caminho do relatório Markdown gerado (padrão: audit_report.md).",
    )
    return parser


def main(argv: Optional[Iterable[str]] = None) -> None:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    run_audit(
        data_dir=args.data_dir,
        output_path=args.output,
        checkpoint_path=args.checkpoint,
        master_index_path=args.master_index,
        prefer_csv=args.prefer_csv,
    )


if __name__ == "__main__":
    main()
