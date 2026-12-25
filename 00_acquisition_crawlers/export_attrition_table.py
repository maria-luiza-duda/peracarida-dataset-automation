#!/usr/bin/env python3
"""Consolida ``acquisition_catalog.csv`` em tabela de atrito por ordem (Table 1).

Lê um catálogo CSV contendo um registro por artigo identificado e produz:
- ``table1_attrition_by_order.csv`` (UTF-8-SIG)
- ``table1_attrition_by_order.md`` (tabela Markdown)
- ``table1_attrition_by_order.tex`` (tabela LaTeX ``booktabs``)

Colunas esperadas no catálogo de entrada (ver ``acquisition_catalog.template.csv``):
- ``order``: Amphipoda, Cumacea, Isopoda, Mysida ou Tanaidacea
- ``acquisition_status``:
    - ``obtained`` (ou ``obtained_oa``, ``obtained_author``)
    - ``paywall_non_oa`` (não obtido por paywall / acesso fechado)
    - ``unavailable_legacy`` (não obtido por indisponibilidade online / legado)
    - ``pending`` (ainda não tentado / em fila)
- ``availability_status`` (opcional): ``open_access``, ``closed_paywall``,
  ``author_provided``, ``unavailable``, ``unknown``

Exemplos de uso:
    python 00_acquisition_crawlers/export_attrition_table.py --catalog acquisition_catalog.csv
    python 00_acquisition_crawlers/export_attrition_table.py --catalog 00_acquisition_crawlers/acquisition_catalog.template.csv --output-dir tables_out
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

TARGET_ORDERS: Tuple[str, ...] = (
    "Amphipoda",
    "Cumacea",
    "Isopoda",
    "Mysida",
    "Tanaidacea",
)

_OBTAINED_VALUES = {"obtained", "obtained_oa", "obtained_author", "downloaded", "ok", "success"}
_PAYWALL_VALUES = {"paywall", "paywall_non_oa", "non_oa", "closed", "closed_paywall"}
_UNAVAILABLE_VALUES = {"unavailable", "unavailable_legacy", "offline_legacy", "not_found", "legacy"}


def _norm(val: Optional[str]) -> str:
    return (val or "").strip().lower()


def _resolve_order(raw_order: Optional[str]) -> str:
    first = _norm(raw_order).split(";")[0].strip()
    for target in TARGET_ORDERS:
        if first == target.lower():
            return target
    return "Other"


def _classify_acquisition(raw_status: Optional[str], raw_avail: Optional[str]) -> str:
    st = _norm(raw_status)
    av = _norm(raw_avail)
    if st in _OBTAINED_VALUES:
        return "obtained"
    if st in _PAYWALL_VALUES or av in {"closed_paywall", "paywall", "non_oa"}:
        return "paywall_non_oa"
    if st in _UNAVAILABLE_VALUES or av in {"unavailable", "not_found", "legacy"}:
        return "unavailable_legacy"
    return "pending"


def _load_catalog(catalog_path: Path) -> List[Dict[str, str]]:
    if not catalog_path.is_file():
        raise FileNotFoundError(f"Catálogo não encontrado: {catalog_path}")
    with catalog_path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def build_attrition_rows(records: Iterable[Dict[str, str]]) -> List[Dict[str, object]]:
    """Agrega estatísticas de aquisição e atrito por ordem."""
    buckets: Dict[str, Counter[str]] = {order: Counter() for order in TARGET_ORDERS}
    avail_buckets: Dict[str, Counter[str]] = {order: Counter() for order in TARGET_ORDERS}

    for rec in records:
        order = _resolve_order(rec.get("order"))
        if order not in buckets:
            buckets[order] = Counter()
            avail_buckets[order] = Counter()
        category = _classify_acquisition(rec.get("acquisition_status"), rec.get("availability_status"))
        buckets[order]["identified"] += 1
        buckets[order][category] += 1
        avail = _norm(rec.get("availability_status")) or "unknown"
        avail_buckets[order][avail] += 1

    ordered_keys = list(TARGET_ORDERS)
    if "Other" in buckets and buckets["Other"]["identified"] > 0:
        ordered_keys.append("Other")

    rows: List[Dict[str, object]] = []
    totals: Counter[str] = Counter()
    for order in ordered_keys:
        c = buckets[order]
        for k in ("identified", "obtained", "paywall_non_oa", "unavailable_legacy", "pending"):
            totals[k] += c[k]
        avail_summary = "; ".join(
            f"{k}:{v}" for k, v in sorted(avail_buckets[order].items())
        ) or "none"
        pct = (c["obtained"] / c["identified"] * 100.0) if c["identified"] > 0 else 0.0
        rows.append({
            "order": order,
            "total_identified": c["identified"],
            "pdfs_obtained": c["obtained"],
            "obtained_pct": round(pct, 1),
            "not_obtained_paywall_non_oa": c["paywall_non_oa"],
            "not_obtained_unavailable_legacy": c["unavailable_legacy"],
            "pending": c["pending"],
            "current_availability_status": avail_summary,
        })

    total_pct = (totals["obtained"] / totals["identified"] * 100.0) if totals["identified"] > 0 else 0.0
    rows.append({
        "order": "TOTAL",
        "total_identified": totals["identified"],
        "pdfs_obtained": totals["obtained"],
        "obtained_pct": round(total_pct, 1),
        "not_obtained_paywall_non_oa": totals["paywall_non_oa"],
        "not_obtained_unavailable_legacy": totals["unavailable_legacy"],
        "pending": totals["pending"],
        "current_availability_status": "aggregated",
    })
    return rows


def write_outputs(rows: List[Dict[str, object]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "order",
        "total_identified",
        "pdfs_obtained",
        "obtained_pct",
        "not_obtained_paywall_non_oa",
        "not_obtained_unavailable_legacy",
        "pending",
        "current_availability_status",
    ]

    csv_out = output_dir / "table1_attrition_by_order.csv"
    with csv_out.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    md_lines = [
        "# Table 1 — Aquisição e Atrito por Ordem (Peracarida)",
        "",
        "| Ordem | Identificados | PDFs Obtidos | % Obtido | Não Obtido (Paywall/Non-OA) | Não Obtido (Indisp./Legado) | Pendente | Disponibilidade Atual |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in rows:
        name = f"**{r['order']}**" if r["order"] == "TOTAL" else str(r["order"])
        md_lines.append(
            f"| {name} | {r['total_identified']} | {r['pdfs_obtained']} | {r['obtained_pct']:.1f}% "
            f"| {r['not_obtained_paywall_non_oa']} | {r['not_obtained_unavailable_legacy']} "
            f"| {r['pending']} | `{r['current_availability_status']}` |"
        )
    md_lines.append("")
    (output_dir / "table1_attrition_by_order.md").write_text("\n".join(md_lines), encoding="utf-8")

    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Aquisição e atrito do acervo taxonômico por ordem de Peracarida.}",
        r"\label{tab:attrition_by_order}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Ordem & Identificados & Obtidos & Obtido (\%) & Paywall (non-OA) & Indisp./Legado & Pendente \\",
        r"\midrule",
    ]
    for r in rows:
        if r["order"] == "TOTAL":
            tex_lines.append(r"\midrule")
            lbl = r"\textbf{Total}"
        else:
            lbl = str(r["order"])
        tex_lines.append(
            f"{lbl} & {r['total_identified']} & {r['pdfs_obtained']} & {r['obtained_pct']:.1f} "
            f"& {r['not_obtained_paywall_non_oa']} & {r['not_obtained_unavailable_legacy']} & {r['pending']} \\\\"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    (output_dir / "table1_attrition_by_order.tex").write_text("\n".join(tex_lines), encoding="utf-8")


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gera tabela de atrito por ordem (CSV, Markdown e LaTeX) a partir de acquisition_catalog.csv."
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=Path("acquisition_catalog.csv"),
        help="Caminho para acquisition_catalog.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("tables_out"),
        help="Pasta de saída (padrão: tables_out).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    records = _load_catalog(args.catalog)
    rows = build_attrition_rows(records)
    write_outputs(rows, args.output_dir)
    print(f"Table 1 gerada em: {args.output_dir} ({len(records)} registros de catálogo lidos)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
