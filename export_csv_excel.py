#!/usr/bin/env python3
"""Exporta CSVs do pipeline para o formato compatível com o Excel em português.

Lê um arquivo CSV padrão (delimitador ``,``) e grava uma cópia com delimitador
``;`` e codificação ``utf-8-sig`` (UTF-8 com BOM), preservando cada campo em
uma coluna separada ao abrir diretamente no Microsoft Excel em português.

Exemplos de uso:
    python export_csv_excel.py peracarida_descricoes_vlm.csv
    python export_csv_excel.py work/peracarida_descricoes_vlm.csv -o work/peracarida_descricoes_vlm_excel.csv
    python export_csv_excel.py work/peracarida_descricoes_vlm.csv work/peracarida_imagens_vlm.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable, Optional


def export_csv_for_excel(
    input_path: Path,
    output_path: Optional[Path] = None,
    input_delimiter: str = ",",
    output_delimiter: str = ";",
) -> Path:
    """Converte um CSV para delimitador ``;`` e ``utf-8-sig``."""
    src = Path(input_path)
    if not src.is_file():
        raise FileNotFoundError(f"Arquivo CSV não encontrado: {src}")

    dst = (
        Path(output_path)
        if output_path is not None
        else src.with_name(f"{src.stem}_excel{src.suffix}")
    )
    dst.parent.mkdir(parents=True, exist_ok=True)

    row_count = 0
    with (
        src.open("r", encoding="utf-8-sig", newline="") as fin,
        dst.open("w", encoding="utf-8-sig", newline="") as fout,
    ):
        reader = csv.reader(fin, delimiter=input_delimiter)
        writer = csv.writer(fout, delimiter=output_delimiter, quoting=csv.QUOTE_MINIMAL)
        for row in reader:
            writer.writerow(row)
            row_count += 1

    data_rows = max(0, row_count - 1)
    print(f"Exportado para Excel (PT): {dst} ({data_rows} linhas de dados, delimitador '{output_delimiter}', utf-8-sig)")
    return dst


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Gera cópia de um ou mais arquivos CSV com delimitador ';' e encoding "
            "'utf-8-sig' para abertura correta no Excel em português."
        )
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        default=[Path("peracarida_descricoes_vlm.csv")],
        help="Caminho(s) do(s) CSV(s) de entrada (padrão: peracarida_descricoes_vlm.csv).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Caminho do arquivo de saída (válido apenas quando há um único arquivo de entrada).",
    )
    parser.add_argument(
        "--in-sep",
        default=",",
        help="Delimitador do CSV de entrada (padrão: ',').",
    )
    parser.add_argument(
        "--out-sep",
        default=";",
        help="Delimitador do CSV de saída (padrão: ';').",
    )
    return parser


def main(argv: Optional[Iterable[str]] = None) -> None:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.output is not None and len(args.inputs) != 1:
        parser.error("A opção -o/--output só pode ser usada com um único arquivo de entrada.")

    for src in args.inputs:
        export_csv_for_excel(
            input_path=src,
            output_path=args.output,
            input_delimiter=args.in_sep,
            output_delimiter=args.out_sep,
        )


if __name__ == "__main__":
    main()
