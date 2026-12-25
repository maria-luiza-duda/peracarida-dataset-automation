#!/usr/bin/env python3
"""Estágio 1 — Descoberta & Monitoramento de Artigos (Living Dataset Peracarida).

Esqueleto seguro e sem novas dependências (apenas biblioteca padrão do Python)
para manter o acervo atualizado ao longo do tempo:

1. **Deduplicação** contra ``master_index.csv`` e ``acquisition_catalog.csv`` por
   ``doi`` (normalizado) e ``pdf_sha256``.
2. **Re-checagem de Open Access** (opcional ``--recheck-oa``): consulta a API
   pública do Unpaywall (quando ``UNPAYWALL_EMAIL`` está configurada) para
   artigos marcados como ``paywall_non_oa`` ou ``unavailable_legacy`` e sinaliza
   aqueles que se tornaram Open Access.
3. **Descoberta de novas descrições** (opcional ``--discover-new``): consulta a
   API pública do Crossref para publicações recentes das 5 ordens de Peracarida
   (Amphipoda, Cumacea, Isopoda, Mysida, Tanaidacea) com termos taxonômicos
   (``sp. nov.`` / ``n. sp.`` / ``new species``).

Por padrão roda em modo seguro (``--dry-run`` implícito se ``--apply`` não for
informado), gravando apenas relatórios em ``discovery_out/`` sem alterar o
``master_index.csv`` nem o ``checkpoint_vlm.json``.

Exemplos de uso:
    python discover_new_papers.py --catalog acquisition_catalog.csv --master-index master_index.csv --dry-run
    python discover_new_papers.py --catalog acquisition_catalog.csv --recheck-oa --max-recheck 20 --discover-new --since-year 2025
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

TARGET_ORDERS: Tuple[str, ...] = (
    "Amphipoda",
    "Cumacea",
    "Isopoda",
    "Mysida",
    "Tanaidacea",
)

_RECHECK_STATUSES = {"paywall_non_oa", "paywall", "non_oa", "unavailable_legacy", "unavailable"}


def normalize_doi(doi: Optional[str]) -> str:
    """Normaliza DOI para comparação/deduplicação."""
    text = (doi or "").strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if text.startswith(prefix):
            text = text[len(prefix) :].strip()
    return text


def _read_csv(path: Optional[Path]) -> List[Dict[str, str]]:
    if path is None or not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: Path, rows: List[Dict[str, str]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _http_get_json(url: str, timeout: int = 15) -> Optional[Dict]:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "peracarida-dataset-automation/1.0 (living-dataset-monitor)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
        print(f"  ⚠️ Falha na consulta externa ({url[:90]}): {str(exc)[:120]}")
        return None


def recheck_open_access(
    catalog_rows: List[Dict[str, str]],
    email: str,
    max_recheck: int = 20,
) -> List[Dict[str, str]]:
    """Verifica via Unpaywall se artigos antes fechados/indisponíveis viraram OA."""
    if not email:
        print("  ℹ️ UNPAYWALL_EMAIL não configurada — pulando re-checagem online de Open Access.")
        return []

    promoted: List[Dict[str, str]] = []
    checked = 0
    for row in catalog_rows:
        if checked >= max_recheck:
            break
        status = (row.get("acquisition_status") or "").strip().lower()
        doi = normalize_doi(row.get("doi"))
        if status not in _RECHECK_STATUSES or not doi:
            continue

        url = f"https://api.unpaywall.org/v2/{urllib.parse.quote(doi)}?email={urllib.parse.quote(email)}"
        data = _http_get_json(url)
        checked += 1
        if not data:
            continue
        if data.get("is_oa"):
            best = data.get("best_oa_location") or {}
            oa_url = best.get("url_for_pdf") or best.get("url") or ""
            promoted.append({
                "order": row.get("order", ""),
                "doi": doi,
                "title": row.get("title", ""),
                "previous_status": status,
                "new_status": "open_access_detected",
                "oa_url": oa_url,
                "checked_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            })
    print(f"  🔎 Re-checagem OA concluída: {checked} verificados | {len(promoted)} agora Open Access.")
    return promoted


def discover_recent_crossref(
    known_dois: Set[str],
    since_year: int = 2025,
    rows_per_order: int = 10,
) -> List[Dict[str, str]]:
    """Consulta Crossref por descrições taxonômicas recentes nas 5 ordens."""
    candidates: List[Dict[str, str]] = []
    seen_new: Set[str] = set()

    for order in TARGET_ORDERS:
        query = urllib.parse.quote(f'{order} "sp. nov." OR "new species"')
        url = (
            f"https://api.crossref.org/works?query.bibliographic={query}"
            f"&filter=from-pub-date:{since_year}-01-01,type:journal-article"
            f"&rows={rows_per_order}"
        )
        data = _http_get_json(url)
        if not data:
            continue
        items = (data.get("message") or {}).get("items") or []
        for item in items:
            doi = normalize_doi(item.get("DOI"))
            if not doi or doi in known_dois or doi in seen_new:
                continue
            seen_new.add(doi)
            title_list = item.get("title") or [""]
            issued = (item.get("issued") or {}).get("date-parts") or [[None]]
            year = str(issued[0][0] or "") if issued and issued[0] else ""
            candidates.append({
                "order": order,
                "doi": doi,
                "year": year,
                "title": str(title_list[0]).strip(),
                "source_api": "crossref",
                "status": "candidate_new",
            })
    print(f"  🆕 Descoberta Crossref concluída: {len(candidates)} novos candidatos deduplicados.")
    return candidates


def render_report(
    known_dois_count: int,
    known_shas_count: int,
    promoted: List[Dict[str, str]],
    candidates: List[Dict[str, str]],
    dry_run: bool,
) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "# Relatório de Descoberta & Monitoramento (Estágio 1 — Living Dataset)",
        "",
        f"- **Gerado em:** {now}",
        f"- **Modo:** `{'DRY-RUN' if dry_run else 'ATIVO'}`",
        f"- **Base deduplicação:** {known_dois_count} DOIs conhecidos | {known_shas_count} SHA-256 conhecidos",
        f"- **Artigos promovidos para Open Access:** {len(promoted)}",
        f"- **Novos candidatos descobertos:** {len(candidates)}",
        "",
        "## Próximo passo",
        "",
        "Após revisão humana/automatizada dos candidatos OA válidos, os novos PDFs são adicionados ao `master_index.csv` (Estágio 2 — `run_daily_batch.py`) sem duplicar `doi` ou `pdf_sha256`.",
        "",
    ]
    return "\n".join(lines)


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Monitora novas descrições de Peracarida e re-checa artigos fechados para transição a Open Access."
    )
    parser.add_argument("--catalog", type=Path, default=Path("acquisition_catalog.csv"), help="Caminho de acquisition_catalog.csv.")
    parser.add_argument("--master-index", type=Path, default=Path("master_index.csv"), help="Caminho de master_index.csv.")
    parser.add_argument("--output-dir", type=Path, default=Path("discovery_out"), help="Pasta de saída dos relatórios.")
    parser.add_argument("--recheck-oa", action="store_true", help="Re-checa artigos paywall/unavailable via Unpaywall.")
    parser.add_argument("--max-recheck", type=int, default=20, help="Limite de artigos re-checados por execução.")
    parser.add_argument("--discover-new", action="store_true", help="Consulta Crossref por novas descrições das 5 ordens.")
    parser.add_argument("--since-year", type=int, default=2025, help="Ano inicial para descoberta no Crossref.")
    parser.add_argument("--rows-per-order", type=int, default=10, help="Máximo de itens retornados por ordem no Crossref.")
    parser.add_argument("--dry-run", action="store_true", help="Apenas gera relatório de monitoramento sem alterar arquivos de índice.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    catalog_rows = _read_csv(args.catalog)
    index_rows = _read_csv(args.master_index)

    known_dois: Set[str] = {
        normalize_doi(r.get("doi")) for r in (*catalog_rows, *index_rows) if normalize_doi(r.get("doi"))
    }
    known_shas: Set[str] = {
        (r.get("sha256") or r.get("pdf_sha256") or "").strip().lower()
        for r in (*catalog_rows, *index_rows)
        if (r.get("sha256") or r.get("pdf_sha256") or "").strip()
    }

    promoted: List[Dict[str, str]] = []
    candidates: List[Dict[str, str]] = []

    if args.recheck_oa:
        email = os.environ.get("UNPAYWALL_EMAIL", "").strip()
        promoted = recheck_open_access(catalog_rows, email=email, max_recheck=args.max_recheck)
    else:
        print("  ℹ️ Re-checagem OA desativada (use --recheck-oa para habilitar).")

    if args.discover_new:
        candidates = discover_recent_crossref(
            known_dois=known_dois,
            since_year=args.since_year,
            rows_per_order=args.rows_per_order,
        )
    else:
        print("  ℹ️ Descoberta Crossref desativada (use --discover-new para habilitar).")

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(
        out_dir / "oa_transitions.csv",
        promoted,
        ["order", "doi", "title", "previous_status", "new_status", "oa_url", "checked_utc"],
    )
    _write_csv(
        out_dir / "new_candidates.csv",
        candidates,
        ["order", "doi", "year", "title", "source_api", "status"],
    )
    report_md = render_report(
        known_dois_count=len(known_dois),
        known_shas_count=len(known_shas),
        promoted=promoted,
        candidates=candidates,
        dry_run=args.dry_run or True,
    )
    (out_dir / "discovery_summary.md").write_text(report_md, encoding="utf-8")
    print(f"Relatórios de descoberta salvos em: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
