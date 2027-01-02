#!/usr/bin/env python3
"""Gera tabela simples de auditoria de completude por espécie após a limpeza visual.

Cruza:
- ``peracarida_multimodal_binding_vlm.csv`` (binding multimodal atual)
- ``peracarida_descricoes_vlm.csv`` (metadados ``pdf_file``, ``doi``, ``true_year`` e blocos)
- ``master_index.csv`` (fallback de ``doi`` / ``pdf_file`` por ``sha256``)
- ``quarantine_records.json`` e ``visual_gate_report.csv`` (desconsidera PNGs reprovados)

Saídas geradas em ``--output-dir`` (padrão: ``species_audit_out/``):
- ``species_completeness_audit.csv`` (UTF-8-SIG, ordenado por ``order``, ``genus``, ``species_name``)
- ``species_completeness_summary.md`` (resumo rápido por ordem)

Regra de ``has_body_description``:
  ``SIM`` quando pelo menos 3 dos 4 blocos macroscópicos (``diagnosis_habitus``,
  ``carapace_cephalon``, ``thorax_pereon``, ``abdomen_pleon_telson``) estão
  preenchidos (não vazios).

Exemplos de uso:
    python build_species_audit_table.py \
      --binding peracarida_multimodal_binding_vlm.csv \
      --descriptions peracarida_descricoes_vlm.csv \
      --master-index master_index.csv \
      --quarantine quarantine_records.json \
      --visual-gate visual_gate_report.csv \
      --output-dir species_audit_out
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from collections import Counter, defaultdict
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

CANONICAL_VIEW_BY_ORDER: Dict[str, str] = {
    "Amphipoda": "lateral",
    "Isopoda": "dorsal",
    "Tanaidacea": "dorsal",
    "Cumacea": "lateral_or_dorsal",
    "Mysida": "lateral_or_dorsal",
}

OUTPUT_COLUMNS: Tuple[str, ...] = (
    "order",
    "genus",
    "species_name",
    "reference_author_year",
    "pdf_file",
    "doi",
    "has_lateral_img",
    "has_dorsal_img",
    "has_body_description",
    "canonical_view_required",
    "canonical_view_present",
    "completeness_tier",
    "missing_reason",
    "missing_reason_refined",
    "binding_perfect",
    "missing_summary",
    "provenance_guard_status",
)


def _clean_str(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"nan", "none", "null"} else text


def _read_csv(path: Optional[Path]) -> List[Dict[str, str]]:
    if path is None or not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _load_blocked_pngs(
    quarantine_path: Optional[Path],
    visual_gate_path: Optional[Path],
    rescue_list_path: Optional[Path] = None,
) -> Set[str]:
    blocked: Set[str] = set()
    if quarantine_path is not None and quarantine_path.is_file():
        try:
            data = json.loads(quarantine_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for rec in data.get("img_records", []):
                    if isinstance(rec, dict) and rec.get("image_file"):
                        blocked.add(Path(_clean_str(rec["image_file"])).name.lower())
        except Exception as exc:
            print(f"  ⚠️ Falha ao ler {quarantine_path}: {str(exc)[:120]}")

    if visual_gate_path is not None and visual_gate_path.is_file():
        try:
            for row in _read_csv(visual_gate_path):
                if _clean_str(row.get("final_status")).upper() == "REJECT":
                    fname = _clean_str(row.get("image_file"))
                    if fname:
                        blocked.add(Path(fname).name.lower())
        except Exception as exc:
            print(f"  ⚠️ Falha ao ler {visual_gate_path}: {str(exc)[:120]}")

    # Desbloqueia imagens oficialmente resgatadas via rescue_list.json
    candidates: List[Path] = []
    if rescue_list_path is not None:
        candidates.append(rescue_list_path)
    else:
        candidates.extend([Path("visual_gate_out/rescue_list.json"), Path("rescue_list.json")])
    for cand in candidates:
        if not cand.is_file():
            continue
        try:
            rdata = json.loads(cand.read_text(encoding="utf-8"))
            rescued = {
                Path(_clean_str(fn)).name.lower()
                for fn in rdata.get("rescued_filenames", [])
                if _clean_str(fn)
            }
            if rescued:
                blocked -= rescued
                print(f"  🛟 Resgatadas via {cand}: {len(rescued)} PNG(s) removidos do bloqueio.")
            break
        except Exception as exc:
            print(f"  ⚠️ Falha ao ler {cand}: {str(exc)[:120]}")

    return blocked


def _split_views(raw: Any) -> List[str]:
    text = _clean_str(raw)
    if not text:
        return []
    return [p.strip() for p in text.split(";") if p.strip()]


def _extract_reference_author_year(pdf_file: str, true_year: str, doi: str) -> str:
    """Extrai referência curta ``Autor, Ano`` a partir de ``pdf_file`` / ``true_year`` / ``doi``."""
    base = Path(pdf_file).name if pdf_file else ""
    year_clean = re.sub(r"\.0$", "", _clean_str(true_year))

    # Padrão comum do acervo: 2018_Petrescu_abc12345.pdf
    m = re.match(r"^(\d{4})_([A-Za-zÀ-ÿ\-]+)", base)
    if m:
        yr, author = m.group(1), m.group(2).strip("_-")
        if yr == "0000" and year_clean:
            yr = year_clean
        return f"{author}, {yr}"

    # Fallback: Autor + Ano
    if base:
        stem = Path(base).stem
        if year_clean:
            return f"{stem} ({year_clean})"
        return stem
    if year_clean:
        return year_clean
    if doi:
        return doi
    return ""


def _extract_genus(species_name: str) -> str:
    tokens = [t.strip(".,;:()") for t in _clean_str(species_name).split() if t.strip(".,;:()")]
    return tokens[0] if tokens else ""


def _classify_missing(has_lat: bool, has_dor: bool, has_desc: bool) -> str:
    if has_lat and has_dor and has_desc:
        return "OK"
    if not has_lat and not has_dor and not has_desc:
        return "REFAZER_CROP_E_TEXTO"
    if not has_lat and not has_dor:
        return "FALTA_LATERAL_E_DORSAL"
    if not has_lat and not has_desc:
        return "FALTA_LATERAL_E_TEXTO"
    if not has_dor and not has_desc:
        return "FALTA_DORSAL_E_TEXTO"
    if not has_lat:
        return "FALTA_LATERAL"
    if not has_dor:
        return "FALTA_DORSAL"
    return "FALTA_TEXTO"


def _get_canonical_view_required(order: str) -> str:
    return CANONICAL_VIEW_BY_ORDER.get(order, "lateral_or_dorsal")


def _is_canonical_present(canonical_req: str, has_lat: bool, has_dor: bool) -> bool:
    if canonical_req == "lateral":
        return has_lat
    if canonical_req == "dorsal":
        return has_dor
    return has_lat or has_dor


def _classify_tier(has_lat: bool, has_dor: bool, has_desc: bool, canonical_present: bool) -> str:
    if has_lat and has_dor and has_desc:
        return "TIER_1_GOLD_DUAL_VIEW"
    if canonical_present and has_desc:
        return "TIER_2_SILVER_CANONICAL"
    return "TIER_3_BRONZE_INCOMPLETE"


def _classify_missing_reason(
    tier: str,
    canonical_present: bool,
    has_desc: bool,
    lost_lat: bool,
    lost_dor: bool,
) -> str:
    if tier == "TIER_1_GOLD_DUAL_VIEW":
        return "OK"
    if not canonical_present and not has_desc:
        return "MISSING_CANONICAL_AND_TEXT"
    if canonical_present and not has_desc:
        return "MISSING_TEXT"
    if lost_lat or lost_dor:
        return "CANDIDATE_EXTRACTION_LOSS"
    return "LIKELY_LITERATURE_ABSENCE"


def _classify_missing_reason_refined(
    order: str,
    missing_reason: str,
    has_lat: bool,
    has_dor: bool,
    canonical_present: bool,
) -> str:
    """Refina ``LIKELY_LITERATURE_ABSENCE`` em duas subcategorias taxonômicas.

    - ``Amphipoda`` (canônica = ``lateral_body``): tem lateral e falta dorsal -> ``LIKELY_CONVENTION_SINGLE_VIEW``.
    - ``Isopoda`` e ``Tanaidacea`` (canônica = ``dorsal_body``): tem dorsal e falta lateral -> ``LIKELY_CONVENTION_SINGLE_VIEW``.
    - ``Cumacea`` e ``Mysida`` (duas vistas comuns) OU qualquer espécie sem a própria vista canônica -> ``TRUE_LITERATURE_ABSENCE``.
    """
    if missing_reason != "LIKELY_LITERATURE_ABSENCE":
        return missing_reason
    if not canonical_present:
        return "TRUE_LITERATURE_ABSENCE"
    if order == "Amphipoda" and has_lat and not has_dor:
        return "LIKELY_CONVENTION_SINGLE_VIEW"
    if order in {"Isopoda", "Tanaidacea"} and has_dor and not has_lat:
        return "LIKELY_CONVENTION_SINGLE_VIEW"
    return "TRUE_LITERATURE_ABSENCE"


def _has_body_desc(row: Dict[str, Any], fallback_desc: Optional[Dict[str, str]]) -> bool:
    filled = 0
    for field in MACROSCOPIC_FIELDS:
        val = _clean_str(row.get(field))
        if not val and fallback_desc:
            val = _clean_str(fallback_desc.get(field))
        if val:
            filled += 1
    return filled >= 3


def build_audit_tables(
    binding_rows: Sequence[Dict[str, str]],
    desc_rows: Sequence[Dict[str, str]],
    index_rows: Sequence[Dict[str, str]],
    blocked_pngs: Set[str],
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    """Constrói as linhas do CSV por espécie e as estatísticas por ordem."""
    desc_by_id: Dict[str, Dict[str, str]] = {}
    desc_by_sha_sp: Dict[Tuple[str, str], Dict[str, str]] = {}
    for dr in desc_rows:
        sid = _clean_str(dr.get("species_id"))
        if sid:
            desc_by_id[sid] = dr
        sha = _clean_str(dr.get("pdf_sha256"))
        sp = _clean_str(dr.get("species_name")).lower()
        if sha and sp:
            desc_by_sha_sp[(sha, sp)] = dr

    index_by_sha: Dict[str, Dict[str, str]] = {}
    for ir in index_rows:
        sha = _clean_str(ir.get("sha256"))
        if sha:
            index_by_sha[sha] = ir

    audit_rows: List[Dict[str, str]] = []
    stats_by_order: Dict[str, Counter[str]] = defaultdict(Counter)
    missing_counter: Counter[str] = Counter()

    for br in binding_rows:
        sid = _clean_str(br.get("species_id"))
        sha = _clean_str(br.get("pdf_sha256"))
        sp_name = _clean_str(br.get("species_name"))
        desc_meta = desc_by_id.get(sid) or desc_by_sha_sp.get((sha, sp_name.lower()))
        if not sha and desc_meta:
            sha = _clean_str(desc_meta.get("pdf_sha256"))
        idx_meta = index_by_sha.get(sha)

        order = (
            _clean_str(br.get("order_corrected"))
            or (_clean_str(desc_meta.get("order_corrected")) if desc_meta else "")
            or "Other"
        )
        genus = _extract_genus(sp_name)
        pdf_file = (
            (_clean_str(desc_meta.get("pdf_file")) if desc_meta else "")
            or (
                os.path.basename(_clean_str(idx_meta.get("saved_paths")).split(";")[0].strip())
                if idx_meta and _clean_str(idx_meta.get("saved_paths"))
                else ""
            )
        )
        doi = (
            (_clean_str(desc_meta.get("doi")) if desc_meta else "")
            or (_clean_str(idx_meta.get("doi")) if idx_meta else "")
        )
        true_year = _clean_str(desc_meta.get("true_year")) if desc_meta else ""
        ref_author_year = _extract_reference_author_year(pdf_file, true_year, doi)

        raw_lat = _split_views(br.get("lateral_views"))
        raw_dor = _split_views(br.get("dorsal_views"))
        clean_lat = [p for p in raw_lat if Path(p).name.lower() not in blocked_pngs]
        clean_dor = [p for p in raw_dor if Path(p).name.lower() not in blocked_pngs]

        had_lat = bool(raw_lat)
        had_dor = bool(raw_dor)
        has_lat = bool(clean_lat)
        has_dor = bool(clean_dor)
        lost_lat = had_lat and not has_lat
        lost_dor = had_dor and not has_dor
        has_desc = _has_body_desc(br, desc_meta)
        canonical_req = _get_canonical_view_required(order)
        canonical_present = _is_canonical_present(canonical_req, has_lat, has_dor)
        tier = _classify_tier(has_lat, has_dor, has_desc, canonical_present)
        missing_reason = _classify_missing_reason(tier, canonical_present, has_desc, lost_lat, lost_dor)
        missing_reason_refined = _classify_missing_reason_refined(
            order, missing_reason, has_lat, has_dor, canonical_present
        )
        perfect = has_lat and has_dor and has_desc
        missing = _classify_missing(has_lat, has_dor, has_desc)
        prov_status = _clean_str(br.get("provenance_guard_status")) or "CHECK_SPECIMEN_MIX"

        audit_rows.append({
            "order": order,
            "genus": genus,
            "species_name": sp_name,
            "reference_author_year": ref_author_year,
            "pdf_file": pdf_file,
            "doi": doi,
            "has_lateral_img": "SIM" if has_lat else "NÃO",
            "has_dorsal_img": "SIM" if has_dor else "NÃO",
            "has_body_description": "SIM" if has_desc else "NÃO",
            "canonical_view_required": canonical_req,
            "canonical_view_present": "SIM" if canonical_present else "NÃO",
            "completeness_tier": tier,
            "missing_reason": missing_reason,
            "missing_reason_refined": missing_reason_refined,
            "binding_perfect": "SIM" if perfect else "NÃO",
            "missing_summary": missing,
            "provenance_guard_status": prov_status,
        })

        c = stats_by_order[order]
        c["total"] += 1
        c[tier] += 1
        c[f"reason_{missing_reason}"] += 1
        c[f"refined_{missing_reason_refined}"] += 1
        if perfect:
            c["perfect"] += 1
        if not has_lat:
            c["missing_lat"] += 1
        if not has_dor:
            c["missing_dor"] += 1
        if not has_desc:
            c["missing_desc"] += 1
        if lost_lat:
            c["lost_lat_cleaning"] += 1
        if lost_dor:
            c["lost_dor_cleaning"] += 1
        if lost_lat or lost_dor:
            c["lost_any_img_cleaning"] += 1
        if prov_status == "SAFE_SINGLE_TYPE":
            c["safe_single_type"] += 1
        missing_counter[missing] += 1

    tier_counter = Counter(r["completeness_tier"] for r in audit_rows)
    reason_counter = Counter(r["missing_reason"] for r in audit_rows)
    refined_reason_counter = Counter(r["missing_reason_refined"] for r in audit_rows)

    audit_rows.sort(
        key=lambda r: (r["order"].lower(), r["genus"].lower(), r["species_name"].lower())
    )
    summary = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "blocked_png_count": len(blocked_pngs),
        "total_species": len(audit_rows),
        "stats_by_order": stats_by_order,
        "missing_counter": missing_counter,
        "tier_counter": tier_counter,
        "reason_counter": reason_counter,
        "refined_reason_counter": refined_reason_counter,
    }
    return audit_rows, summary


def render_summary_markdown(summary: Dict[str, Any]) -> str:
    stats_by_order: Dict[str, Counter[str]] = summary["stats_by_order"]
    missing_counter: Counter[str] = summary["missing_counter"]
    tier_counter: Counter[str] = summary.get("tier_counter", Counter())
    reason_counter: Counter[str] = summary.get("reason_counter", Counter())
    refined_reason_counter: Counter[str] = summary.get("refined_reason_counter", Counter())

    ordered_keys = [o for o in TARGET_ORDERS if o in stats_by_order]
    for o in sorted(stats_by_order.keys()):
        if o not in ordered_keys:
            ordered_keys.append(o)

    tot: Counter[str] = Counter()
    lines = [
        "# Resumo de Completude por Espécie (3 Tiers Sensíveis ao Táxon)",
        "",
        f"- **Gerado em:** `{summary['generated_utc']}`",
        f"- **PNGs desconsiderados (quarentena / `visual_gate`):** **{summary['blocked_png_count']}**",
        f"- **Total de espécies no binding:** **{summary['total_species']}**",
        "- **Vistas canônicas por ordem:** `Amphipoda`: `lateral` | `Isopoda`: `dorsal` | `Tanaidacea`: `dorsal` | `Cumacea`: `lateral_or_dorsal` | `Mysida`: `lateral_or_dorsal`.",
        "- **Critério `has_body_description = SIM`:** pelo menos 3 dos 4 blocos macroscópicos preenchidos.",
        "",
        "## 1. Resumo por Ordem (3 Tiers)",
        "",
        "| Ordem | Total | `TIER_1_GOLD_DUAL_VIEW` | `TIER_2_SILVER_CANONICAL` | `TIER_3_BRONZE_INCOMPLETE` | `binding_perfect` (histórico) | `CANDIDATE_EXTRACTION_LOSS` | `LIKELY_CONVENTION_SINGLE_VIEW` | `TRUE_LITERATURE_ABSENCE` | `LIKELY_LITERATURE_ABSENCE` (legado) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for order in ordered_keys:
        c = stats_by_order[order]
        tot += c
        t1 = c["TIER_1_GOLD_DUAL_VIEW"]
        t2 = c["TIER_2_SILVER_CANONICAL"]
        t3 = c["TIER_3_BRONZE_INCOMPLETE"]
        bp = c["perfect"]
        cand_loss = c["reason_CANDIDATE_EXTRACTION_LOSS"]
        conv_single = c["refined_LIKELY_CONVENTION_SINGLE_VIEW"]
        true_abs = c["refined_TRUE_LITERATURE_ABSENCE"]
        lit_abs = c["reason_LIKELY_LITERATURE_ABSENCE"]
        pct = (bp / c["total"] * 100.0) if c["total"] > 0 else 0.0
        lines.append(
            f"| {order} | {c['total']} | {t1} | {t2} | {t3} "
            f"| {bp} ({pct:.1f}%) | {cand_loss} | {conv_single} | {true_abs} | {lit_abs} |"
        )
    tot_pct = (tot["perfect"] / tot["total"] * 100.0) if tot["total"] > 0 else 0.0
    lines.append(
        f"| **TOTAL** | **{tot['total']}** | **{tot['TIER_1_GOLD_DUAL_VIEW']}** "
        f"| **{tot['TIER_2_SILVER_CANONICAL']}** | **{tot['TIER_3_BRONZE_INCOMPLETE']}** "
        f"| **{tot['perfect']} ({tot_pct:.1f}%)** | **{tot['reason_CANDIDATE_EXTRACTION_LOSS']}** "
        f"| **{tot['refined_LIKELY_CONVENTION_SINGLE_VIEW']}** | **{tot['refined_TRUE_LITERATURE_ABSENCE']}** "
        f"| **{tot['reason_LIKELY_LITERATURE_ABSENCE']}** |"
    )

    lines.extend([
        "",
        "## 2. Distribuição por Tier (`completeness_tier`)",
        "",
        "| Tier | Quantidade |",
        "| :--- | ---: |",
    ])
    for label in ("TIER_1_GOLD_DUAL_VIEW", "TIER_2_SILVER_CANONICAL", "TIER_3_BRONZE_INCOMPLETE"):
        lines.append(f"| `{label}` | {tier_counter.get(label, 0)} |")

    lines.extend([
        "",
        "## 3. Motivo da Ausência Refinado (`missing_reason_refined`)",
        "",
        "| Motivo Refinado | Quantidade |",
        "| :--- | ---: |",
    ])
    for label, count in refined_reason_counter.most_common():
        lines.append(f"| `{label}` | {count} |")

    lines.extend([
        "",
        "### 3.1. Motivo da Ausência Legado (`missing_reason`)",
        "",
        "| Motivo Legado | Quantidade |",
        "| :--- | ---: |",
    ])
    for label, count in reason_counter.most_common():
        lines.append(f"| `{label}` | {count} |")

    lines.extend([
        "",
        "## 4. Distribuição de Pendências Legadas (`missing_summary`)",
        "",
        "| Categoria | Quantidade |",
        "| :--- | ---: |",
    ])
    for label, count in missing_counter.most_common():
        lines.append(f"| `{label}` | {count} |")

    lines.extend([
        "",
        "## 5. Arquivo Detalhado",
        "",
        "- `species_completeness_audit.csv` — ordenado por `order`, `genus`, `species_name` (UTF-8-SIG).",
        "",
    ])
    return "\n".join(lines)


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gera species_completeness_audit.csv e species_completeness_summary.md após limpeza visual."
    )
    parser.add_argument("--binding", type=Path, default=Path("peracarida_multimodal_binding_vlm.csv"))
    parser.add_argument("--descriptions", type=Path, default=Path("peracarida_descricoes_vlm.csv"))
    parser.add_argument("--master-index", type=Path, default=Path("master_index.csv"))
    parser.add_argument("--quarantine", type=Path, default=Path("quarantine_records.json"))
    parser.add_argument("--visual-gate", type=Path, default=Path("visual_gate_report.csv"))
    parser.add_argument("--rescue-list", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("species_audit_out"))
    args = parser.parse_args(list(argv) if argv is not None else None)

    binding_rows = _read_csv(args.binding)
    desc_rows = _read_csv(args.descriptions)
    index_rows = _read_csv(args.master_index)
    blocked_pngs = _load_blocked_pngs(args.quarantine, args.visual_gate, args.rescue_list)

    if not binding_rows:
        raise FileNotFoundError(f"Arquivo de binding vazio ou não encontrado: {args.binding}")

    audit_rows, summary = build_audit_tables(binding_rows, desc_rows, index_rows, blocked_pngs)

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_out = out_dir / "species_completeness_audit.csv"
    with csv_out.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(OUTPUT_COLUMNS))
        writer.writeheader()
        writer.writerows(audit_rows)

    md_out = out_dir / "species_completeness_summary.md"
    md_out.write_text(render_summary_markdown(summary), encoding="utf-8")

    print("=" * 68)
    print("AUDITORIA DE COMPLETUDE POR ESPÉCIE CONCLUÍDA")
    print("=" * 68)
    print(f"PNGs bloqueados (quarentena/visual_gate): {len(blocked_pngs)}")
    print(f"Espécies auditadas: {len(audit_rows)}")
    print(f"Resumo missing_summary: {dict(summary['missing_counter'])}")
    print(f"CSV: {csv_out}")
    print(f"MD:  {md_out}")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
