"""Remediador dinâmico para descrições taxonômicas guiado por contrato de Data Quality.

Aplica correções na ordem de menor custo:
1. **Determinísticas (0 chamadas de API):**
   - ``nullify_implausible_length``: remove medidas absurdas fora da faixa do contrato.
   - ``regex_length_from_pdf``: resgata ``body_length_mm`` do texto real do PDF.
   - ``infer_provenance_from_pdf``: corrige ``specimen_provenance_text`` quando há evidência clara no PDF.
   - ``strip_appendix_sentences``: remove sentenças que descrevem apenas peças bucais/apêndices.
   - ``extract_from_pdf_then_gemini``: tenta resgatar o bloco macroscópico no PDF por seção antes de acionar Gemini.
   - ``quarantine_for_review``: marca o registro para quarentena sem destruí-lo.
2. **Gemini sob orçamento (opcional ``--use-gemini``):**
   - Re-extração cirúrgica apenas quando a estratégia exige IA e há cota restante no orçamento da rodada.
"""

from __future__ import annotations

import copy
import math
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from pydantic import BaseModel, Field

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

_SECTION_PATTERNS: Dict[str, str] = {
    "diagnosis_habitus": r"(?:^|\n)\s*(?:Diagnosis|Diagnose|Diagnóstico|Description|Habitus)\s*[:.]?\s*(.{25,900}?)(?=\n\s*(?:Carapace|Cephalon|Pereon|Thorax|Pleon|Uropod|Antenna|Mandible|Maxill|Remarks|Distribution|Etymology|Material)\b|\Z)",
    "carapace_cephalon": r"(?:^|\n)\s*(?:Carapace|Cephalon|Cephalothorax|Carapaça)\s*[:.]?\s*(.{20,700}?)(?=\n\s*(?:Pereon|Thorax|Pleon|Abdomen|Telson|Antenna|Mandible|Maxill|Uropod|Remarks)\b|\Z)",
    "thorax_pereon": r"(?:^|\n)\s*(?:Pereon|Peraeon|Thorax|Pereion)\s*[:.]?\s*(.{20,700}?)(?=\n\s*(?:Pleon|Abdomen|Telson|Antenna|Mandible|Maxill|Pereopod|Uropod|Remarks)\b|\Z)",
    "abdomen_pleon_telson": r"(?:^|\n)\s*(?:Pleon|Abdomen|Pleonites?|Telson)\s*[:.]?\s*(.{20,700}?)(?=\n\s*(?:Antenna|Mandible|Maxill|Pereopod|Pleopod|Uropod|Remarks|Distribution|Etymology)\b|\Z)",
}

_FLAG_TO_FIELD: Dict[str, str] = {
    "MISSING_BLOCK_DIAGNOSIS_HABITUS": "diagnosis_habitus",
    "SHORT_BLOCK_DIAGNOSIS_HABITUS": "diagnosis_habitus",
    "LOW_GROUNDING_DIAGNOSIS_HABITUS": "diagnosis_habitus",
    "MISSING_BLOCK_CARAPACE_CEPHALON": "carapace_cephalon",
    "SHORT_BLOCK_CARAPACE_CEPHALON": "carapace_cephalon",
    "LOW_GROUNDING_CARAPACE_CEPHALON": "carapace_cephalon",
    "MISSING_BLOCK_THORAX_PEREON": "thorax_pereon",
    "SHORT_BLOCK_THORAX_PEREON": "thorax_pereon",
    "LOW_GROUNDING_THORAX_PEREON": "thorax_pereon",
    "MISSING_BLOCK_ABDOMEN_PLEON_TELSON": "abdomen_pleon_telson",
    "SHORT_BLOCK_ABDOMEN_PLEON_TELSON": "abdomen_pleon_telson",
    "LOW_GROUNDING_ABDOMEN_PLEON_TELSON": "abdomen_pleon_telson",
}

_PROVENANCE_REGEX: Dict[str, str] = {
    "holotype": r"\b(holotype|holótipo|holotipo|holotypus)\b",
    "paratype": r"\b(paratype|parátipo|paratipo|paratypus)\b",
    "allotype": r"\b(allotype|alótipo|alotipo|allotypus)\b",
    "lectotype": r"\b(lectotype|lectótipo|lectotipo|lectotypus)\b",
    "neotype": r"\b(neotype|neótipo|neotipo|neotypus)\b",
}

_LENGTH_VALUE = r"(\d+(?:[.,]\d+)?)(?:\s*(?:[–\-−]|to|a)\s*(\d+(?:[.,]\d+)?))?\s*mm\b"

_LENGTH_PATTERNS: Tuple[str, ...] = (
    rf"(?:total\s+length|body\s+length|length\s+of\s+(?:the\s+)?body|\bTL\b|\bBL\b)\s*(?:about|ca\.?|approx\.?|of|=|:|is)?\s*{_LENGTH_VALUE}",
    rf"\blength\s*(?:about|ca\.?|approx\.?|of|=|:)\s*{_LENGTH_VALUE}",
    rf"\b(?:holotype|paratype|male|female|specimens?|adult|adults|size|up\s+to)\b[^.\n]{{0,45}}?{_LENGTH_VALUE}",
)

_FALLBACK_RECORD_TEXT_FIELDS: Tuple[str, ...] = (
    "diagnosis_habitus",
    "carapace_cephalon",
    "thorax_pereon",
    "abdomen_pleon_telson",
    "notes_multimodal_or_editorial",
    "geometric_cues_3d",
)

_APPENDIX_SENTENCE_RE = re.compile(
    r"\b(mandible|maxilla|maxillule|maxilliped|labium|labrum|antenna\s*[12]|"
    r"antennule|pereopod\s*[1-7]|pleopod\s*[1-5]|uropod|gnathopod|cheliped)\b",
    re.I,
)


class RemediatedSpeciesText(BaseModel):
    """Schema Pydantic para re-extração cirúrgica via Gemini Free Tier."""

    body_length_mm: Optional[float] = None
    specimen_provenance_text: str = "unspecified"
    diagnosis_habitus: str = ""
    carapace_cephalon: str = ""
    thorax_pereon: str = ""
    abdomen_pleon_telson: str = ""
    notes: str = Field(default="")


def _clean_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and math.isnan(val):
        return ""
    txt = str(val).strip()
    return "" if txt.lower() in {"nan", "none", "null"} else txt


def _clean_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool) or val == "":
        return None
    try:
        num = float(str(val).replace(",", "."))
        return None if math.isnan(num) else num
    except ValueError:
        return None


def _extract_pdf_text(pdf_path: Path, max_chars: int = 100000) -> str:
    if fitz is None or not pdf_path.is_file():
        return ""
    chunks: List[str] = []
    total = 0
    doc = fitz.open(str(pdf_path))
    try:
        for pno in range(len(doc)):
            txt = (doc[pno].get_text("text") or "").strip()
            if not txt:
                continue
            piece = f"\n--- [PÁGINA {pno + 1}] ---\n{txt}"
            if total + len(piece) > max_chars:
                break
            chunks.append(piece)
            total += len(piece)
    finally:
        doc.close()
    return "".join(chunks)


def _rescue_length_from_text(text: str, length_range: Tuple[float, float]) -> Tuple[Optional[float], str]:
    """Busca comprimento corporal em mm (valor simples ou intervalo) e retorna (valor, trecho)."""
    if not text:
        return None, ""
    lo, hi = length_range
    for pat in _LENGTH_PATTERNS:
        m = re.search(pat, text, re.I)
        if not m:
            continue
        v1 = _clean_float(m.group(1))
        v2 = _clean_float(m.group(2)) if m.lastindex and m.lastindex >= 2 else None
        if v1 is None:
            continue
        if v2 is not None:
            candidate = round((v1 + v2) / 2.0, 2)
        else:
            candidate = v1
        if lo <= candidate <= hi:
            return candidate, m.group(0).strip()
    return None, ""


def _rescue_length_from_record_or_pdf(
    rec: Dict[str, Any],
    pdf_text: str,
    length_range: Tuple[float, float],
) -> Tuple[Optional[float], str, str]:
    """Tenta resgatar body_length_mm no PDF e depois nos campos textuais do próprio registro."""
    if pdf_text:
        val, raw = _rescue_length_from_text(pdf_text, length_range)
        if val is not None:
            return val, raw, "pdf"
    rec_blob = "\n".join(_clean_str(rec.get(k)) for k in _FALLBACK_RECORD_TEXT_FIELDS if _clean_str(rec.get(k)))
    if rec_blob:
        val, raw = _rescue_length_from_text(rec_blob, length_range)
        if val is not None:
            return val, raw, "record_text"
    return None, "", ""


def _rescue_section_from_pdf(pdf_text: str, field: str) -> str:
    pat = _SECTION_PATTERNS.get(field)
    if not pat or not pdf_text:
        return ""
    m = re.search(pat, pdf_text, re.I | re.S)
    if not m:
        return ""
    cleaned = re.sub(r"\s+", " ", m.group(1)).strip(" :.;")
    return cleaned[:600]


def _infer_provenance_from_pdf(pdf_text: str) -> str:
    found = [prov for prov, pat in _PROVENANCE_REGEX.items() if re.search(pat, pdf_text, re.I)]
    if len(found) == 1:
        return found[0]
    if "holotype" in found:
        return "holotype"
    return "unspecified"


def _strip_appendix_sentences(text: str) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    kept = [s for s in sentences if not _APPENDIX_SENTENCE_RE.search(s)]
    return " ".join(kept).strip()


def _index_pdfs(pdf_dir: Optional[Path]) -> Dict[str, Path]:
    if pdf_dir is None or not pdf_dir.is_dir():
        return {}
    return {p.name.lower(): p for p in pdf_dir.rglob("*.pdf")}


def _gemini_reextract(
    rec: Dict[str, Any],
    pdf_text: str,
    target_flags: Sequence[str],
    gemini_caller: Callable[..., Any],
    model: str,
) -> Optional[RemediatedSpeciesText]:
    excerpt = pdf_text[:20000]
    species = _clean_str(rec.get("species_name"))
    prompt = (
        f"Corrija APENAS os campos sinalizados para a espécie '{species}' "
        f"(violações do contrato: {', '.join(target_flags)}).\n"
        "Use exclusivamente informações presentes no texto abaixo, no idioma original. "
        "Exclua peças bucais/apêndices dissecados.\n"
        f"<<<ARTICLE_TEXT>>>\n{excerpt}\n<<<END_ARTICLE_TEXT>>>"
    )
    resp = gemini_caller(
        contents=prompt,
        model=model,
        config={"response_mime_type": "application/json", "response_schema": RemediatedSpeciesText},
    )
    raw = getattr(resp, "text", None) if resp is not None else None
    if not raw or not str(raw).strip():
        return None
    return RemediatedSpeciesText.model_validate_json(raw)


def remediate_text_records(
    desc_records: Sequence[Dict[str, Any]],
    text_validation_rows: Sequence[Dict[str, Any]],
    contract: Dict[str, Any],
    pdf_dir: Optional[Path] = None,
    gemini_caller: Optional[Callable[..., Any]] = None,
    gemini_model: str = "gemini-3.1-flash-lite",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Set[int]]:
    """Aplica correções dinâmicas em ``desc_records`` com base nas violações do contrato."""
    rules = contract.get("text_rules", {})
    policy = contract.get("remediation_policy", {}).get("text", {})
    lo, hi = rules.get("body_length_mm_range", [0.1, 500.0])
    min_chars = int(rules.get("min_block_chars", 15))
    macro_fields = list(rules.get("macroscopic_fields", list(_SECTION_PATTERNS.keys())))

    # Indexa violações por (pdf_sha256, species_name)
    issues_map: Dict[Tuple[str, str], List[str]] = {}
    for row in text_validation_rows:
        key = (_clean_str(row.get("pdf_sha256")), _clean_str(row.get("species_name")).lower())
        raw_issues = [f.strip() for f in _clean_str(row.get("issues")).split(";") if f.strip()]
        if raw_issues:
            issues_map[key] = raw_issues

    pdf_index = _index_pdfs(pdf_dir)
    pdf_cache: Dict[Path, str] = {}

    updated_records: List[Dict[str, Any]] = []
    actions: List[Dict[str, Any]] = []
    quarantined_indices: Set[int] = set()

    for idx, orig in enumerate(desc_records):
        rec = copy.deepcopy(orig)
        key = (_clean_str(rec.get("pdf_sha256")), _clean_str(rec.get("species_name")).lower())
        flags = issues_map.get(key, [])
        if not flags:
            updated_records.append(rec)
            continue

        pdf_name = Path(_clean_str(rec.get("pdf_file"))).name.lower()
        pdf_path = pdf_index.get(pdf_name) if pdf_name else None
        pdf_text = ""
        if pdf_path is not None:
            if pdf_path not in pdf_cache:
                pdf_cache[pdf_path] = _extract_pdf_text(pdf_path)
            pdf_text = pdf_cache[pdf_path]

        needs_gemini_flags: List[str] = []
        species_label = _clean_str(rec.get("species_name")) or _clean_str(rec.get("species_id"))

        for flag in flags:
            rule = policy.get(flag)
            if not rule:
                continue
            strategy = rule.get("strategy", "")

            if strategy == "nullify_implausible_length":
                old_val = rec.get("body_length_mm")
                rec["body_length_mm"] = None
                actions.append({
                    "domain": "text",
                    "item_id": species_label,
                    "flag": flag,
                    "strategy": strategy,
                    "source": "deterministic",
                    "status": "APPLIED",
                    "before": str(old_val),
                    "after": "None",
                })

            elif strategy == "regex_length_from_pdf":
                rescued, raw_match, origin = _rescue_length_from_record_or_pdf(
                    rec, pdf_text, (float(lo), float(hi))
                )
                if rescued is not None:
                    old_val = rec.get("body_length_mm")
                    rec["body_length_mm"] = rescued
                    actions.append({
                        "domain": "text",
                        "item_id": species_label,
                        "flag": flag,
                        "strategy": f"{strategy}:{origin}",
                        "source": "deterministic",
                        "status": "APPLIED",
                        "before": str(old_val),
                        "after": f"{rescued} ({raw_match[:60]})",
                    })
                    continue
                actions.append({
                    "domain": "text",
                    "item_id": species_label,
                    "flag": flag,
                    "strategy": strategy,
                    "source": "deterministic",
                    "status": "SKIPPED_NO_MATCH",
                    "before": str(rec.get("body_length_mm")),
                    "after": str(rec.get("body_length_mm")),
                })

            elif strategy == "infer_provenance_from_pdf":
                if pdf_text:
                    inferred = _infer_provenance_from_pdf(pdf_text)
                    old_val = _clean_str(rec.get("specimen_provenance_text"))
                    if inferred != old_val:
                        rec["specimen_provenance_text"] = inferred
                        actions.append({
                            "domain": "text",
                            "item_id": species_label,
                            "flag": flag,
                            "strategy": strategy,
                            "source": "deterministic",
                            "status": "APPLIED",
                            "before": old_val,
                            "after": inferred,
                        })

            elif strategy == "strip_appendix_sentences":
                changed_any = False
                for field in macro_fields:
                    orig_txt = _clean_str(rec.get(field))
                    if not orig_txt:
                        continue
                    cleaned = _strip_appendix_sentences(orig_txt)
                    if cleaned and cleaned != orig_txt and len(cleaned) >= min_chars:
                        rec[field] = cleaned
                        changed_any = True
                        actions.append({
                            "domain": "text",
                            "item_id": species_label,
                            "flag": flag,
                            "strategy": f"{strategy}:{field}",
                            "source": "deterministic",
                            "status": "APPLIED",
                            "before": orig_txt[:80],
                            "after": cleaned[:80],
                        })
                if not changed_any:
                    actions.append({
                        "domain": "text",
                        "item_id": species_label,
                        "flag": flag,
                        "strategy": strategy,
                        "source": "deterministic",
                        "status": "SKIPPED_NO_SAFE_STRIP",
                        "before": "",
                        "after": "",
                    })

            elif strategy == "extract_from_pdf_then_gemini":
                field = _FLAG_TO_FIELD.get(flag)
                rescued = _rescue_section_from_pdf(pdf_text, field) if (field and pdf_text) else ""
                if field and rescued and len(rescued) >= min_chars:
                    old_val = _clean_str(rec.get(field))
                    rec[field] = rescued
                    actions.append({
                        "domain": "text",
                        "item_id": species_label,
                        "flag": flag,
                        "strategy": f"pdf_regex:{field}",
                        "source": "deterministic",
                        "status": "APPLIED",
                        "before": old_val[:80],
                        "after": rescued[:80],
                    })
                else:
                    needs_gemini_flags.append(flag)

            elif strategy == "gemini_reextract_text":
                needs_gemini_flags.append(flag)

            elif strategy == "quarantine_for_review":
                quarantined_indices.add(idx)
                actions.append({
                    "domain": "text",
                    "item_id": species_label,
                    "flag": flag,
                    "strategy": strategy,
                    "source": "quarantine",
                    "status": "QUARANTINED",
                    "before": "",
                    "after": "moved_to_quarantine",
                })

        # Camada 2: Gemini sob orçamento explícito apenas para pendências não resolvidas
        if needs_gemini_flags:
            if gemini_caller is not None and pdf_text:
                fixed = _gemini_reextract(rec, pdf_text, needs_gemini_flags, gemini_caller, gemini_model)
                if fixed is not None:
                    applied_fields = []
                    for field in macro_fields:
                        new_val = _clean_str(getattr(fixed, field, ""))
                        if new_val and len(new_val) >= min_chars:
                            rec[field] = new_val
                            applied_fields.append(field)
                    if fixed.body_length_mm is not None and lo <= fixed.body_length_mm <= hi:
                        rec["body_length_mm"] = fixed.body_length_mm
                        applied_fields.append("body_length_mm")
                    if _clean_str(fixed.specimen_provenance_text) in rules.get("valid_provenance", []):
                        rec["specimen_provenance_text"] = fixed.specimen_provenance_text
                    actions.append({
                        "domain": "text",
                        "item_id": species_label,
                        "flag": ";".join(needs_gemini_flags),
                        "strategy": "gemini_reextract_text",
                        "source": "gemini",
                        "status": "APPLIED" if applied_fields else "NO_CHANGE",
                        "before": "",
                        "after": ",".join(applied_fields),
                    })
                else:
                    actions.append({
                        "domain": "text",
                        "item_id": species_label,
                        "flag": ";".join(needs_gemini_flags),
                        "strategy": "gemini_reextract_text",
                        "source": "gemini",
                        "status": "SKIPPED_EMPTY_OR_BUDGET",
                        "before": "",
                        "after": "",
                    })
            else:
                actions.append({
                    "domain": "text",
                    "item_id": species_label,
                    "flag": ";".join(needs_gemini_flags),
                    "strategy": "gemini_reextract_text",
                    "source": "none",
                    "status": "NEEDS_GEMINI_OR_PDF",
                    "before": "",
                    "after": "",
                })

        updated_records.append(rec)

    return updated_records, actions, quarantined_indices
