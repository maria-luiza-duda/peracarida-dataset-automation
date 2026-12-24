"""Validador especialista para descrições taxonômicas extraídas (texto × artigo PDF).

Executa duas camadas complementares:
1. **Validação determinística (offline, sem custo de API):**
   - Completude dos 4 blocos macroscópicos e ``body_length_mm``.
   - Verificação de ``species_name`` / epíteto específico no texto real do PDF.
   - Grounding lexical (sobreposição de tokens informativos) de cada bloco
     macroscópico contra o artigo original, detectando possíveis alucinações
     ou extrações fora do texto fonte.
   - Conferência de ``body_length_mm`` contra medidas citadas no PDF.
   - Consistência de ``specimen_provenance_text`` (multilíngue) e
     ``cited_figure_numbers``.
   - Detecção de possível ruído por peças bucais/apêndices dissecados nos
     blocos macroscópicos.
2. **Validação semântica profunda opcional (``--use-gemini``):**
   - Compara a descrição estruturada com as páginas relevantes do PDF usando
     um modelo Gemini com schema Pydantic estruturado (:class:`TextAuditVerdict`).
"""

from __future__ import annotations

import math
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from pydantic import BaseModel, Field

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

MACROSCOPIC_FIELDS: Tuple[str, ...] = (
    "diagnosis_habitus",
    "carapace_cephalon",
    "thorax_pereon",
    "abdomen_pleon_telson",
)

_STOPWORDS: Set[str] = {
    # EN
    "with", "from", "that", "this", "have", "were", "been", "than", "then",
    "into", "over", "under", "about", "both", "each", "more", "most", "some",
    "such", "only", "also", "very", "well", "when", "where", "which", "while",
    "whose", "after", "before", "between", "through", "during", "without",
    "along", "near", "same", "other", "pair", "pairs", "side", "sides",
    # PT / ES / FR / DE
    "para", "como", "mais", "pelo", "pela", "pelos", "pelas", "sobre", "entre",
    "sendo", "muito", "pode", "esta", "este", "esse", "essa", "apos", "antes",
    "avec", "dans", "pour", "plus", "sans", "sous", "sont", "cette", "comme",
    "auch", "nach", "oder", "uber", "unter", "durch", "sind", "einer", "einem",
}

_PROVENANCE_PATTERNS: Dict[str, str] = {
    "holotype": r"\b(holotype|holótipo|holotipo|holotypus|holotyp)\b",
    "paratype": r"\b(paratype|parátipo|paratipo|paratypus|paratyp)\b",
    "allotype": r"\b(allotype|alótipo|alotipo|allotypus|allotyp)\b",
    "lectotype": r"\b(lectotype|lectótipo|lectotipo|lectotypus)\b",
    "neotype": r"\b(neotype|neótipo|neotipo|neotypus)\b",
}

_APPENDIX_NOISE_RE = re.compile(
    r"\b(mandible|maxilla|maxillule|maxilliped|labium|labrum|antenna\s*[12]?|"
    r"antennule|pereopod\s*[1-7]?|pleopod\s*[1-5]?|uropod|gnathopod|cheliped|"
    r"dactylus|propodus|carpus|merus|ischium|basis|coxa|exopod|endopod|setae|"
    r"mandíbula|maxílula|maxilípede|pereópode|pleópode|urópode)\b",
    re.I,
)

_TAXONOMIC_STOPWORDS = {
    "sp", "nov", "spp", "aff", "cf", "gen", "et", "comb", "stat", "n", "indet", "gr"
}

_LENGTH_UNIT_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:mm|millimet(?:er|re)s?)\b", re.I)


class TextAuditVerdict(BaseModel):
    """Resultado estruturado da auditoria semântica LLM (descrição × PDF)."""

    is_faithful: bool = Field(
        description="True se as informações extraídas constam no artigo sem alucinações."
    )
    is_complete: bool = Field(
        description="True se os principais traços macroscópicos do artigo estão presentes nos 4 blocos."
    )
    hallucinated_claims: List[str] = Field(
        default_factory=list,
        description="Trechos ou valores extraídos que NÃO aparecem ou contradizem o artigo.",
    )
    missing_key_details: List[str] = Field(
        default_factory=list,
        description="Informações macroscópicas importantes presentes no artigo mas ausentes no registro.",
    )
    body_length_confirmed: Optional[bool] = Field(
        default=None,
        description="True se body_length_mm confere com o artigo, False se diverge, None se não citado.",
    )
    provenance_confirmed: Optional[bool] = Field(
        default=None,
        description="True se specimen_provenance_text confere com o artigo.",
    )
    recommended_action: str = Field(
        default="review",
        description="Uma de: approve, review, reextract.",
    )
    rationale: str = Field(
        default="",
        description="Justificativa curta e objetiva em português.",
    )


def _clean_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"nan", "none", "null"} else text


def _clean_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        return None if math.isnan(num) else num
    text = _clean_str(value)
    if not text:
        return None
    try:
        num = float(text.replace(",", "."))
        return None if math.isnan(num) else num
    except ValueError:
        return None


def _tokenize_informative(text: str) -> List[str]:
    raw_tokens = re.findall(r"[a-zA-ZÀ-ÿ]{4,}", text.lower())
    return [tok for tok in raw_tokens if tok not in _STOPWORDS]


def _extract_species_epithet(species_name: str) -> str:
    clean = re.sub(r"\([^)]*\)", " ", _clean_str(species_name).lower())
    clean = re.sub(
        r"\b(gen\.\s*et\s*sp\.\s*nov\.?|sp\.\s*nov\.?|n\.\s*sp\.?)\b", "", clean
    )
    tokens = [t.strip(".,;:()") for t in clean.split() if t.strip(".,;:()")]
    for tok in tokens[1:]:
        if len(tok) >= 4 and tok not in _TAXONOMIC_STOPWORDS and tok.isalpha():
            return tok
    return ""


def _grounding_overlap(field_text: str, pdf_token_set: Set[str], pdf_text_lower: str) -> float:
    """Fração de tokens informativos do campo que ocorrem no texto do PDF."""
    tokens = _tokenize_informative(field_text)
    if not tokens:
        return 0.0
    hits = 0
    for tok in tokens:
        if tok in pdf_token_set or (len(tok) >= 5 and tok[:5] in pdf_text_lower):
            hits += 1
    return hits / len(tokens)


def _extract_pdf_text(pdf_path: Path, max_chars: int = 120000) -> str:
    if fitz is None:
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
                chunks.append(piece[: max(0, max_chars - total)])
                break
            chunks.append(piece)
            total += len(piece)
    finally:
        doc.close()
    return "".join(chunks)


def _check_length_in_pdf(body_length_mm: float, pdf_text: str) -> bool:
    """Verifica se o valor de body_length_mm aparece próximo de unidade mm no PDF."""
    for match in _LENGTH_UNIT_RE.finditer(pdf_text):
        try:
            val = float(match.group(1).replace(",", "."))
        except ValueError:
            continue
        if abs(val - body_length_mm) <= 0.15:
            return True
    return False


def _select_relevant_excerpt(pdf_text: str, species_name: str, max_chars: int = 24000) -> str:
    """Seleciona trechos do PDF mais relevantes para a espécie auditada."""
    if len(pdf_text) <= max_chars:
        return pdf_text
    epithet = _extract_species_epithet(species_name)
    pages = re.split(r"(?=--- \[PÁGINA \d+\] ---)", pdf_text)
    selected: List[str] = []
    total = 0
    # Sempre inclui primeiras 2 páginas (contexto/título) + páginas que citam a espécie
    for idx, pg in enumerate(pages):
        is_hit = idx < 2 or (epithet and epithet in pg.lower()) or bool(
            re.search(r"\b(diagnosis|description|holotype|sp\.\s*nov|n\.\s*sp)\b", pg, re.I)
        )
        if not is_hit:
            continue
        if total + len(pg) > max_chars:
            break
        selected.append(pg)
        total += len(pg)
    return "".join(selected) if selected else pdf_text[:max_chars]


def _run_gemini_text_audit(
    record: Dict[str, Any],
    pdf_text: str,
    gemini_caller: Callable[..., Any],
    model: str,
    sleep_sec: float,
) -> Optional[TextAuditVerdict]:
    excerpt = _select_relevant_excerpt(pdf_text, _clean_str(record.get("species_name")))
    payload = {
        "species_name": _clean_str(record.get("species_name")),
        "specimen_provenance_text": _clean_str(record.get("specimen_provenance_text")),
        "body_length_mm": _clean_float(record.get("body_length_mm")),
        "cited_figure_numbers": _clean_str(record.get("cited_figure_numbers")),
        "diagnosis_habitus": _clean_str(record.get("diagnosis_habitus")),
        "carapace_cephalon": _clean_str(record.get("carapace_cephalon")),
        "thorax_pereon": _clean_str(record.get("thorax_pereon")),
        "abdomen_pleon_telson": _clean_str(record.get("abdomen_pleon_telson")),
    }
    prompt = (
        "Você é um auditor especialista em taxonomia de Peracarida e qualidade de datasets.\n"
        "Compare o registro extraído (JSON) com os trechos do artigo científico original abaixo.\n"
        "Avalie:\n"
        "1. Fidelidade: cada afirmação e medida (body_length_mm, proveniência) está no artigo sem alucinações?\n"
        "2. Completude: os 4 blocos macroscópicos (diagnosis_habitus, carapace_cephalon, thorax_pereon, "
        "abdomen_pleon_telson) capturam os traços externos principais sem incluir apêndices dissecados?\n"
        "Responda em português no schema JSON solicitado.\n\n"
        f"<<<EXTRACTED_RECORD>>>\n{payload}\n<<<END_EXTRACTED_RECORD>>>\n\n"
        f"<<<ARTICLE_EXCERPT>>>\n{excerpt}\n<<<END_ARTICLE_EXCERPT>>>"
    )
    resp = gemini_caller(
        contents=prompt,
        model=model,
        config={"response_mime_type": "application/json", "response_schema": TextAuditVerdict},
    )
    if sleep_sec > 0:
        time.sleep(sleep_sec)
    raw = getattr(resp, "text", None) if resp is not None else None
    if not raw or not str(raw).strip():
        return None
    return TextAuditVerdict.model_validate_json(raw)


def _index_pdfs(pdf_dir: Optional[Path]) -> Dict[str, Path]:
    if pdf_dir is None or not pdf_dir.is_dir():
        return {}
    index: Dict[str, Path] = {}
    for path in pdf_dir.rglob("*.pdf"):
        index[path.name.lower()] = path
    return index


def validate_single_text_record(
    record: Dict[str, Any],
    pdf_path: Optional[Path] = None,
    pdf_text_cache: Optional[Dict[Path, Tuple[str, Set[str], str]]] = None,
    gemini_caller: Optional[Callable[..., Any]] = None,
    gemini_model: str = "gemini-3.1-flash-lite",
    sleep_sec: float = 0.0,
) -> Dict[str, Any]:
    """Valida um único registro de descrição e retorna métricas, flags e veredito."""
    species_id = _clean_str(record.get("species_id"))
    pdf_sha = _clean_str(record.get("pdf_sha256"))
    pdf_file = _clean_str(record.get("pdf_file"))
    order = _clean_str(record.get("order_corrected")) or _clean_str(record.get("order_original_folder"))
    species_name = _clean_str(record.get("species_name"))
    body_length = _clean_float(record.get("body_length_mm"))
    prov = _clean_str(record.get("specimen_provenance_text")).lower() or "unspecified"
    cited_figs = [
        f.strip() for f in _clean_str(record.get("cited_figure_numbers")).split(";") if f.strip()
    ]

    issues: List[str] = []
    block_filled = 0
    block_scores: Dict[str, Optional[float]] = {}
    appendix_hits = 0

    # 1. Completude dos 4 blocos macroscópicos
    for field in MACROSCOPIC_FIELDS:
        txt = _clean_str(record.get(field))
        if txt:
            block_filled += 1
            if len(txt) < 15:
                issues.append(f"SHORT_BLOCK_{field.upper()}")
            if len(_APPENDIX_NOISE_RE.findall(txt)) >= 3 and len(txt.split()) < 45:
                appendix_hits += 1
        else:
            issues.append(f"MISSING_BLOCK_{field.upper()}")

    if appendix_hits > 0:
        issues.append("POSSIBLE_APPENDIX_NOISE")

    if body_length is None:
        issues.append("MISSING_BODY_LENGTH")
    elif body_length < 0.1 or body_length > 500.0:
        issues.append("IMPLAUSIBLE_BODY_LENGTH")

    completeness_score = round(
        (block_filled / len(MACROSCOPIC_FIELDS)) * 80.0
        + (20.0 if (body_length is not None and 0.1 <= body_length <= 500.0) else 0.0),
        1,
    )

    # 2. Verificação determinística contra o PDF fonte
    pdf_available = pdf_path is not None and pdf_path.is_file() and fitz is not None
    species_in_pdf: Optional[bool] = None
    length_in_pdf: Optional[bool] = None
    prov_in_pdf: Optional[bool] = None
    figs_found_ratio: Optional[float] = None
    grounding_score: Optional[float] = None
    pdf_text = ""

    if not pdf_available:
        issues.append("PDF_NOT_AVAILABLE")
    else:
        cache = pdf_text_cache if pdf_text_cache is not None else {}
        if pdf_path not in cache:
            extracted = _extract_pdf_text(pdf_path)
            cache[pdf_path] = (
                extracted,
                set(_tokenize_informative(extracted)),
                extracted.lower(),
            )
        pdf_text, pdf_tokens, pdf_lower = cache[pdf_path]

        if not pdf_text.strip():
            issues.append("PDF_NO_EXTRACTABLE_TEXT")
        else:
            # 2a. Espécie presente no PDF
            sp_low = species_name.lower()
            epithet = _extract_species_epithet(species_name)
            species_in_pdf = bool(
                (sp_low and sp_low in pdf_lower)
                or (epithet and re.search(rf"\b{re.escape(epithet)}\b", pdf_lower))
            )
            if not species_in_pdf:
                issues.append("SPECIES_NOT_IN_PDF")

            # 2b. Grounding lexical de cada bloco macroscópico
            filled_overlaps: List[float] = []
            for field in MACROSCOPIC_FIELDS:
                txt = _clean_str(record.get(field))
                if not txt:
                    block_scores[field] = None
                    continue
                score = _grounding_overlap(txt, pdf_tokens, pdf_lower)
                block_scores[field] = round(score * 100.0, 1)
                filled_overlaps.append(score)
                if score < 0.45 and len(_tokenize_informative(txt)) >= 4:
                    issues.append(f"LOW_GROUNDING_{field.upper()}")

            if filled_overlaps:
                grounding_score = round((sum(filled_overlaps) / len(filled_overlaps)) * 100.0, 1)
            else:
                grounding_score = 0.0

            # 2c. Comprimento corporal encontrado no PDF
            if body_length is not None:
                length_in_pdf = _check_length_in_pdf(body_length, pdf_text)
                if not length_in_pdf:
                    issues.append("LENGTH_NOT_FOUND_IN_PDF")

            # 2d. Proveniência confirmada no PDF
            if prov in _PROVENANCE_PATTERNS:
                prov_in_pdf = bool(re.search(_PROVENANCE_PATTERNS[prov], pdf_lower, re.I))
                if not prov_in_pdf:
                    issues.append("PROVENANCE_NOT_FOUND_IN_PDF")

            # 2e. Figuras citadas encontradas no PDF
            if cited_figs:
                hits = 0
                for fig in cited_figs:
                    fig_clean = re.escape(fig.strip(" ."))
                    if re.search(rf"(?:figs?\.?|figures?|abb\.?)\s*[^.\n]{{0,20}}\b{fig_clean}\b", pdf_lower, re.I):
                        hits += 1
                figs_found_ratio = round((hits / len(cited_figs)) * 100.0, 1)
                if figs_found_ratio < 50.0:
                    issues.append("CITED_FIGURES_NOT_FOUND")

    # 3. Veredito determinístico
    hard_fails = {
        "SPECIES_NOT_IN_PDF",
        "IMPLAUSIBLE_BODY_LENGTH",
    }
    has_hard_fail = any(flag in hard_fails for flag in issues) or (
        block_filled == 0
    ) or (grounding_score is not None and grounding_score < 35.0)
    review_flags = {
        flag
        for flag in issues
        if flag.startswith(("MISSING_BLOCK_", "SHORT_BLOCK_", "LOW_GROUNDING_"))
        or flag in {
            "LENGTH_NOT_FOUND_IN_PDF",
            "PROVENANCE_NOT_FOUND_IN_PDF",
            "CITED_FIGURES_NOT_FOUND",
            "POSSIBLE_APPENDIX_NOISE",
            "PDF_NO_EXTRACTABLE_TEXT",
        }
    }

    if has_hard_fail:
        status = "FAIL"
    elif review_flags:
        status = "REVIEW"
    else:
        status = "PASS"

    # 4. Auditoria semântica opcional via Gemini
    llm_verdict: Optional[TextAuditVerdict] = None
    if gemini_caller is not None and pdf_text.strip():
        llm_verdict = _run_gemini_text_audit(
            record=record,
            pdf_text=pdf_text,
            gemini_caller=gemini_caller,
            model=gemini_model,
            sleep_sec=sleep_sec,
        )
        if llm_verdict is not None:
            if not llm_verdict.is_faithful or llm_verdict.recommended_action == "reextract":
                status = "FAIL"
                issues.append("LLM_FLAGGED_UNFAITHFUL")
            elif (not llm_verdict.is_complete or llm_verdict.recommended_action == "review") and status == "PASS":
                status = "REVIEW"
                issues.append("LLM_FLAGGED_INCOMPLETE")

    return {
        "species_id": species_id,
        "pdf_sha256": pdf_sha,
        "pdf_file": pdf_file,
        "order_corrected": order,
        "species_name": species_name,
        "status": status,
        "completeness_score": completeness_score,
        "grounding_score": grounding_score,
        "blocks_filled": block_filled,
        "body_length_mm": body_length,
        "length_in_pdf": length_in_pdf,
        "species_in_pdf": species_in_pdf,
        "provenance_text": prov,
        "provenance_in_pdf": prov_in_pdf,
        "cited_figs_found_pct": figs_found_ratio,
        "grounding_diagnosis": block_scores.get("diagnosis_habitus"),
        "grounding_carapace": block_scores.get("carapace_cephalon"),
        "grounding_thorax": block_scores.get("thorax_pereon"),
        "grounding_abdomen": block_scores.get("abdomen_pleon_telson"),
        "pdf_available": pdf_available,
        "issues": ";".join(issues),
        "llm_is_faithful": llm_verdict.is_faithful if llm_verdict else None,
        "llm_is_complete": llm_verdict.is_complete if llm_verdict else None,
        "llm_recommended_action": llm_verdict.recommended_action if llm_verdict else "",
        "llm_hallucinations": ";".join(llm_verdict.hallucinated_claims) if llm_verdict else "",
        "llm_missing_details": ";".join(llm_verdict.missing_key_details) if llm_verdict else "",
        "llm_rationale": llm_verdict.rationale if llm_verdict else "",
    }


def validate_text_records(
    desc_records: Sequence[Dict[str, Any]],
    pdf_dir: Optional[Path] = None,
    gemini_caller: Optional[Callable[..., Any]] = None,
    gemini_model: str = "gemini-3.1-flash-lite",
    sleep_sec: float = 0.0,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Valida uma lista de registros de descrições taxonômicas."""
    pdf_index = _index_pdfs(pdf_dir)
    cache: Dict[Path, Tuple[str, Set[str], str]] = {}
    records = list(desc_records)[:limit] if limit is not None else list(desc_records)
    results: List[Dict[str, Any]] = []
    for rec in records:
        pdf_name = Path(_clean_str(rec.get("pdf_file"))).name.lower()
        pdf_path = pdf_index.get(pdf_name) if pdf_name else None
        results.append(
            validate_single_text_record(
                record=rec,
                pdf_path=pdf_path,
                pdf_text_cache=cache,
                gemini_caller=gemini_caller,
                gemini_model=gemini_model,
                sleep_sec=sleep_sec,
            )
        )
    return results
