#!/usr/bin/env python3
"""MVP local (Streamlit) do módulo colaborativo "Living Dataset" com ORCID + checagem OA.

Executa localmente com **0 chamadas à API do Gemini** e sem chaves pagas:
- **Aba 1 — Artigos Faltantes (Contribua Aqui):** lê referências pendentes dos crawlers
  (ex.: ``worms_pendentes_pos_busca_web.csv``, ``acquisition_catalog.csv``) e espécies em
  ``TRUE_LITERATURE_ABSENCE`` / ``CANDIDATE_EXTRACTION_LOSS`` de
  ``species_completeness_audit.csv``, exibindo tabela pesquisável/filtrável com flag visual
  ``🟢 Open Access``, ``🔒 Closed Access`` ou ``❓ Não verificado``. Ao selecionar um item,
  pré-preenche o formulário de contribuição com DOI, espécie e ano.
- **Aba 2 — Formulário de Contribuição (3 Camadas):**
  1. **Camada 1 — Identidade acadêmica:** validação de ORCID iD (formato + ISO 7064 Mod 11-2).
  2. **Camada 2 — Verificação automática Open Access:** OpenAlex / Unpaywall / Crossref.
  3. **Camada 3 — Gate de Autoria & Legacy Stewardship:** opções *Autor*, *Autor Correspondente*,
     *Coautor*, *Membro do laboratório / Curador institucional (artigo histórico ou autor
     falecido/inacessível)* (com declaração de stewardship obrigatória) e *Terceiro*, gravando
     em ``submissions_staging/<sha256>/metadata.json`` imutável.

Como rodar localmente:
    pip install streamlit
    streamlit run app_contributor.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ORCID_PATTERN = re.compile(r"^\d{4}-\d{4}-\d{4}-\d{3}[\dX]$")
DOI_PREFIX_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)
YEAR_RE = re.compile(r"\b(1[789]\d{2}|20[0-2]\d)\b")
HTTP_TIMEOUT_SEC = 12
USER_AGENT = "PeracaridaLivingDatasetMVP/1.1 (https://github.com/maria-luiza-duda/peracarida-dataset-automation)"

TARGET_ORDERS: Tuple[str, ...] = (
    "Amphipoda",
    "Cumacea",
    "Isopoda",
    "Mysida",
    "Tanaidacea",
)

FLAG_OPEN_ACCESS = "🟢 Open Access"
FLAG_CLOSED_ACCESS = "🔒 Closed Access"
FLAG_UNVERIFIED = "❓ Não verificado"

PRIORITY_AUDIT_REASONS = {"TRUE_LITERATURE_ABSENCE", "CANDIDATE_EXTRACTION_LOSS"}

CONTRIBUTOR_ROLES: Tuple[str, ...] = (
    "Autor",
    "Autor Correspondente",
    "Coautor",
    "Membro do laboratório / Curador institucional (artigo histórico ou autor falecido/inacessível)",
    "Terceiro sem vínculo autoral (apenas metadados/coordenadas)",
)

LEGACY_STEWARDSHIP_ROLE = (
    "Membro do laboratório / Curador institucional (artigo histórico ou autor falecido/inacessível)"
)

LICENSE_CHOICES_OA: Tuple[str, ...] = (
    "CC-BY-4.0 (Open Access — recortes PNG e metadados abertos)",
    "CC0-1.0 (Domínio público — recortes PNG e metadados abertos)",
    "PUBLISHER_OA_LICENSE (Conforme licença Open Access verificada no DOI)",
)

LICENSE_CHOICES_CLOSED_AUTHOR: Tuple[str, ...] = (
    "AUTHOR_GRANTED_OPEN_CROPS (Autor/coautor ou cessão formal — autoriza recortes PNG abertos CC-BY-4.0; PDF não redistribuído)",
    "METADATA_ONLY_NO_IMAGE_REDISTRIBUTION (Apenas metadados e coordenadas box_2d_raw; sem redistribuir PDF/PNG)",
)

LICENSE_CHOICES_STEWARDSHIP: Tuple[str, ...] = (
    "LEGACY_STEWARDSHIP_PUBLIC_DOMAIN_OR_AUTHORIZED (Obra histórica / curadoria institucional — recortes derivados sob CC-BY-4.0; PDF não redistribuído)",
    "METADATA_ONLY_NO_IMAGE_REDISTRIBUTION (Apenas metadados e coordenadas box_2d_raw; sem redistribuir PDF/PNG)",
)

LICENSE_CHOICES_CLOSED_THIRD_PARTY: Tuple[str, ...] = (
    "METADATA_ONLY_NO_IMAGE_REDISTRIBUTION (Apenas metadados e coordenadas box_2d_raw; sem redistribuir PDF/PNG)",
)


# ==============================================================================
# UTILITÁRIOS DE ANO, ORCID E DOI
# ==============================================================================
def extract_year(*texts: object) -> str:
    """Extrai um ano plausível (1700–2029) a partir de referências, nomes de arquivo ou inteiros."""
    for raw in texts:
        if raw is None:
            continue
        m = YEAR_RE.search(str(raw))
        if m:
            return m.group(1)
    return ""


def normalize_orcid(raw: str) -> str:
    """Normaliza URL ou string ORCID para o padrão ``0000-0000-0000-000X``."""
    text = (raw or "").strip().upper()
    text = re.sub(r"^HTTPS?://ORCID\.ORG/", "", text, flags=re.IGNORECASE)
    digits = re.sub(r"[^0-9X]", "", text)
    if len(digits) == 16:
        return f"{digits[0:4]}-{digits[4:8]}-{digits[8:12]}-{digits[12:16]}"
    return text


def validate_orcid(raw: str) -> Tuple[bool, str, str]:
    """Valida formato e dígito verificador ISO 7064 Mod 11-2 de um ORCID iD."""
    norm = normalize_orcid(raw)
    if not ORCID_PATTERN.match(norm):
        return False, norm, "Formato inválido. Use 0000-0000-0000-000X (16 dígitos com hífens)."

    digits = norm.replace("-", "")
    total = 0
    for ch in digits[:-1]:
        total = (total + int(ch)) * 2
    remainder = total % 11
    result = (12 - remainder) % 11
    expected = "X" if result == 10 else str(result)
    if digits[-1] != expected:
        return False, norm, f"Dígito verificador inválido (esperado '{expected}', recebido '{digits[-1]}')."
    return True, norm, "ORCID iD válido (ISO 7064 Mod 11-2)."


def normalize_doi(raw: str) -> str:
    text = (raw or "").strip()
    text = DOI_PREFIX_RE.sub("", text).strip()
    return text.rstrip(".")


def derive_access_flag(oa_result: Optional[Dict[str, Any]], fallback_flag: str = FLAG_UNVERIFIED) -> str:
    """Converte resultado de checagem OA em flag visual padronizada."""
    if not oa_result:
        return fallback_flag
    if oa_result.get("is_oa"):
        return FLAG_OPEN_ACCESS
    if oa_result.get("found") or str(oa_result.get("oa_status") or "").lower() == "closed":
        return FLAG_CLOSED_ACCESS
    return fallback_flag


# ==============================================================================
# CAMADA 2: CHECAGEM AUTOMÁTICA OPEN ACCESS (OpenAlex / Unpaywall / Crossref)
# ==============================================================================
def _http_get_json(url: str, timeout: int = HTTP_TIMEOUT_SEC) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw)
            return (data if isinstance(data, dict) else None), None
    except urllib.error.HTTPError as exc:
        return None, f"HTTP {exc.code}"
    except Exception as exc:
        return None, str(exc)[:160]


def check_open_access(doi_raw: str, unpaywall_email: str = "") -> Dict[str, Any]:
    """Consulta OpenAlex, Unpaywall (se e-mail informado) e Crossref (fallback) sem chave paga."""
    doi = normalize_doi(doi_raw)
    result: Dict[str, Any] = {
        "doi": doi,
        "found": False,
        "sources_checked": [],
        "source_primary": "",
        "title": "",
        "publication_year": None,
        "is_oa": False,
        "oa_status": "unknown",
        "access_status_flag": FLAG_UNVERIFIED,
        "license": "",
        "oa_url": "",
        "authors": [],
        "author_orcids": [],
        "errors": {},
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if not doi or "/" not in doi:
        result["errors"]["doi"] = "DOI inválido ou incompleto (ex.: 10.11646/zootaxa.xxxx.x.x)."
        return result

    doi_enc = urllib.parse.quote(doi, safe="")

    # 1) OpenAlex (gratuito, sem API key)
    oa_url = f"https://api.openalex.org/works/https://doi.org/{doi_enc}"
    result["sources_checked"].append("openalex")
    oa_data, oa_err = _http_get_json(oa_url)
    if oa_data:
        result["found"] = True
        result["source_primary"] = "openalex"
        result["title"] = str(oa_data.get("display_name") or oa_data.get("title") or "").strip()
        result["publication_year"] = oa_data.get("publication_year")
        open_access = oa_data.get("open_access") if isinstance(oa_data.get("open_access"), dict) else {}
        result["is_oa"] = bool(open_access.get("is_oa", False))
        result["oa_status"] = str(open_access.get("oa_status") or ("open" if result["is_oa"] else "closed")).lower()
        result["oa_url"] = str(open_access.get("oa_url") or "").strip()

        best_loc = oa_data.get("best_oa_location") if isinstance(oa_data.get("best_oa_location"), dict) else {}
        prim_loc = oa_data.get("primary_location") if isinstance(oa_data.get("primary_location"), dict) else {}
        result["license"] = str(best_loc.get("license") or prim_loc.get("license") or "").strip()

        authors: List[str] = []
        orcids: List[str] = []
        for auth in oa_data.get("authorships", []) or []:
            if not isinstance(auth, dict):
                continue
            a_obj = auth.get("author") if isinstance(auth.get("author"), dict) else {}
            name = str(a_obj.get("display_name") or "").strip()
            if name:
                authors.append(name)
            orc = normalize_orcid(str(a_obj.get("orcid") or ""))
            if orc and ORCID_PATTERN.match(orc):
                orcids.append(orc)
        result["authors"] = authors
        result["author_orcids"] = sorted(set(orcids))
    elif oa_err:
        result["errors"]["openalex"] = oa_err

    # 2) Unpaywall (gratuito com e-mail informado pelo usuário)
    email_clean = (unpaywall_email or "").strip()
    if email_clean and "@" in email_clean:
        upw_url = f"https://api.unpaywall.org/v2/{doi_enc}?email={urllib.parse.quote(email_clean)}"
        result["sources_checked"].append("unpaywall")
        upw_data, upw_err = _http_get_json(upw_url)
        if upw_data:
            result["found"] = True
            if not result["source_primary"]:
                result["source_primary"] = "unpaywall"
            if not result["title"]:
                result["title"] = str(upw_data.get("title") or "").strip()
            if result["publication_year"] is None:
                result["publication_year"] = upw_data.get("year")
            if bool(upw_data.get("is_oa", False)):
                result["is_oa"] = True
                result["oa_status"] = str(upw_data.get("oa_status") or result["oa_status"]).lower()
                best_upw = upw_data.get("best_oa_location") if isinstance(upw_data.get("best_oa_location"), dict) else {}
                if best_upw.get("license") and not result["license"]:
                    result["license"] = str(best_upw.get("license")).strip()
                if best_upw.get("url_for_pdf") or best_upw.get("url"):
                    result["oa_url"] = str(best_upw.get("url_for_pdf") or best_upw.get("url")).strip()
        elif upw_err:
            result["errors"]["unpaywall"] = upw_err

    # 3) Crossref (fallback gratuito quando OpenAlex não encontrou ou faltam autores/licença)
    if not result["found"] or not result["license"]:
        cr_url = f"https://api.crossref.org/works/{doi_enc}"
        result["sources_checked"].append("crossref")
        cr_data, cr_err = _http_get_json(cr_url)
        msg = cr_data.get("message") if isinstance(cr_data, dict) and isinstance(cr_data.get("message"), dict) else None
        if msg:
            result["found"] = True
            if not result["source_primary"]:
                result["source_primary"] = "crossref"
            titles = msg.get("title") or []
            if not result["title"] and isinstance(titles, list) and titles:
                result["title"] = str(titles[0]).strip()
            if result["publication_year"] is None:
                issued = msg.get("issued", {}).get("date-parts", [[]])
                if isinstance(issued, list) and issued and isinstance(issued[0], list) and issued[0]:
                    result["publication_year"] = issued[0][0]
            if not result["license"]:
                licenses = msg.get("license") or []
                if isinstance(licenses, list) and licenses:
                    lic_url = str(licenses[0].get("URL") or "").strip()
                    result["license"] = lic_url
                    if "creativecommons.org/licenses/by" in lic_url.lower() or "publicdomain/zero" in lic_url.lower():
                        result["is_oa"] = True
                        if result["oa_status"] in {"unknown", "closed"}:
                            result["oa_status"] = "open_by_license"
            if not result["author_orcids"]:
                orcids = []
                for au in msg.get("author", []) or []:
                    if isinstance(au, dict) and au.get("ORCID"):
                        orc = normalize_orcid(str(au["ORCID"]))
                        if ORCID_PATTERN.match(orc):
                            orcids.append(orc)
                if orcids:
                    result["author_orcids"] = sorted(set(orcids))
        elif cr_err:
            result["errors"]["crossref"] = cr_err

    result["access_status_flag"] = derive_access_flag(result)
    return result


# ==============================================================================
# CATÁLOGO DE ARTIGOS FALTANTES (AUDIT CSV + LOGS/CSVs DOS CRAWLERS)
# ==============================================================================
def find_default_audit_csv() -> Optional[Path]:
    candidates = [
        Path("species_completeness_audit.csv"),
        Path("species_audit_out/species_completeness_audit.csv"),
        Path("work/species_completeness_audit.csv"),
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def find_default_crawler_csvs() -> List[Path]:
    candidates = [
        Path("00_acquisition_crawlers/worms_pendentes_pos_busca_web.csv"),
        Path("00_acquisition_crawlers/acquisition_catalog.csv"),
        Path("_pipeline/worms_pendentes_pos_busca_web.csv"),
        Path("_pipeline/worms_missing_closed_access.csv"),
        Path("worms_pendentes_pos_busca_web.csv"),
    ]
    found: List[Path] = []
    seen_names: set[str] = set()
    for cand in candidates:
        if cand.is_file() and cand.name not in seen_names:
            found.append(cand)
            seen_names.add(cand.name)
    return found


def load_pending_species(audit_csv: Optional[Path]) -> List[Dict[str, str]]:
    """Carrega espécies incompletas/pendentes de ``species_completeness_audit.csv``."""
    if audit_csv is None or not audit_csv.is_file():
        return []
    rows: List[Dict[str, str]] = []
    with audit_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            tier = (r.get("completeness_tier") or "").strip()
            reason_ref = (r.get("missing_reason_refined") or r.get("missing_reason") or "").strip()
            summary = (r.get("missing_summary") or "").strip()
            if tier == "TIER_1_GOLD_DUAL_VIEW" and summary == "OK":
                continue
            ref_ay = (r.get("reference_author_year") or "").strip()
            pdf_file = (r.get("pdf_file") or "").strip()
            rows.append({
                "order": (r.get("order") or "").strip(),
                "species_name": (r.get("species_name") or "").strip(),
                "reference_author_year": ref_ay,
                "publication_year": extract_year(ref_ay, pdf_file),
                "doi": normalize_doi(r.get("doi") or ""),
                "pdf_file": pdf_file,
                "has_lateral_img": (r.get("has_lateral_img") or "").strip(),
                "has_dorsal_img": (r.get("has_dorsal_img") or "").strip(),
                "has_body_description": (r.get("has_body_description") or "").strip(),
                "completeness_tier": tier,
                "missing_reason_refined": reason_ref,
                "missing_summary": summary,
            })
    return rows


def load_missing_articles_catalog(
    audit_csv: Optional[Path],
    crawler_csvs: Sequence[Path],
    include_all_audit_incomplete: bool = False,
) -> List[Dict[str, str]]:
    """Consolida o catálogo pesquisável para a aba 'Artigos Faltantes (Contribua Aqui)'."""
    catalog: List[Dict[str, str]] = []
    seen_keys: set[Tuple[str, str, str]] = set()

    # 1) Espécies em TRUE_LITERATURE_ABSENCE e CANDIDATE_EXTRACTION_LOSS (species_completeness_audit.csv)
    for r in load_pending_species(audit_csv):
        reason = r["missing_reason_refined"]
        if not include_all_audit_incomplete and reason not in PRIORITY_AUDIT_REASONS:
            continue
        key = ("audit", r["species_name"].lower(), r["doi"].lower())
        if key in seen_keys:
            continue
        seen_keys.add(key)

        # Artigos que já entraram no corpus dos 523 PDFs vieram majoritariamente de OA/cessão;
        # sem verificação em tempo real, marca como ❓ Não verificado (ou 🟢 Open Access para editoras OA conhecidas).
        doi_low = r["doi"].lower()
        if any(tok in doi_low for tok in ("zookeys", "peerj", "plos", "frontiers", "mdpi", "ejt", "pensoft", "3897/")):
            access_flag = FLAG_OPEN_ACCESS
        else:
            access_flag = FLAG_UNVERIFIED

        title_desc = f"{r['reference_author_year'] or r['pdf_file'] or 'Referência no corpus'} ({r['missing_summary']})"
        catalog.append({
            "source_category": reason,
            "order": r["order"] or "Other",
            "species_name": r["species_name"],
            "title": title_desc,
            "doi": r["doi"],
            "publication_year": r["publication_year"],
            "access_status_flag": access_flag,
            "missing_summary": r["missing_summary"],
            "completeness_tier": r["completeness_tier"],
            "source_file": audit_csv.name if audit_csv else "species_completeness_audit.csv",
        })

    # 2) Referências pendentes / Closed Access dos logs/CSVs dos crawlers
    for cpath in crawler_csvs:
        if not cpath.is_file():
            continue
        try:
            with cpath.open("r", encoding="utf-8-sig", newline="") as fh:
                for row in csv.DictReader(fh):
                    # Formato worms_pendentes_pos_busca_web.csv / worms_missing_closed_access.csv
                    if "reference" in row or "orders" in row:
                        ref = (row.get("reference") or "").strip()
                        doi = normalize_doi(row.get("doi") or row.get("doi_link") or "")
                        orders_raw = (row.get("orders") or "").strip()
                        first_order = orders_raw.split(";")[0].strip() if orders_raw else "Peracarida"
                        taxa_cnt = (row.get("taxa_count") or "").strip()
                        year = extract_year(ref)
                        sp_label = f"Múltiplas espécies ({taxa_cnt} táxons WoRMS)" if taxa_cnt else "Referência WoRMS pendente"
                        access_flag = FLAG_CLOSED_ACCESS
                        src_cat = "CRAWLER_CLOSED_OR_PENDING"
                    else:
                        # Formato acquisition_catalog.csv
                        ref = (row.get("title") or "").strip()
                        doi = normalize_doi(row.get("doi") or "")
                        first_order = (row.get("order") or "Peracarida").strip()
                        sp_label = (row.get("species_or_query") or "Artigo pendente").strip()
                        year = extract_year(row.get("year") or "", ref)
                        acq = (row.get("acquisition_status") or "").strip().lower()
                        avail = (row.get("availability_status") or "").strip().lower()
                        if acq == "obtained":
                            continue
                        if "open" in avail or avail == "oa":
                            access_flag = FLAG_OPEN_ACCESS
                        elif "paywall" in acq or "closed" in avail or "non_oa" in acq:
                            access_flag = FLAG_CLOSED_ACCESS
                        else:
                            access_flag = FLAG_UNVERIFIED
                        src_cat = "CRAWLER_CATALOG"

                    if not ref and not doi:
                        continue
                    key = ("crawler", doi.lower(), ref[:80].lower())
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    catalog.append({
                        "source_category": src_cat,
                        "order": first_order,
                        "species_name": sp_label,
                        "title": ref or doi,
                        "doi": doi,
                        "publication_year": year,
                        "access_status_flag": access_flag,
                        "missing_summary": "PDF_NAO_OBTIDO_CRAWLER",
                        "completeness_tier": "CRAWLER_QUEUE",
                        "source_file": cpath.name,
                    })
        except Exception:
            continue

    return catalog


# ==============================================================================
# CAMADA 3: STAGING ISOLADO + METADATA.JSON IMUTÁVEL
# ==============================================================================
def compute_submission_sha256(files: Sequence[Tuple[str, bytes]]) -> str:
    """Calcula SHA-256 determinístico do PDF (ou do conjunto ordenado de PNGs)."""
    if len(files) == 1:
        return hashlib.sha256(files[0][1]).hexdigest()
    h = hashlib.sha256()
    for fname, payload in sorted(files, key=lambda x: x[0].lower()):
        h.update(fname.encode("utf-8"))
        h.update(b"\x00")
        h.update(hashlib.sha256(payload).digest())
    return h.hexdigest()


def stage_submission(
    staging_root: Path,
    orcid_id: str,
    contributor_name: str,
    doi: str,
    order: str,
    species_name: str,
    publication_year: str,
    access_status_flag: str,
    contribution_kind: str,
    license_choice: str,
    oa_verification: Dict[str, Any],
    authorship_gate: Dict[str, Any],
    uploaded_files: Sequence[Tuple[str, bytes]],
    notes: str = "",
) -> Tuple[Path, Dict[str, Any]]:
    """Salva arquivos em ``submissions_staging/<sha256>/`` com ``metadata.json`` imutável."""
    if not uploaded_files:
        raise ValueError("Nenhum arquivo enviado para staging.")

    sub_sha = compute_submission_sha256(uploaded_files)
    target_dir = staging_root / sub_sha
    target_dir.mkdir(parents=True, exist_ok=True)

    saved_files: List[Dict[str, Any]] = []
    for raw_name, payload in uploaded_files:
        safe_name = Path(raw_name).name
        if contribution_kind == "png_views":
            out_path = target_dir / "views" / safe_name
        else:
            out_path = target_dir / safe_name
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(payload)
        saved_files.append({
            "filename": safe_name,
            "relative_path": str(out_path.relative_to(target_dir)),
            "bytes": len(payload),
            "file_sha256": hashlib.sha256(payload).hexdigest(),
        })

    timestamp = datetime.now(timezone.utc).isoformat()
    pub_year_clean = extract_year(publication_year, oa_verification.get("publication_year"))
    record: Dict[str, Any] = {
        "schema_version": "living_dataset_submission_v1.1",
        "orcid_id": normalize_orcid(orcid_id),
        "contributor_name": contributor_name.strip(),
        "doi": normalize_doi(doi),
        "publication_year": pub_year_clean,
        "access_status_flag": access_status_flag or FLAG_UNVERIFIED,
        "timestamp": timestamp,
        "license_choice": license_choice,
        "sha256": sub_sha,
        "contribution_kind": contribution_kind,
        "target_taxon": {
            "order": order.strip(),
            "species_name": species_name.strip(),
        },
        "oa_verification": oa_verification,
        "authorship_gate": authorship_gate,
        "uploaded_files": saved_files,
        "notes": notes.strip(),
        "status": "STAGED_PENDING_PIPELINE",
        "pipeline_next_steps": [
            f"1) Extração/recorte (se PDF): run_daily_batch.py sobre submissions_staging/{sub_sha}/",
            "2) Limpeza/recorte amplo: clean_quarantine_images.py",
            "3) Revisão visual + pincel: build_quarantine_reviewer.py -> review_quarantine.html",
            "4) Publicação incremental (0 sobrescritas): publish_to_hf.py --rescue-list visual_gate_out/rescue_list.json",
        ],
    }

    canonical_bytes = json.dumps(record, sort_keys=True, ensure_ascii=False).encode("utf-8")
    record["record_sha256"] = hashlib.sha256(canonical_bytes).hexdigest()

    meta_path = target_dir / "metadata.json"
    meta_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target_dir, record


# ==============================================================================
# INTERFACE STREAMLIT (MVP LOCAL)
# ==============================================================================
def run_streamlit_app() -> None:
    import streamlit as st

    st.set_page_config(
        page_title="Peracarida Living Dataset — Portal do Contribuidor (MVP)",
        page_icon="🦐",
        layout="wide",
    )

    st.title("🦐 Peracarida Living Dataset — Contribuição Colaborativa (MVP)")
    st.caption(
        "Fluxo aberto em 3 camadas: ORCID iD → Checagem automática Open Access (OpenAlex/Unpaywall/Crossref) "
        "→ Gate de autoria / Legacy Stewardship & staging auditável. **0 chamadas Gemini · 0 alterações no Hugging Face.**"
    )

    # Sidebar — caminhos locais e submissões já registradas
    with st.sidebar:
        st.header("Configuração Local")
        default_csv = find_default_audit_csv()
        audit_csv_str = st.text_input(
            "species_completeness_audit.csv",
            value=str(default_csv) if default_csv else "species_audit_out/species_completeness_audit.csv",
        )
        default_crawlers = find_default_crawler_csvs()
        crawler_csv_str = st.text_input(
            "CSV de pendentes do crawler (opcional)",
            value=str(default_crawlers[0]) if default_crawlers else "00_acquisition_crawlers/worms_pendentes_pos_busca_web.csv",
        )
        staging_dir_str = st.text_input("Pasta de staging isolada", value="submissions_staging")
        unpaywall_email = st.text_input(
            "E-mail para Unpaywall (opcional, gratuito)",
            value="",
            placeholder="pesquisador@instituicao.edu",
            help="A API gratuita do Unpaywall pede apenas um e-mail no parâmetro ?email= (sem chave paga).",
        )

        staging_root = Path(staging_dir_str)
        existing_subs = sorted(staging_root.glob("*/metadata.json")) if staging_root.is_dir() else []
        st.divider()
        st.metric("Submissões em staging", len(existing_subs))
        if existing_subs:
            for mp in existing_subs[-5:]:
                try:
                    m = json.loads(mp.read_text(encoding="utf-8"))
                    st.caption(
                        f"• `{m.get('sha256', '')[:10]}` — {m.get('target_taxon', {}).get('species_name') or m.get('doi')} "
                        f"({m.get('access_status_flag', '')})"
                    )
                except Exception:
                    continue

    audit_path = Path(audit_csv_str) if audit_csv_str.strip() else None
    crawler_paths: List[Path] = []
    if crawler_csv_str.strip():
        cp = Path(crawler_csv_str.strip())
        if cp.is_file():
            crawler_paths.append(cp)
    for extra_cp in find_default_crawler_csvs():
        if extra_cp not in crawler_paths:
            crawler_paths.append(extra_cp)

    tab_missing, tab_contribute = st.tabs([
        "📋 Artigos Faltantes (Contribua Aqui)",
        "📤 Formulário de Contribuição (3 Camadas)",
    ])

    # ==========================================================================
    # ABA 1: ARTIGOS FALTANTES (CONTRIBUA AQUI)
    # ==========================================================================
    with tab_missing:
        st.subheader("Artigos Faltantes & Espécies Prioritárias para Contribuição")
        st.caption(
            "Lista consolidada de espécies em `TRUE_LITERATURE_ABSENCE` e `CANDIDATE_EXTRACTION_LOSS` "
            "(`species_completeness_audit.csv`) + referências não recuperadas pelos crawlers WoRMS."
        )

        include_all_inc = st.checkbox(
            "Incluir também outras pendências da auditoria (ex.: MISSING_TEXT, LIKELY_CONVENTION_SINGLE_VIEW)",
            value=False,
        )
        catalog = load_missing_articles_catalog(
            audit_csv=audit_path,
            crawler_csvs=crawler_paths,
            include_all_audit_incomplete=include_all_inc,
        )

        if not catalog:
            st.warning(
                "Nenhum artigo faltante carregado. Verifique os caminhos de `species_completeness_audit.csv` "
                "e dos CSVs do crawler na barra lateral."
            )
        else:
            # KPIs rápidos da fila de contribuição
            n_oa = sum(1 for r in catalog if r["access_status_flag"] == FLAG_OPEN_ACCESS)
            n_closed = sum(1 for r in catalog if r["access_status_flag"] == FLAG_CLOSED_ACCESS)
            n_unv = sum(1 for r in catalog if r["access_status_flag"] == FLAG_UNVERIFIED)
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total na Fila", len(catalog))
            k2.metric(FLAG_OPEN_ACCESS, n_oa)
            k3.metric(FLAG_CLOSED_ACCESS, n_closed)
            k4.metric(FLAG_UNVERIFIED, n_unv)

            f1, f2, f3, f4 = st.columns([2, 1, 1, 1])
            with f1:
                search_q = st.text_input(
                    "Buscar por espécie, título, DOI ou ano",
                    placeholder="Ex.: Campylaspis, 10.11646, 2018...",
                ).strip().lower()
            with f2:
                orders_avail = sorted({r["order"] for r in catalog if r["order"]})
                ord_filter = st.selectbox("Ordem", ["Todas"] + orders_avail, key="missing_ord_filter")
            with f3:
                cats_avail = sorted({r["source_category"] for r in catalog if r["source_category"]})
                cat_filter = st.selectbox("Categoria", ["Todas"] + cats_avail, key="missing_cat_filter")
            with f4:
                flag_filter = st.selectbox(
                    "Status de Acesso",
                    ["Todos", FLAG_OPEN_ACCESS, FLAG_CLOSED_ACCESS, FLAG_UNVERIFIED],
                    key="missing_flag_filter",
                )

            filtered_cat = [
                r for r in catalog
                if (ord_filter == "Todas" or r["order"] == ord_filter)
                and (cat_filter == "Todas" or r["source_category"] == cat_filter)
                and (flag_filter == "Todos" or r["access_status_flag"] == flag_filter)
                and (
                    not search_q
                    or search_q in f"{r['species_name']} {r['order']} {r['title']} {r['doi']} {r['publication_year']}".lower()
                )
            ]

            st.caption(f"Exibindo **{len(filtered_cat)}** de {len(catalog)} registro(s).")

            table_rows = [
                {
                    "Status de Acesso": r["access_status_flag"],
                    "Ordem": r["order"],
                    "Espécie": r["species_name"],
                    "Título / Referência": r["title"],
                    "DOI": r["doi"] or "—",
                    "Ano": r["publication_year"] or "—",
                    "Categoria": r["source_category"],
                }
                for r in filtered_cat
            ]
            st.dataframe(table_rows, use_container_width=True, height=380, hide_index=True)

            if filtered_cat:
                st.markdown("#### Selecionar um artigo faltante para preencher o formulário")
                pick_labels = [
                    f"{r['access_status_flag']} | [{r['order']}] {r['species_name']} ({r['publication_year'] or 's.d.'}) "
                    f"— DOI: {r['doi'] or 'sem DOI'} | {r['title'][:70]}"
                    for r in filtered_cat
                ]
                pick_idx = st.selectbox(
                    "Escolha o artigo/espécie que você deseja contribuir",
                    range(len(filtered_cat)),
                    format_func=lambda i: pick_labels[i],
                )
                picked = filtered_cat[pick_idx]
                b1, b2 = st.columns([2, 2])
                with b1:
                    if st.button("➡️ Pré-preencher Formulário de Contribuição", type="primary", use_container_width=True):
                        st.session_state["prefill_order"] = (
                            picked["order"] if picked["order"] in TARGET_ORDERS else TARGET_ORDERS[0]
                        )
                        st.session_state["prefill_species"] = picked["species_name"]
                        st.session_state["prefill_doi"] = picked["doi"]
                        st.session_state["prefill_year"] = picked["publication_year"]
                        st.session_state["prefill_access_flag"] = picked["access_status_flag"]
                        st.session_state["prefill_title"] = picked["title"]
                        st.success(
                            f"✅ Formulário pré-preenchido com **{picked['species_name']}** "
                            f"({picked['publication_year'] or 's.d.'}) · DOI `{picked['doi'] or 'a informar'}`. "
                            "Abra a aba **📤 Formulário de Contribuição (3 Camadas)** acima para concluir!"
                        )
                with b2:
                    if picked["doi"] and st.button("🔍 Checar Open Access deste DOI agora", use_container_width=True):
                        with st.spinner("Consultando OpenAlex / Unpaywall / Crossref..."):
                            live_oa = check_open_access(picked["doi"], unpaywall_email=unpaywall_email)
                        st.session_state["last_oa_result"] = live_oa
                        st.session_state["prefill_access_flag"] = live_oa["access_status_flag"]
                        if live_oa.get("publication_year"):
                            st.session_state["prefill_year"] = str(live_oa["publication_year"])
                        st.info(
                            f"Resultado ao vivo para `{picked['doi']}`: **{live_oa['access_status_flag']}** "
                            f"(status: `{live_oa['oa_status']}` | licença: `{live_oa['license'] or 'não informada'}`)"
                        )

    # ==========================================================================
    # ABA 2: FORMULÁRIO DE CONTRIBUIÇÃO (3 CAMADAS)
    # ==========================================================================
    with tab_contribute:
        if st.session_state.get("prefill_species") or st.session_state.get("prefill_doi"):
            st.info(
                f"🎯 **Item selecionado da fila:** {st.session_state.get('prefill_access_flag', FLAG_UNVERIFIED)} · "
                f"**{st.session_state.get('prefill_species', '')}** ({st.session_state.get('prefill_year') or 's.d.'}) · "
                f"DOI: `{st.session_state.get('prefill_doi') or 'não informado'}`"
            )

        # ----------------------------------------------------------------------
        # CAMADA 1 — LOGIN / IDENTIDADE ORCID
        # ----------------------------------------------------------------------
        st.subheader("Camada 1 — Identidade Acadêmica (ORCID iD)")
        c1, c2, c3 = st.columns([2, 2, 1])
        with c1:
            orcid_input = st.text_input(
                "ORCID iD (fluxo simulado no MVP local)",
                value=st.session_state.get("orcid_prefill", ""),
                placeholder="0000-0002-1825-0097",
                help="Validação local pelo dígito verificador ISO 7064 Mod 11-2 (na versão web: OAuth 2.0 oficial do ORCID).",
            )
        with c2:
            contributor_name = st.text_input(
                "Nome do contribuidor (para crédito CRediT)",
                placeholder="Ex.: Maria Luiza Duda",
            )
        with c3:
            st.write("")
            st.write("")
            if st.button("Usar ORCID de exemplo", help="Preenche 0000-0002-1825-0097 (Josiah Carberry)."):
                st.session_state["orcid_prefill"] = "0000-0002-1825-0097"
                st.rerun()

        orcid_ok, orcid_norm, orcid_msg = validate_orcid(orcid_input)
        if orcid_input.strip():
            if orcid_ok:
                st.success(f"✅ {orcid_msg} — `{orcid_norm}`")
            else:
                st.error(f"❌ {orcid_msg}")
        else:
            st.info("Informe um ORCID iD válido para habilitar a submissão.")

        st.divider()

        # ----------------------------------------------------------------------
        # CAMADA 2 — DADOS DO ARTIGO / ESPÉCIE + CHECAGEM OPEN ACCESS
        # ----------------------------------------------------------------------
        st.subheader("Camada 2 — Artigo / Espécie & Checagem Automática Open Access")
        prefill_ord = st.session_state.get("prefill_order", TARGET_ORDERS[0])
        ord_idx = list(TARGET_ORDERS).index(prefill_ord) if prefill_ord in TARGET_ORDERS else 0

        t1, t2, t3 = st.columns([1, 2, 1])
        with t1:
            selected_order = st.selectbox("Ordem (Peracarida)", list(TARGET_ORDERS), index=ord_idx)
        with t2:
            selected_species = st.text_input(
                "Espécie alvo",
                value=st.session_state.get("prefill_species", ""),
                placeholder="Ex.: Campylaspis capsa",
            )
        with t3:
            pub_year_input = st.text_input(
                "Ano de publicação",
                value=st.session_state.get("prefill_year", ""),
                placeholder="Ex.: 2018 ou 1924",
            )

        d1, d2 = st.columns([3, 1])
        with d1:
            doi_input = st.text_input(
                "DOI do artigo taxonômico (ou identificador histórico se anterior ao DOI)",
                value=st.session_state.get("prefill_doi", ""),
                placeholder="10.11646/zootaxa.5123.1.1",
            )
        with d2:
            st.write("")
            st.write("")
            check_clicked = st.button("🔍 Verificar Open Access", type="primary", use_container_width=True)

        if check_clicked:
            with st.spinner("Consultando OpenAlex / Unpaywall / Crossref..."):
                oa_res = check_open_access(doi_input, unpaywall_email=unpaywall_email)
            st.session_state["last_oa_result"] = oa_res
            st.session_state["prefill_access_flag"] = oa_res["access_status_flag"]
            if oa_res.get("publication_year") and not pub_year_input.strip():
                st.session_state["prefill_year"] = str(oa_res["publication_year"])

        oa_res: Optional[Dict[str, Any]] = st.session_state.get("last_oa_result")
        oa_matches_current = bool(oa_res and normalize_doi(doi_input) and normalize_doi(doi_input) == oa_res.get("doi"))
        current_access_flag = (
            oa_res["access_status_flag"]
            if oa_matches_current and oa_res
            else st.session_state.get("prefill_access_flag", FLAG_UNVERIFIED)
        )

        if oa_matches_current and oa_res:
            if oa_res.get("found"):
                m1, m2, m3 = st.columns(3)
                m1.metric("Status de Acesso", oa_res["access_status_flag"])
                m2.metric("Status OA", str(oa_res.get("oa_status") or "unknown").upper())
                m3.metric("Licença", oa_res.get("license") or "não informada")
                st.markdown(
                    f"**Título:** {oa_res.get('title') or '—'} ({oa_res.get('publication_year') or pub_year_input or 's.d.'})  \n"
                    f"**Fonte primária:** `{oa_res.get('source_primary')}` · "
                    f"**Autores:** {', '.join(oa_res.get('authors', [])[:6]) or '—'}"
                )
                if oa_res.get("oa_url"):
                    st.markdown(f"**URL Open Access:** {oa_res['oa_url']}")
            else:
                st.warning(
                    f"DOI `{oa_res.get('doi')}` não localizado nas APIs públicas ({oa_res.get('errors')}). "
                    "Tratado como **não verificado / fechado** na Camada 3."
                )

        st.divider()

        # ----------------------------------------------------------------------
        # CAMADA 3 — GATE DE AUTORIA & LEGACY STEWARDSHIP
        # ----------------------------------------------------------------------
        st.subheader("Camada 3 — Gate de Autoria, Legacy Stewardship & Staging")

        oa_verified = bool(oa_matches_current and oa_res and oa_res.get("is_oa"))
        author_orcids = oa_res.get("author_orcids", []) if (oa_matches_current and oa_res) else []
        orcid_matches_author = bool(orcid_ok and orcid_norm in author_orcids)

        contributor_role = st.selectbox(
            "Papel do contribuidor em relação a esta obra",
            options=list(CONTRIBUTOR_ROLES),
            index=0 if orcid_matches_author else 3 if (extract_year(pub_year_input) and int(extract_year(pub_year_input)) <= 1980) else 0,
        )

        authorship_declaration = False
        author_permission_proof = ""
        stewardship_institution = ""
        stewardship_justification = ""
        stewardship_legal_ack = False

        if oa_verified:
            st.success(f"✅ **{FLAG_OPEN_ACCESS} confirmado** — obra elegível para extração e recortes abertos.")
            license_choice = st.selectbox("Licença para os derivados", list(LICENSE_CHOICES_OA))
            gate_passed = True
        elif contributor_role == LEGACY_STEWARDSHIP_ROLE:
            st.warning(
                "🏛️ **Aviso de Responsabilidade Legal e Editorial (Legacy Stewardship):** "
                "Ao submeter um artigo histórico ou de autor falecido/inacessível em nome de um laboratório "
                "ou curadoria institucional, você assume responsabilidade editorial pela veracidade da fonte "
                "e pela conformidade com direitos autorais (domínio público, cessão institucional ou uso restrito "
                "a metadados/coordenadas). O PDF original **nunca** é redistribuído no GitHub ou no Hugging Face."
            )
            s1, s2 = st.columns(2)
            with s1:
                stewardship_institution = st.text_input(
                    "Instituição / Laboratório / Coleção Científica *",
                    placeholder="Ex.: Laboratório de Carcinologia — MOUFPE / UFPE",
                )
            with s2:
                stewardship_justification = st.text_input(
                    "Justificativa de Stewardship *",
                    placeholder="Ex.: Artigo histórico (1924) / autor falecido, obra do acervo institucional",
                )
            license_choice = st.selectbox("Política de licenciamento / curadoria", list(LICENSE_CHOICES_STEWARDSHIP))
            stewardship_legal_ack = st.checkbox(
                "Declaro estar agindo como membro de laboratório/curador institucional, assumo a responsabilidade "
                "legal/editorial desta submissão de Legacy Stewardship e confirmo que o PDF sob copyright não será redistribuído."
            )
            authorship_declaration = stewardship_legal_ack
            gate_passed = bool(
                stewardship_legal_ack
                and stewardship_institution.strip()
                and stewardship_justification.strip()
            )
        elif contributor_role in {"Autor", "Autor Correspondente", "Coautor"}:
            if orcid_matches_author:
                st.success(f"✅ Seu ORCID (`{orcid_norm}`) foi confirmado na lista de autores do DOI!")
                authorship_declaration = st.checkbox(
                    f"Confirmo atuar como **{contributor_role}** desta obra e autorizo o processamento conforme a licença abaixo.",
                    value=True,
                )
                license_choice = st.selectbox("Licença / política de redistribuição", list(LICENSE_CHOICES_CLOSED_AUTHOR))
                gate_passed = authorship_declaration
            else:
                st.warning(
                    f"🔒 **{current_access_flag}** — seu ORCID ainda não apareceu automaticamente nos metadados do DOI. "
                    "Informe a referência institucional para o registro de auditoria."
                )
                author_permission_proof = st.text_input(
                    "Afiliação / referência de autoria *",
                    placeholder="Ex.: Autor correspondente (email@instituicao.edu) / manuscrito aceito do autor",
                )
                authorship_declaration = st.checkbox(
                    f"Declaro formalmente ser **{contributor_role}** desta obra e possuir autorização para este envio."
                )
                license_choice = st.selectbox("Licença / política de redistribuição", list(LICENSE_CHOICES_CLOSED_AUTHOR))
                gate_passed = bool(authorship_declaration and author_permission_proof.strip())
        else:
            st.info(
                "🔒 **Contribuição de terceiro em artigo Closed Access:** sem cessão autoral, apenas metadados "
                "e coordenadas (`box_2d_raw`) podem ser redistribuídos; imagens/PDFs sob copyright ficam isolados."
            )
            license_choice = st.selectbox("Política permitida", list(LICENSE_CHOICES_CLOSED_THIRD_PARTY))
            authorship_declaration = st.checkbox(
                "Confirmo que nenhuma imagem ou PDF sob copyright será redistribuído publicamente."
            )
            gate_passed = authorship_declaration

        contrib_kind_label = st.radio(
            "Tipo de arquivo a enviar para staging",
            options=["PDF do artigo (extração completa)", "Recortes PNG prontos (lateral_body / dorsal_body)"],
            horizontal=True,
        )
        contrib_kind = "pdf" if contrib_kind_label.startswith("PDF") else "png_views"

        if contrib_kind == "pdf":
            up = st.file_uploader("Upload do PDF (1 arquivo)", type=["pdf"], accept_multiple_files=False)
            uploaded_pairs: List[Tuple[str, bytes]] = [(up.name, up.getvalue())] if up is not None else []
        else:
            ups = st.file_uploader("Upload de recortes PNG (1 ou mais arquivos)", type=["png"], accept_multiple_files=True)
            uploaded_pairs = [(f.name, f.getvalue()) for f in (ups or [])]

        notes = st.text_area("Observações taxonômicas / proveniência (ex.: holótipo MOUFPE XXXX, Fig. 2A)", height=70)

        has_identifier = bool(normalize_doi(doi_input) or selected_species.strip())
        can_submit = bool(orcid_ok and has_identifier and gate_passed and uploaded_pairs)
        if st.button("📦 Salvar em submissions_staging/<sha256>/", type="primary", disabled=not can_submit):
            gate_info = {
                "contributor_role": contributor_role,
                "oa_verified": oa_verified,
                "orcid_matched_doi_authors": orcid_matches_author,
                "authorship_declaration_accepted": authorship_declaration,
                "author_permission_reference": author_permission_proof.strip(),
                "stewardship_declaration": {
                    "is_legacy_stewardship": contributor_role == LEGACY_STEWARDSHIP_ROLE,
                    "institution_or_lab": stewardship_institution.strip(),
                    "justification": stewardship_justification.strip(),
                    "legal_responsibility_accepted": stewardship_legal_ack,
                },
                "gate_passed": gate_passed,
            }
            oa_snapshot = oa_res if (oa_matches_current and oa_res) else {
                "doi": normalize_doi(doi_input),
                "found": False,
                "is_oa": oa_verified,
                "oa_status": "unchecked",
                "access_status_flag": current_access_flag,
                "license": "",
            }
            target_dir, record = stage_submission(
                staging_root=staging_root,
                orcid_id=orcid_norm,
                contributor_name=contributor_name,
                doi=doi_input,
                order=selected_order,
                species_name=selected_species,
                publication_year=pub_year_input,
                access_status_flag=current_access_flag,
                contribution_kind=contrib_kind,
                license_choice=license_choice,
                oa_verification=oa_snapshot,
                authorship_gate=gate_info,
                uploaded_files=uploaded_pairs,
                notes=notes,
            )
            st.success(f"✅ Submissão gravada com sucesso em `{target_dir}`!")
            st.json(record)
            st.info(
                "**Próximos passos no pipeline local (sem sobrescrever o Hugging Face):**\n"
                f"1. `run_daily_batch.py` (para PDFs em `{target_dir}`)\n"
                "2. `clean_quarantine_images.py --generous-raw-only`\n"
                "3. `build_quarantine_reviewer.py` (`review_quarantine.html`)"
            )

        if not can_submit:
            missing_bits = []
            if not orcid_ok:
                missing_bits.append("ORCID iD válido")
            if not has_identifier:
                missing_bits.append("DOI ou espécie alvo")
            if not gate_passed:
                missing_bits.append("preenchimento completo do Gate de Autoria / Stewardship")
            if not uploaded_pairs:
                missing_bits.append("arquivo PDF ou PNG")
            st.caption(f"Para habilitar o envio, complete: {', '.join(missing_bits)}.")


if __name__ == "__main__":
    run_streamlit_app()
