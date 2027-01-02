#!/usr/bin/env python3
"""MVP local (Streamlit) do módulo colaborativo "Living Dataset" com ORCID + checagem OA.

Executa localmente com **0 chamadas à API do Gemini** e sem chaves pagas:
1. Camada 1 — Identidade acadêmica: validação de ORCID iD (formato + checksum ISO 7064 Mod 11-2).
2. Camada 2 — Seleção de espécie pendente (``species_completeness_audit.csv``) ou novo DOI
   + checagem automática de licença Open Access via OpenAlex / Unpaywall / Crossref.
3. Camada 3 — Gate de autoria para artigos Closed Access + upload de PDF ou PNGs salvando
   em ``submissions_staging/<sha256>/`` junto com um ``metadata.json`` imutável de auditoria.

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
HTTP_TIMEOUT_SEC = 12
USER_AGENT = "PeracaridaLivingDatasetMVP/1.0 (https://github.com/maria-luiza-duda/peracarida-dataset-automation)"

TARGET_ORDERS: Tuple[str, ...] = (
    "Amphipoda",
    "Cumacea",
    "Isopoda",
    "Mysida",
    "Tanaidacea",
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

LICENSE_CHOICES_CLOSED_THIRD_PARTY: Tuple[str, ...] = (
    "METADATA_ONLY_NO_IMAGE_REDISTRIBUTION (Apenas metadados e coordenadas box_2d_raw; sem redistribuir PDF/PNG)",
)


# ==============================================================================
# CAMADA 1: VALIDAÇÃO DE ORCID iD (ISO 7064 Mod 11-2)
# ==============================================================================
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


# ==============================================================================
# CAMADA 2: CHECAGEM AUTOMÁTICA OPEN ACCESS (OpenAlex / Unpaywall / Crossref)
# ==============================================================================
def normalize_doi(raw: str) -> str:
    text = (raw or "").strip()
    text = DOI_PREFIX_RE.sub("", text).strip()
    return text.rstrip(".")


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
        lic = str(best_loc.get("license") or prim_loc.get("license") or "").strip()
        result["license"] = lic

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

    return result


# ==============================================================================
# LEITURA DE ESPÉCIES PENDENTES (species_completeness_audit.csv)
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
            rows.append({
                "order": (r.get("order") or "").strip(),
                "species_name": (r.get("species_name") or "").strip(),
                "reference_author_year": (r.get("reference_author_year") or "").strip(),
                "doi": (r.get("doi") or "").strip(),
                "pdf_file": (r.get("pdf_file") or "").strip(),
                "has_lateral_img": (r.get("has_lateral_img") or "").strip(),
                "has_dorsal_img": (r.get("has_dorsal_img") or "").strip(),
                "has_body_description": (r.get("has_body_description") or "").strip(),
                "completeness_tier": tier,
                "missing_reason_refined": reason_ref,
                "missing_summary": summary,
            })
    return rows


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
    record: Dict[str, Any] = {
        "schema_version": "living_dataset_submission_v1.0",
        "orcid_id": normalize_orcid(orcid_id),
        "contributor_name": contributor_name.strip(),
        "doi": normalize_doi(doi),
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

    st.title("🦐 Peracarida Living Dataset — Contribuição Colaborativa (MVP Local)")
    st.caption(
        "Fluxo aberto em 3 camadas: ORCID iD → Checagem automática Open Access (OpenAlex/Unpaywall/Crossref) "
        "→ Gate de autoria & staging auditável. **0 chamadas Gemini · 0 alterações no Hugging Face.**"
    )

    # Sidebar — caminhos locais e submissões já registradas
    with st.sidebar:
        st.header("Configuração Local")
        default_csv = find_default_audit_csv()
        audit_csv_str = st.text_input(
            "Caminho do species_completeness_audit.csv",
            value=str(default_csv) if default_csv else "species_audit_out/species_completeness_audit.csv",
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
                        f"({m.get('orcid_id')})"
                    )
                except Exception:
                    continue

    # --------------------------------------------------------------------------
    # CAMADA 1 — LOGIN / IDENTIDADE ORCID
    # --------------------------------------------------------------------------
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
        contributor_name = st.text_input("Nome do contribuidor (para crédito CRediT)", placeholder="Ex.: Maria Luiza Duda")
    with c3:
        st.write("")
        st.write("")
        if st.button("Usar ORCID de exemplo", help="Preenche o ORCID oficial de teste 0000-0002-1825-0097 (Josiah Carberry)."):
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

    # --------------------------------------------------------------------------
    # CAMADA 2 — ESPÉCIE PENDENTE OU NOVO DOI + CHECAGEM OPEN ACCESS
    # --------------------------------------------------------------------------
    st.subheader("Camada 2 — Espécie Pendente ou Novo DOI + Checagem Open Access")
    audit_path = Path(audit_csv_str) if audit_csv_str.strip() else None
    pending_rows = load_pending_species(audit_path)

    mode = st.radio(
        "Origem da contribuição",
        options=["Espécie pendente (species_completeness_audit.csv)", "Novo artigo / DOI"],
        horizontal=True,
    )

    selected_order = TARGET_ORDERS[0]
    selected_species = ""
    doi_default = ""

    if mode.startswith("Espécie pendente"):
        if not pending_rows:
            st.warning(
                f"Arquivo `{audit_csv_str}` não encontrado ou sem pendências. "
                "Informe o caminho correto na barra lateral ou escolha **Novo artigo / DOI**."
            )
        else:
            f1, f2 = st.columns(2)
            with f1:
                order_filter = st.selectbox("Filtrar por ordem", ["Todas"] + list(TARGET_ORDERS))
            with f2:
                reasons_avail = sorted({r["missing_reason_refined"] for r in pending_rows if r["missing_reason_refined"]})
                reason_filter = st.selectbox("Filtrar por motivo de ausência", ["Todos"] + reasons_avail)

            filtered = [
                r for r in pending_rows
                if (order_filter == "Todas" or r["order"] == order_filter)
                and (reason_filter == "Todos" or r["missing_reason_refined"] == reason_filter)
            ]
            st.caption(f"{len(filtered)} espécie(s) pendente(s) correspondente(s) ao filtro.")
            if filtered:
                labels = [
                    f"[{r['order']}] {r['species_name']} ({r['reference_author_year']}) — "
                    f"{r['completeness_tier']} | {r['missing_reason_refined']} | Lat:{r['has_lateral_img']} Dor:{r['has_dorsal_img']}"
                    for r in filtered
                ]
                idx = st.selectbox("Selecione a espécie pendente", range(len(filtered)), format_func=lambda i: labels[i])
                chosen = filtered[idx]
                selected_order = chosen["order"] or TARGET_ORDERS[0]
                selected_species = chosen["species_name"]
                doi_default = chosen["doi"]
                st.info(
                    f"**Alvo selecionado:** *{selected_species}* (`{selected_order}`) · "
                    f"Pendência: `{chosen['missing_summary']}` · DOI registrado: `{doi_default or 'não informado'}`"
                )
    else:
        n1, n2 = st.columns(2)
        with n1:
            selected_order = st.selectbox("Ordem (Peracarida)", list(TARGET_ORDERS))
        with n2:
            selected_species = st.text_input("Espécie (ex.: Campylaspis capsa)", placeholder="Gênero espécie")

    d1, d2 = st.columns([3, 1])
    with d1:
        doi_input = st.text_input(
            "DOI do artigo taxonômico",
            value=doi_default,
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

    oa_res: Optional[Dict[str, Any]] = st.session_state.get("last_oa_result")
    if oa_res and normalize_doi(doi_input) == oa_res.get("doi"):
        if oa_res.get("found"):
            m1, m2, m3 = st.columns(3)
            m1.metric("Open Access?", "SIM (OA)" if oa_res["is_oa"] else "NÃO (Closed)")
            m2.metric("Status OA", str(oa_res.get("oa_status") or "unknown").upper())
            m3.metric("Licença", oa_res.get("license") or "não informada")
            st.markdown(
                f"**Título:** {oa_res.get('title') or '—'} ({oa_res.get('publication_year') or 's.d.'})  \n"
                f"**Fonte primária:** `{oa_res.get('source_primary')}` · "
                f"**Autores:** {', '.join(oa_res.get('authors', [])[:6]) or '—'}"
            )
            if oa_res.get("oa_url"):
                st.markdown(f"**URL Open Access:** {oa_res['oa_url']}")
        else:
            st.warning(
                f"DOI `{oa_res.get('doi')}` não localizado automaticamente nas APIs públicas "
                f"({oa_res.get('errors')}). Ele será tratado como **Closed Access / não verificado** na Camada 3."
            )

    st.divider()

    # --------------------------------------------------------------------------
    # CAMADA 3 — GATE DE AUTORIA (CLOSED ACCESS) & UPLOAD PARA STAGING
    # --------------------------------------------------------------------------
    st.subheader("Camada 3 — Gate de Autoria, Licença e Upload para Staging Isolado")

    oa_verified = bool(oa_res and normalize_doi(doi_input) == oa_res.get("doi") and oa_res.get("is_oa"))
    author_orcids = oa_res.get("author_orcids", []) if (oa_res and normalize_doi(doi_input) == oa_res.get("doi")) else []
    orcid_matches_author = bool(orcid_ok and orcid_norm in author_orcids)

    authorship_declaration = False
    author_permission_proof = ""

    if oa_verified:
        st.success("✅ **Open Access confirmado** — publicação elegível para extração e recortes abertos.")
        license_choice = st.selectbox("Escolha de licença para os derivados", list(LICENSE_CHOICES_OA))
        gate_passed = True
    else:
        st.warning(
            "🔒 **Gate de Autoria (Closed Access / OA não confirmado):** "
            "para proteger direitos autorais, PDFs/PNGs de artigos fechados exigem comprovação de autoria "
            "ou cessão formal pelos autores. O PDF original **nunca** é redistribuído."
        )
        if orcid_matches_author:
            st.success(f"✅ Seu ORCID (`{orcid_norm}`) consta na lista oficial de autores deste DOI!")
            authorship_declaration = st.checkbox(
                "Declaro ser autor/coautor desta obra e autorizo o uso dos recortes taxonômicos derivados segundo a licença abaixo.",
                value=True,
            )
            license_choice = st.selectbox("Licença / política de redistribuição", list(LICENSE_CHOICES_CLOSED_AUTHOR))
            gate_passed = authorship_declaration
        else:
            role_closed = st.radio(
                "Vínculo com o artigo Closed Access",
                options=[
                    "Sou autor/coautor (ORCID ainda não indexado no DOI) ou possuo cessão formal por escrito",
                    "Sou terceiro (sem cessão formal — contribuir apenas com metadados/coordenadas)",
                ],
            )
            if role_closed.startswith("Sou autor"):
                author_permission_proof = st.text_input(
                    "Referência da autoria / cessão (ex.: e-mail institucional, carta de autorização ou link)",
                    placeholder="Ex.: Autor correspondente (email@ufpe.br) / permissão registrada em 2027-01-02",
                )
                authorship_declaration = st.checkbox(
                    "Declaro formalmente possuir direito autoral ou cessão expressa dos autores para este envio."
                )
                license_choice = st.selectbox("Licença / política de redistribuição", list(LICENSE_CHOICES_CLOSED_AUTHOR))
                gate_passed = bool(authorship_declaration and author_permission_proof.strip())
            else:
                license_choice = st.selectbox("Política permitida para terceiros", list(LICENSE_CHOICES_CLOSED_THIRD_PARTY))
                authorship_declaration = st.checkbox(
                    "Confirmo que nenhuma imagem ou PDF sob copyright será redistribuído (somente metadados/coordenadas)."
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

    can_submit = bool(orcid_ok and normalize_doi(doi_input) and gate_passed and uploaded_pairs)
    if st.button("📦 Salvar em submissions_staging/<sha256>/", type="primary", disabled=not can_submit):
        gate_info = {
            "oa_verified": oa_verified,
            "orcid_matched_doi_authors": orcid_matches_author,
            "authorship_declaration_accepted": authorship_declaration,
            "author_permission_reference": author_permission_proof.strip(),
            "gate_passed": gate_passed,
        }
        oa_snapshot = oa_res if (oa_res and normalize_doi(doi_input) == oa_res.get("doi")) else {
            "doi": normalize_doi(doi_input),
            "found": False,
            "is_oa": False,
            "oa_status": "unchecked",
            "license": "",
        }
        target_dir, record = stage_submission(
            staging_root=staging_root,
            orcid_id=orcid_norm,
            contributor_name=contributor_name,
            doi=doi_input,
            order=selected_order,
            species_name=selected_species,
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
        if not normalize_doi(doi_input):
            missing_bits.append("DOI")
        if not gate_passed:
            missing_bits.append("confirmação do Gate de Autoria/Licença")
        if not uploaded_pairs:
            missing_bits.append("arquivo PDF ou PNG")
        st.caption(f"Para habilitar o envio, complete: {', '.join(missing_bits)}.")


if __name__ == "__main__":
    run_streamlit_app()
