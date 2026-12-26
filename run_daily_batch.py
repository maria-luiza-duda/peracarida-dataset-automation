import os, json, time, io, re, math, difflib, ssl
import fitz  # PyMuPDF
import pandas as pd
from PIL import Image
from pydantic import BaseModel, Field
from typing import List, Optional, Literal
from google import genai
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaIoBaseDownload, MediaFileUpload

# ==============================================================================
# CONFIGURAÇÕES
# ==============================================================================
GEMINI_MODEL = "gemini-3.1-flash-lite"
MAX_PDFS_PER_DAY = int(os.environ.get("BATCH_SIZE", "").strip() or "45")
CHECKPOINT_SAVE_EVERY = 5
REQUEST_SLEEP_SEC = 5.5
DETECT_DPI = 140
CROP_DPI = 300
MAX_PLATES = 10
GEMINI_RETRY_DELAYS = (5, 10)
ALLOWED_CROP_LABELS = {"lateral_body", "dorsal_body"}
CROP_PADDING_RATIO = 0.04

SINGLE_SPECIMEN_TYPES = {"holotype", "lectotype", "neotype", "allotype"}
TAXONOMIC_STOPWORDS = {"sp", "nov", "spp", "aff", "cf", "gen", "et", "comb", "stat", "n", "indet", "gr"}
BINDING_COLUMNS = [
    "species_id",
    "pdf_sha256",
    "quality_tier",
    "order_corrected",
    "species_name",
    "body_length_mm",
    "provenance_guard_status",
    "specimen_provenance_text",
    "specimen_provenance",
    "lateral_views",
    "dorsal_views",
    "scale_bar_crops",
    "geometric_cues_3d",
    "diagnosis_habitus",
    "carapace_cephalon",
    "thorax_pereon",
    "abdomen_pleon_telson",
    "notes",
]

PERACARIDA_FOLDER_ID = None
_drive_creds = None
drive_service = None
gemini_client = None


def rebuild_drive_service():
    """Recria o cliente do Google Drive para recuperar conexões SSL/HTTP quebradas."""
    global _drive_creds, drive_service
    if _drive_creds is None:
        sa_info = json.loads(os.environ["GDRIVE_SERVICE_ACCOUNT_JSON"])
        _drive_creds = service_account.Credentials.from_service_account_info(
            sa_info, scopes=["https://www.googleapis.com/auth/drive"]
        )
    drive_service = build("drive", "v3", credentials=_drive_creds, cache_discovery=False)
    return drive_service


def init_clients():
    """Inicializa os clientes do Google Drive e Gemini a partir das variáveis de ambiente."""
    global PERACARIDA_FOLDER_ID, _drive_creds, drive_service, gemini_client
    PERACARIDA_FOLDER_ID = os.environ["GDRIVE_PERACARIDA_FOLDER_ID"]
    gemini_api_key = os.environ["GEMINI_API_KEY"]
    sa_info = json.loads(os.environ["GDRIVE_SERVICE_ACCOUNT_JSON"])

    _drive_creds = service_account.Credentials.from_service_account_info(
        sa_info, scopes=["https://www.googleapis.com/auth/drive"]
    )
    drive_service = build("drive", "v3", credentials=_drive_creds, cache_discovery=False)
    gemini_client = genai.Client(api_key=gemini_api_key)


# ==============================================================================
# RESILIÊNCIA E RETRY DA API GEMINI
# ==============================================================================
class GeminiQuotaExhaustedError(Exception):
    """Exceção dedicada para erro 429 RESOURCE_EXHAUSTED da API Gemini."""


class GeminiEmptyResponseError(Exception):
    """Exceção dedicada para resposta vazia ou None da API Gemini."""


def _get_error_status_code(exc):
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    resp = getattr(exc, "response", None)
    if resp is not None:
        code = getattr(resp, "status_code", None)
        if isinstance(code, int):
            return code
    return None


def _is_quota_exhausted_error(exc):
    code = _get_error_status_code(exc)
    if code == 429:
        return True
    msg = str(exc).upper()
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg


def _is_transient_gemini_error(exc):
    code = _get_error_status_code(exc)
    if code in (408, 502, 503, 504):
        return True
    if isinstance(exc, (ConnectionError, TimeoutError, OSError)):
        return True
    exc_name = type(exc).__name__.lower()
    if any(tok in exc_name for tok in ("timeout", "connect", "network", "transport", "protocol", "disconnected")):
        return True
    msg = str(exc).upper()
    transient_tokens = (
        "503",
        "UNAVAILABLE",
        "SERVICE UNAVAILABLE",
        "OVERLOADED",
        "502",
        "BAD GATEWAY",
        "504",
        "GATEWAY TIMEOUT",
        "DEADLINE_EXCEEDED",
        "TIMEOUT",
        "TIMED OUT",
        "CONNECTION",
        "REMOTE PROTOCOL",
        "SERVER DISCONNECTED",
        "TEMPORARY FAILURE",
        "RESET BY PEER",
        "BROKEN PIPE",
        "EOF OCCURRED",
        "NETWORK",
        "DNS",
    )
    return any(tok in msg for tok in transient_tokens)


def call_gemini_with_retry(
    contents,
    config=None,
    model=GEMINI_MODEL,
    retry_delays=GEMINI_RETRY_DELAYS,
    client=None,
):
    """Executa generate_content com retry progressivo (5s, 10s) para 503/rede e parada imediata em 429."""
    active_client = client or gemini_client
    if active_client is None:
        raise RuntimeError("Cliente Gemini não inicializado.")

    kwargs = {"model": model, "contents": contents}
    if config is not None:
        kwargs["config"] = config

    max_retries = len(retry_delays)
    for attempt in range(max_retries + 1):
        try:
            resp = active_client.models.generate_content(**kwargs)
            resp_text = getattr(resp, "text", None) if resp is not None else None
            if resp_text is None or not str(resp_text).strip():
                raise GeminiEmptyResponseError("resposta vazia da API Gemini (text=None ou vazio)")
            return resp
        except Exception as e:
            if _is_quota_exhausted_error(e):
                raise GeminiQuotaExhaustedError(str(e)) from e

            is_retryable = isinstance(e, GeminiEmptyResponseError) or _is_transient_gemini_error(e)
            if is_retryable and attempt < max_retries:
                wait_sec = retry_delays[attempt]
                reason = "resposta vazia da API" if isinstance(e, GeminiEmptyResponseError) else str(e)[:120]
                print(
                    f"  ⏳ Erro temporário na API Gemini ({reason}). "
                    f"Tentativa {attempt + 1}/{max_retries} em {wait_sec}s..."
                )
                time.sleep(wait_sec)
                continue

            raise


# ==============================================================================
# FUNÇÕES AUXILIARES E RESILIÊNCIA DO GOOGLE DRIVE
# ==============================================================================
def _is_ssl_error(exc):
    if isinstance(exc, ssl.SSLError):
        return True
    msg = str(exc).upper()
    return any(
        tok in msg
        for tok in ("SSL", "UNEXPECTED_EOF_WHILE_READING", "EOF OCCURRED", "DECRYPTION_FAILED")
    )


def _is_transient_drive_error(exc):
    if _is_ssl_error(exc):
        return True
    if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionError, TimeoutError, OSError)):
        return True
    if isinstance(exc, HttpError):
        status = getattr(getattr(exc, "resp", None), "status", None)
        if isinstance(status, int) and status >= 500:
            return True
    msg = str(exc).upper()
    return any(
        tok in msg
        for tok in (
            "BROKEN PIPE",
            "CONNECTION RESET",
            "RESET BY PEER",
            "TIMED OUT",
            "TIMEOUT",
            "REMOTE PROTOCOL",
            "SERVER DISCONNECTED",
            "TEMPORARY FAILURE",
        )
    )


def drive_execute_with_retry(request, retries=3, backoff=5, rebuild_on_ssl=True):
    """Executa request.execute() do Drive com retry progressivo para SSL, rede e HttpError 5xx."""
    for attempt in range(retries + 1):
        try:
            return request.execute(num_retries=retries)
        except Exception as e:
            if not _is_transient_drive_error(e) or attempt >= retries:
                raise
            wait_sec = backoff * (2 ** attempt)
            ssl_hit = _is_ssl_error(e)
            print(
                f"  ⏳ Erro temporário no Google Drive ({type(e).__name__}: {str(e)[:120]}). "
                f"Tentativa {attempt + 1}/{retries} em {wait_sec}s..."
            )
            if ssl_hit and rebuild_on_ssl:
                try:
                    rebuild_drive_service()
                    print("  🔄 Cliente do Google Drive recriado após falha de SSL.")
                except Exception as rebuild_exc:
                    print(f"  ⚠️ Falha ao recriar cliente do Drive: {str(rebuild_exc)[:120]}")
            time.sleep(wait_sec)


def find_child(parent_id, name, is_folder=False):
    mime_filter = "and mimeType='application/vnd.google-apps.folder'" if is_folder else ""
    q = f"'{parent_id}' in parents and name='{name}' and trashed=false {mime_filter}"
    req = drive_service.files().list(q=q, fields="files(id, name)")
    res = drive_execute_with_retry(req, retries=3, backoff=5, rebuild_on_ssl=True)
    files = res.get("files", [])
    return files[0]["id"] if files else None


def download_file(file_id, dest_path, retries=3, backoff=5):
    for attempt in range(retries + 1):
        try:
            req = drive_service.files().get_media(fileId=file_id)
            with io.FileIO(dest_path, "wb") as fh:
                downloader = MediaIoBaseDownload(fh, req)
                done = False
                while not done:
                    _, done = downloader.next_chunk(num_retries=retries)
            return
        except Exception as e:
            if not _is_transient_drive_error(e) or attempt >= retries:
                raise
            wait_sec = backoff * (2 ** attempt)
            if _is_ssl_error(e):
                try:
                    rebuild_drive_service()
                    print("  🔄 Cliente do Google Drive recriado após falha de SSL no download.")
                except Exception as rebuild_exc:
                    print(f"  ⚠️ Falha ao recriar cliente do Drive: {str(rebuild_exc)[:120]}")
            print(
                f"  ⏳ Falha no download do Drive ({file_id}): {type(e).__name__}: {str(e)[:120]}. "
                f"Tentativa {attempt + 1}/{retries} em {wait_sec}s..."
            )
            time.sleep(wait_sec)


def upload_or_update(parent_id, filename, local_path, mime_type="application/octet-stream", retries=3, backoff=5):
    existing_id = find_child(parent_id, filename)
    media = MediaFileUpload(local_path, mimetype=mime_type, resumable=True)
    if existing_id:
        req = drive_service.files().update(fileId=existing_id, media_body=media)
        drive_execute_with_retry(req, retries=retries, backoff=backoff, rebuild_on_ssl=True)
        return existing_id
    meta = {"name": filename, "parents": [parent_id]}
    req = drive_service.files().create(body=meta, media_body=media, fields="id")
    created = drive_execute_with_retry(req, retries=retries, backoff=backoff, rebuild_on_ssl=True)
    return created["id"]

def slugify(txt, max_len=35):
    return re.sub(r"[^A-Za-z0-9]+", "_", str(txt or "sp")).strip("_")[:max_len] or "sp"


# ==============================================================================
# CONSOLIDAÇÃO MULTIMODAL (DESCRIÇÕES + IMAGENS -> BINDING CSV & JSONL 3D)
# ==============================================================================
def _clean_str(val):
    if val is None:
        return ""
    if isinstance(val, float) and math.isnan(val):
        return ""
    return str(val).strip()


def _clean_float(val):
    if val is None or val == "":
        return None
    if isinstance(val, float) and math.isnan(val):
        return None
    try:
        num = float(val)
        return None if math.isnan(num) else num
    except (TypeError, ValueError):
        return None


def _dedup_preserve_order(items):
    seen = set()
    out = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _normalize_species_name(name):
    s = _clean_str(name).lower()
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(
        r"\b(gen\.\s*et\s*sp\.\s*nov\.?|sp\.\s*nov\.?|n\.\s*sp\.?|comb\.\s*nov\.?|stat\.\s*nov\.?)\b",
        "",
        s,
    )
    s = re.sub(r"\s+", " ", s).strip(" ,.;:")
    return s


def _extract_genus_epithet(norm_name):
    tokens = [t.strip(".,;:()") for t in norm_name.split() if t.strip(".,;:()")]
    genus = tokens[0] if tokens else ""
    epithet = ""
    for cand in tokens[1:]:
        if len(cand) >= 4 and cand not in TAXONOMIC_STOPWORDS and cand.isalpha():
            epithet = cand
            break
    return genus, epithet


def _get_image_reference(img_row):
    path_val = _clean_str(img_row.get("image_path"))
    if path_val:
        return path_val
    return _clean_str(img_row.get("image_file"))


def classify_provenance_guard(desc_provenance, img_provenances):
    """Classifica consistência de proveniência entre texto e imagens do par multimodal."""
    txt_prov = _clean_str(desc_provenance).lower()
    norm_img_provs = sorted({_clean_str(p).lower() or "unspecified" for p in img_provenances})

    explicit_provs = {p for p in norm_img_provs if p != "unspecified"}
    if txt_prov and txt_prov != "unspecified":
        explicit_provs.add(txt_prov)

    is_safe = (
        len(norm_img_provs) == 1
        and norm_img_provs[0] in SINGLE_SPECIMEN_TYPES
        and explicit_provs == {norm_img_provs[0]}
    )
    return "SAFE_SINGLE_TYPE" if is_safe else "CHECK_SPECIMEN_MIX"


def build_multimodal_binding(desc_records, img_records):
    """Cruza descrições e imagens por pdf_sha256 e species_name com guarda de proveniência."""
    if not desc_records or not img_records:
        return []

    df_d = pd.DataFrame(desc_records)
    df_i = pd.DataFrame(img_records)
    if df_d.empty or df_i.empty:
        return []

    if "pdf_sha256" not in df_d.columns or "pdf_sha256" not in df_i.columns:
        return []

    df_d = df_d.copy()
    df_i = df_i.copy()
    df_d["pdf_sha256"] = df_d["pdf_sha256"].apply(_clean_str)
    df_i["pdf_sha256"] = df_i["pdf_sha256"].apply(_clean_str)

    if "species_name" in df_d.columns:
        df_d["_sp_norm_dedup"] = df_d["species_name"].apply(_normalize_species_name)
        df_d = df_d.drop_duplicates(subset=["pdf_sha256", "_sp_norm_dedup"], keep="last")

    imgs_by_sha = {sha: grp for sha, grp in df_i.groupby("pdf_sha256", sort=False) if sha}
    binding = []

    for _, dr in df_d.iterrows():
        sha = _clean_str(dr.get("pdf_sha256"))
        sub_i = imgs_by_sha.get(sha)
        if sub_i is None or sub_i.empty:
            continue

        sp_name = _clean_str(dr.get("species_name"))
        nd = _normalize_species_name(sp_name)
        genus_d, ep_d = _extract_genus_epithet(nd)
        cfigs = {
            f.strip()
            for f in _clean_str(dr.get("cited_figure_numbers")).split(";")
            if f.strip()
        }

        matched_indices = []
        for ii, ir in sub_i.iterrows():
            ni = _normalize_species_name(ir.get("species_name"))
            fig = _clean_str(ir.get("figure_number"))
            if nd and ni:
                ni_tokens = [t.strip(".,;:()") for t in ni.split() if t.strip(".,;:()")]
                if (
                    nd == ni
                    or (ep_d and re.search(rf"\b{re.escape(ep_d)}\b", ni))
                    or (len(ni_tokens) >= 2 and difflib.SequenceMatcher(None, nd, ni).ratio() >= 0.85)
                ):
                    matched_indices.append(ii)
                elif len(ni_tokens) == 1 and genus_d and ni_tokens[0] == genus_d and fig and cfigs and fig in cfigs:
                    matched_indices.append(ii)
            elif not ni and fig and cfigs and fig in cfigs:
                matched_indices.append(ii)

        if not matched_indices:
            continue

        m_df = sub_i.loc[matched_indices]
        lat = _dedup_preserve_order(
            _get_image_reference(ir)
            for _, ir in m_df[m_df["label"].isin(["lateral_body", "carapace_lateral"])].iterrows()
        )
        dor = _dedup_preserve_order(
            _get_image_reference(ir)
            for _, ir in m_df[m_df["label"].isin(["dorsal_body", "carapace_dorsal"])].iterrows()
        )
        sb = _dedup_preserve_order(
            _get_image_reference(ir)
            for _, ir in m_df[m_df["label"] == "scale_bar"].iterrows()
        )

        body_df = m_df[m_df["label"] != "scale_bar"]
        prov_source = body_df if not body_df.empty else m_df
        img_provs = sorted(
            {_clean_str(p).lower() or "unspecified" for p in prov_source["specimen_provenance"].tolist()}
        )
        txt_prov = _clean_str(dr.get("specimen_provenance_text")).lower() or "unspecified"
        guard_status = classify_provenance_guard(txt_prov, img_provs)

        binding.append({
            "species_id": _clean_str(dr.get("species_id")),
            "pdf_sha256": sha,
            "quality_tier": "GOLD_LAT_DOR" if (lat and dor) else "SILVER_SINGLE_VIEW",
            "order_corrected": _clean_str(dr.get("order_corrected")),
            "species_name": sp_name,
            "body_length_mm": _clean_float(dr.get("body_length_mm")),
            "provenance_guard_status": guard_status,
            "specimen_provenance_text": txt_prov,
            "specimen_provenance": ";".join(img_provs),
            "lateral_views": ";".join(lat),
            "dorsal_views": ";".join(dor),
            "scale_bar_crops": ";".join(sb),
            "geometric_cues_3d": _clean_str(dr.get("geometric_cues_3d")),
            "diagnosis_habitus": _clean_str(dr.get("diagnosis_habitus")),
            "carapace_cephalon": _clean_str(dr.get("carapace_cephalon")),
            "thorax_pereon": _clean_str(dr.get("thorax_pereon")),
            "abdomen_pleon_telson": _clean_str(dr.get("abdomen_pleon_telson")),
            "notes": _clean_str(dr.get("notes_multimodal_or_editorial")),
        })

    return binding


def consolidate_multimodal_outputs(desc_records, img_records, csv_path, jsonl_path):
    """Gera os arquivos peracarida_multimodal_binding_vlm.csv e peracarida_vlm_3d_ready.jsonl."""
    binding = build_multimodal_binding(desc_records, img_records)
    df_b = pd.DataFrame(binding, columns=BINDING_COLUMNS)
    df_b.to_csv(csv_path, index=False, encoding="utf-8-sig")

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rec in binding:
            f.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")

    return binding


# ==============================================================================
# GUARDA GEOMÉTRICA PÓS-CROP E PADDING SEGURO (ANTI-ESCALA / ANTI-LEGENDA)
# ==============================================================================
def compute_padded_crop_box(box_2d, img_width, img_height, padding_ratio=CROP_PADDING_RATIO):
    """Converte box_2d [ymin, xmin, ymax, xmax] (0-1000) em pixels com padding seguro."""
    y1, x1, y2, x2 = [float(v) / 1000.0 for v in box_2d]
    raw_x1, raw_y1 = int(round(x1 * img_width)), int(round(y1 * img_height))
    raw_x2, raw_y2 = int(round(x2 * img_width)), int(round(y2 * img_height))
    bw = max(0, raw_x2 - raw_x1)
    bh = max(0, raw_y2 - raw_y1)
    pad_x = int(round(bw * padding_ratio))
    pad_y = int(round(bh * padding_ratio))
    px1 = max(0, raw_x1 - pad_x)
    py1 = max(0, raw_y1 - pad_y)
    px2 = min(img_width, raw_x2 + pad_x)
    py2 = min(img_height, raw_y2 + pad_y)
    return px1, py1, px2, py2


def is_likely_scale_or_caption(crop_img, threshold=200):
    """Detecta recortes ruins (escala, legenda, miniatura, vazio ou bloco escuro)."""
    gray = crop_img.convert("L")
    w, h = gray.size
    if w < 60 or h < 40 or (w * h) < 4000:
        return True, "TINY_CROP_AREA"

    aspect_ratio = w / float(h)
    if aspect_ratio > 6.5 or aspect_ratio < 0.15:
        return True, "EXTREME_ASPECT_RATIO"

    pixels = gray.getdata()
    total = w * h
    dark = sum(1 for p in pixels if p < threshold)
    ink_ratio = dark / float(total) if total > 0 else 0.0

    if ink_ratio < 0.005:
        return True, "LOW_INK_EMPTY"
    if ink_ratio > 0.65:
        return True, "HIGH_INK_SOLID"

    # Heurística de tira fina (barra de escala ou linha de legenda)
    if (h < 110 and aspect_ratio >= 3.2) or (w < 110 and aspect_ratio <= 0.31):
        if ink_ratio < 0.08:
            return True, "LIKELY_SCALE_BAR"
        return True, "LIKELY_CAPTION_STRIP"

    # Tira horizontal de legenda com múltiplas linhas/faixas de texto uniformes
    if aspect_ratio >= 4.2 and h < 220 and 0.06 <= ink_ratio <= 0.45:
        return True, "LIKELY_CAPTION_STRIP"

    return False, ""


# ==============================================================================
# SCHEMAS PYDANTIC (MESMO PADRÃO DO NOTEBOOK 08 v2 + REGRAS NEGATIVAS RÍGIDAS)
# ==============================================================================
class BodyBox(BaseModel):
    label: Literal["lateral_body", "dorsal_body", "carapace_lateral", "carapace_dorsal", "scale_bar"] = Field(
        description=(
            "Use SOMENTE 'lateral_body' ou 'dorsal_body' para habitus completo (cabeça/rostro até telson/urópodos). "
            "NUNCA inclua barras de escala isoladas, legendas/textos, rótulos (Fig., A, B, scale), peças bucais, "
            "apêndices dissecados (antenas, mandíbulas, pereópodos, pleópodos, urópodos) ou detalhes de tegumento/SEM."
        )
    )
    panel_letter: str = Field(default="", description="Letra do painel se houver (ex.: A, B).")
    species_name: str = Field(default="", description="Binômio científico da espécie mostrada nesse painel.")
    specimen_provenance: Literal["holotype", "paratype", "allotype", "lectotype", "neotype", "unspecified"] = "unspecified"
    is_sem_or_photo: bool = Field(
        default=False,
        description="True se for micrografia SEM/MEV ou detalhe de tegumento (será excluído do recorte de habitus).",
    )
    box_2d: List[int] = Field(
        description=(
            "[ymin, xmin, ymax, xmax] normalizado 0-1000. Deve envolver o corpo inteiro sem cortar cabeça/rostro "
            "nem telson/urópodos; aperte a caixa se estiver sobrepondo apêndice solto ao lado ou texto/legenda."
        )
    )
    confidence: float = Field(default=0.9, description="Confiança entre 0 e 1.")

class PlateDetectionResult(BaseModel):
    page_has_whole_body_or_carapace_view: bool = Field(
        description="True somente se houver habitus completo (corpo inteiro) em vista lateral_body ou dorsal_body."
    )
    figure_number: str = ""
    caption_verbatim: str = ""
    dorsal_scope: Literal["whole_body", "carapace_only", "not_present"] = "not_present"
    scale_bar_present: bool = False
    editorial_anomaly_note: str = ""
    boxes: List[BodyBox] = Field(
        default_factory=list,
        description="Retorne SOMENTE caixas limpas de lateral_body e dorsal_body de corpo inteiro. Omita tudo o mais.",
    )

class SpeciesRecord(BaseModel):
    species_name: str
    order_corrected: Literal["Amphipoda", "Cumacea", "Isopoda", "Mysida", "Tanaidacea", "Other"]
    taxonomic_status: str = ""
    specimen_provenance_text: Literal["holotype", "paratype", "allotype", "lectotype", "neotype", "unspecified"] = "unspecified"
    body_length_mm: Optional[float] = None
    diagnosis_habitus: str = ""
    carapace_cephalon: str = ""
    thorax_pereon: str = ""
    abdomen_pleon_telson: str = ""
    cited_figure_numbers: List[str] = Field(default_factory=list)
    geometric_cues_3d: List[str] = Field(default_factory=list)
    notes_multimodal_or_editorial: str = ""

class ArticleExtractionResult(BaseModel):
    article_language: str = "en"
    true_year: Optional[int] = None
    true_authors_short: str = ""
    species: List[SpeciesRecord] = Field(default_factory=list)

# ==============================================================================
# EXECUÇÃO PRINCIPAL
# ==============================================================================
def main():
    init_clients()
    os.makedirs("work/imgs", exist_ok=True)

    # Localiza pastas no Drive
    pipeline_id = find_child(PERACARIDA_FOLDER_ID, "_pipeline", is_folder=True)
    vlm_id = find_child(PERACARIDA_FOLDER_ID, "_dataset_vlm", is_folder=True)
    vlm_img_id = find_child(vlm_id, "imagens", is_folder=True)
    vlm_desc_id = find_child(vlm_id, "descricoes", is_folder=True)
    vlm_bind_id = find_child(vlm_id, "binding", is_folder=True)

    # Baixa master_index.csv e checkpoint_vlm.json
    idx_file_id = find_child(pipeline_id, "master_index.csv")
    download_file(idx_file_id, "work/master_index.csv")
    df_index = pd.read_csv("work/master_index.csv")

    ckpt_id = find_child(vlm_id, "checkpoint_vlm.json")
    ckpt = {"done_sha": [], "desc_records": [], "img_records": []}
    if ckpt_id:
        download_file(ckpt_id, "work/checkpoint_vlm.json")
        with open("work/checkpoint_vlm.json", "r", encoding="utf-8") as f:
            ckpt = json.load(f)

    done_set = set(ckpt["done_sha"])
    batch_size = max(1, int(os.environ.get("BATCH_SIZE", "").strip() or MAX_PDFS_PER_DAY))
    pending = df_index[~df_index["sha256"].astype(str).isin(done_set)].head(batch_size)
    print(f"🚀 Lote diário: até {len(pending)} PDFs (BATCH_SIZE={batch_size} | concluídos antes: {len(done_set)}/{len(df_index)})")

    completed_this_run = 0
    unsaved_completed = 0

    if pending.empty:
        print("🎉 Todos os PDFs já foram processados! Atualizando saídas consolidadas...")
    else:
        order_folders = {
            o: find_child(vlm_img_id, o, is_folder=True)
            for o in ["Amphipoda", "Cumacea", "Isopoda", "Mysida", "Tanaidacea"]
        }
        raw_order_folders = {
            o: find_child(PERACARIDA_FOLDER_ID, o, is_folder=True)
            for o in ["Amphipoda", "Cumacea", "Isopoda", "Mysida", "Tanaidacea"]
        }

        for _, row in pending.iterrows():
            sha = str(row["sha256"])
            fallback_order = str(row.get("orders") or "Cumacea").split(";")[0].strip()
            pdf_name = os.path.basename(str(row.get("saved_paths") or "").split(";")[0].strip())
            if not pdf_name or fallback_order not in raw_order_folders:
                continue

            pdf_id = find_child(raw_order_folders[fallback_order], pdf_name)
            if not pdf_id:
                print(f"  ⚠️ PDF não encontrado no Drive: {fallback_order}/{pdf_name}")
                continue

            local_pdf = f"work/{pdf_name}"
            download_file(pdf_id, local_pdf)
            print(f"🔬 Processando: {pdf_name} ({fallback_order})")

            doc = None
            pdf_desc_records = []
            pdf_img_records = []
            pdf_local_pngs = []
            pdf_succeeded = False

            try:
                doc = fitz.open(local_pdf)
                # 1) Texto
                chunks, total = [], 0
                for pno in range(len(doc)):
                    txt = (doc[pno].get_text("text") or "").strip()
                    if not txt:
                        continue
                    tagged = f"\n--- [PÁGINA {pno+1}] ---\n{txt}"
                    if pno < 3 or re.search(r"\b(sp\.\s*nov|n\.\s*sp|diagnosis|description|carapace|pereon|pleon|holotype)\b", txt, re.I):
                        if total + len(tagged) > 52000:
                            break
                        chunks.append(tagged)
                        total += len(tagged)
                art_text = "".join(chunks)

                prompt_txt = (
                    "Extraia em JSON todas as espécies de Peracarida descritas/redescritas neste texto. "
                    "Preencha os 4 blocos macroscópicos no idioma original e exclua peças bucais/apêndices.\n"
                    f"<<<ARTICLE_TEXT>>>\n{art_text}\n<<<END_ARTICLE_TEXT>>>"
                )
                try:
                    resp_txt = call_gemini_with_retry(
                        contents=prompt_txt,
                        config={"response_mime_type": "application/json", "response_schema": ArticleExtractionResult},
                    )
                except GeminiEmptyResponseError:
                    print(f"  ⚠️ {pdf_name} ignorado neste lote: resposta vazia da API (extração de texto).")
                    continue
                time.sleep(REQUEST_SLEEP_SEC)
                raw_txt_json = getattr(resp_txt, "text", None) if resp_txt is not None else None
                if raw_txt_json is None or not str(raw_txt_json).strip():
                    print(f"  ⚠️ {pdf_name} ignorado neste lote: resposta vazia da API (extração de texto).")
                    continue
                text_res = ArticleExtractionResult.model_validate_json(raw_txt_json)

                sp_order_map = {}
                for sp in text_res.species:
                    ord_final = sp.order_corrected if sp.order_corrected in order_folders else fallback_order
                    sp_order_map[sp.species_name.lower()] = ord_final
                    pdf_desc_records.append({
                        "species_id": f"{sha[:8]}_{slugify(sp.species_name, 30)}",
                        "pdf_sha256": sha,
                        "pdf_file": pdf_name,
                        "doi": str(row.get("doi") or ""),
                        "true_year": text_res.true_year,
                        "article_language": text_res.article_language,
                        "order_original_folder": fallback_order,
                        "order_corrected": ord_final,
                        "species_name": sp.species_name,
                        "taxonomic_status": sp.taxonomic_status,
                        "specimen_provenance_text": sp.specimen_provenance_text,
                        "body_length_mm": sp.body_length_mm,
                        "geometric_cues_3d": ";".join(sp.geometric_cues_3d),
                        "cited_figure_numbers": ";".join(sp.cited_figure_numbers),
                        "diagnosis_habitus": sp.diagnosis_habitus,
                        "carapace_cephalon": sp.carapace_cephalon,
                        "thorax_pereon": sp.thorax_pereon,
                        "abdomen_pleon_telson": sp.abdomen_pleon_telson,
                        "notes_multimodal_or_editorial": sp.notes_multimodal_or_editorial,
                    })

                # 2) Visão (até MAX_PLATES páginas candidatas)
                scored = []
                for pno in range(len(doc)):
                    pg = doc[pno]
                    t = pg.get_text("text") or ""
                    if (len(pg.get_images(full=True)) == 0 and len(pg.get_drawings()) < 30):
                        continue
                    if re.search(r"\b(habitus|lateral|dorsal|carapace|holotype|paratype)\b", t, re.I):
                        scored.append((pno, t[:2200]))
                scored = scored[:MAX_PLATES]

                for pno, ptext in scored:
                    pg = doc[pno]
                    pix_det = pg.get_pixmap(dpi=DETECT_DPI)
                    img_det = Image.frombytes("RGB", [pix_det.width, pix_det.height], pix_det.samples)
                    prompt_vis = (
                        "TAREFA: Detecte EXCLUSIVAMENTE vistas completas e limpas de corpo inteiro (habitus completo, "
                        "da cabeça/rostro ao telson/urópodos) com rótulo 'lateral_body' ou 'dorsal_body'.\n"
                        "EXCLUIR SEMPRE (NÃO retornar caixa):\n"
                        "- barras de escala isoladas (mm, réguas, linhas com números);\n"
                        "- legendas, textos ou rótulos de figura (Fig., A, B, scale);\n"
                        "- peças bucais e apêndices dissecados/isolados (antenas, mandíbulas, pereópodos, pleópodos, urópodos);\n"
                        "- carapaças isoladas sem o resto do corpo;\n"
                        "- detalhes de tegumento ou micrografias SEM.\n"
                        "Se uma caixa do bicho encostar em um apêndice solto ao lado ou texto, aperte o box_2d para excluir o ruído "
                        "ou omita a caixa. Formato obrigatório de box_2d: [ymin, xmin, ymax, xmax] normalizado 0-1000.\n"
                        f"Texto da página:\n{ptext}"
                    )
                    try:
                        resp_vis = call_gemini_with_retry(
                            contents=[img_det, prompt_vis],
                            config={"response_mime_type": "application/json", "response_schema": PlateDetectionResult},
                        )
                    except GeminiEmptyResponseError:
                        print(f"  ⚠️ Página {pno + 1} de {pdf_name} ignorada: resposta vazia da API (detecção visual).")
                        continue
                    time.sleep(REQUEST_SLEEP_SEC)
                    raw_vis_json = getattr(resp_vis, "text", None) if resp_vis is not None else None
                    if raw_vis_json is None or not str(raw_vis_json).strip():
                        print(f"  ⚠️ Página {pno + 1} de {pdf_name} ignorada: resposta vazia da API (detecção visual).")
                        continue
                    det = PlateDetectionResult.model_validate_json(raw_vis_json)
                    if not det.page_has_whole_body_or_carapace_view or not det.boxes:
                        continue

                    pix_hi = pg.get_pixmap(dpi=CROP_DPI)
                    img_hi = Image.frombytes("RGB", [pix_hi.width, pix_hi.height], pix_hi.samples)
                    for b_idx, box in enumerate(det.boxes, 1):
                        if box.label not in ALLOWED_CROP_LABELS:
                            print(f"  ⏭️ Caixa ignorada (rótulo fora de lateral_body/dorsal_body): {box.label}")
                            continue
                        if box.is_sem_or_photo:
                            print(f"  ⏭️ Caixa ignorada (SEM/foto de tegumento): {box.species_name} ({box.label})")
                            continue

                        px1, py1, px2, py2 = compute_padded_crop_box(
                            box.box_2d, img_hi.width, img_hi.height, padding_ratio=CROP_PADDING_RATIO
                        )
                        if (px2 - px1) < 60 or (py2 - py1) < 40:
                            print(f"  ⏭️ Recorte descartado (TINY_CROP_AREA): {px2 - px1}x{py2 - py1}px")
                            continue

                        cropped = img_hi.crop((px1, py1, px2, py2))
                        is_bad, bad_reason = is_likely_scale_or_caption(cropped)
                        if is_bad:
                            print(f"  🚫 Recorte descartado pela trava pós-crop ({bad_reason}): p{pno + 1} {box.species_name} ({box.label})")
                            continue

                        fname = f"{sha[:8]}_p{pno+1:03d}_{slugify(box.species_name, 24)}_{box.label}_{slugify(box.panel_letter or f'b{b_idx}', 6)}.png"
                        local_png = f"work/imgs/{fname}"
                        cropped.save(local_png, format="PNG", optimize=True)
                        pdf_local_pngs.append(local_png)

                        ord_img = sp_order_map.get(box.species_name.lower(), fallback_order)
                        if ord_img not in order_folders:
                            ord_img = fallback_order
                        #upload_or_update(order_folders[ord_img], fname, local_png, "image/png")

                        pdf_img_records.append({
                            "image_file": fname,
                            "pdf_sha256": sha,
                            "order_corrected": ord_img,
                            "page_number": pno + 1,
                            "figure_number": det.figure_number,
                            "label": box.label,
                            "panel_letter": box.panel_letter,
                            "species_name": box.species_name,
                            "specimen_provenance": box.specimen_provenance,
                            "box_2d_raw": box.box_2d,
                            "confidence": box.confidence,
                        })

                ckpt["desc_records"].extend(pdf_desc_records)
                ckpt["img_records"].extend(pdf_img_records)
                ckpt["done_sha"].append(sha)
                completed_this_run += 1
                unsaved_completed += 1
                pdf_succeeded = True

                if unsaved_completed >= CHECKPOINT_SAVE_EVERY:
                    with open("work/checkpoint_vlm.json", "w", encoding="utf-8") as f:
                        json.dump(ckpt, f, ensure_ascii=False)
                    upload_or_update(vlm_id, "checkpoint_vlm.json", "work/checkpoint_vlm.json", "application/json")
                    print(f"  💾 Checkpoint incremental salvo no Drive ({completed_this_run} PDFs neste lote).")
                    unsaved_completed = 0

            except GeminiQuotaExhaustedError as e:
                print(f"  ⚠️ Cota atingida em {pdf_name}: {str(e)[:140]}")
                print("🛑 Cota diária atingida (429 RESOURCE_EXHAUSTED) — encerrando o lote de hoje de forma limpa sem perder o checkpoint!")
                break
            except Exception as e:
                print(f"  ⚠️ Parada/erro em {pdf_name}: {str(e)[:140]}")
            finally:
                if doc is not None:
                    doc.close()
                if os.path.exists(local_pdf):
                    os.remove(local_pdf)
                if not pdf_succeeded:
                    for png_path in pdf_local_pngs:
                        if os.path.exists(png_path):
                            os.remove(png_path)

        if unsaved_completed > 0:
            with open("work/checkpoint_vlm.json", "w", encoding="utf-8") as f:
                json.dump(ckpt, f, ensure_ascii=False)
            upload_or_update(vlm_id, "checkpoint_vlm.json", "work/checkpoint_vlm.json", "application/json")
            print(f"  💾 Checkpoint final do lote salvo no Drive (+{unsaved_completed} PDFs | total no lote: {completed_this_run}).")

    # Atualiza CSVs de saída no Drive
    desc_columns = [
        "species_id",
        "pdf_sha256",
        "pdf_file",
        "doi",
        "true_year",
        "article_language",
        "order_original_folder",
        "order_corrected",
        "species_name",
        "taxonomic_status",
        "specimen_provenance_text",
        "body_length_mm",
        "geometric_cues_3d",
        "cited_figure_numbers",
        "diagnosis_habitus",
        "carapace_cephalon",
        "thorax_pereon",
        "abdomen_pleon_telson",
        "notes_multimodal_or_editorial",
    ]
    if ckpt["desc_records"]:
        df_desc = pd.json_normalize(ckpt["desc_records"], sep="_")
        for col in df_desc.columns:
            df_desc[col] = df_desc[col].apply(
                lambda v: ";".join(str(x) for x in v) if isinstance(v, (list, tuple)) else v
            )
        ordered_cols = [c for c in desc_columns if c in df_desc.columns] + [
            c for c in df_desc.columns if c not in desc_columns
        ]
        df_desc = df_desc[ordered_cols]
    else:
        df_desc = pd.DataFrame(columns=desc_columns)
    df_desc.to_csv("work/peracarida_descricoes_vlm.csv", index=False, encoding="utf-8-sig")
    upload_or_update(vlm_desc_id, "peracarida_descricoes_vlm.csv", "work/peracarida_descricoes_vlm.csv", "text/csv")

    pd.DataFrame(ckpt["img_records"]).to_csv("work/peracarida_imagens_vlm.csv", index=False, encoding="utf-8-sig")
    upload_or_update(vlm_img_id, "peracarida_imagens_vlm.csv", "work/peracarida_imagens_vlm.csv", "text/csv")

    # Consolidação multimodal (CSV + JSONL 3D-ready)
    binding_csv_path = "work/peracarida_multimodal_binding_vlm.csv"
    binding_jsonl_path = "work/peracarida_vlm_3d_ready.jsonl"
    binding_records = consolidate_multimodal_outputs(
        ckpt["desc_records"],
        ckpt["img_records"],
        binding_csv_path,
        binding_jsonl_path,
    )
    if vlm_bind_id:
        upload_or_update(vlm_bind_id, "peracarida_multimodal_binding_vlm.csv", binding_csv_path, "text/csv")
        upload_or_update(vlm_bind_id, "peracarida_vlm_3d_ready.jsonl", binding_jsonl_path, "application/octet-stream")
    else:
        print("  ⚠️ Pasta '_dataset_vlm/binding' não encontrada no Drive; arquivos gerados apenas localmente em work/.")

    safe_cnt = sum(1 for r in binding_records if r["provenance_guard_status"] == "SAFE_SINGLE_TYPE")
    mix_cnt = len(binding_records) - safe_cnt
    print(
        f"✅ Fim do lote diário! Total acumulado: {len(ckpt['done_sha'])}/{len(df_index)} PDFs | "
        f"Pares multimodais: {len(binding_records)} (SAFE_SINGLE_TYPE={safe_cnt}, CHECK_SPECIMEN_MIX={mix_cnt})."
    )

if __name__ == "__main__":
    main()

