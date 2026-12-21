import os, json, time, io, re
import fitz  # PyMuPDF
import pandas as pd
from PIL import Image
from pydantic import BaseModel, Field
from typing import List, Optional, Literal
from google import genai
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload, MediaFileUpload

# ==============================================================================
# CONFIGURAÇÕES
# ==============================================================================
GEMINI_MODEL = "gemini-3.1-flash-lite"
MAX_PDFS_PER_DAY = 45
REQUEST_SLEEP_SEC = 5.5
DETECT_DPI = 140
CROP_DPI = 300
MAX_PLATES = 10

PERACARIDA_FOLDER_ID = os.environ["GDRIVE_PERACARIDA_FOLDER_ID"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
SA_INFO = json.loads(os.environ["GDRIVE_SERVICE_ACCOUNT_JSON"])

# Autenticação Drive + Gemini
creds = service_account.Credentials.from_service_account_info(
    SA_INFO, scopes=["https://www.googleapis.com/auth/drive"]
)
drive_service = build("drive", "v3", credentials=creds)
gemini_client = genai.Client(api_key=GEMINI_API_KEY)

# ==============================================================================
# FUNÇÕES AUXILIARES DE GOOGLE DRIVE
# ==============================================================================
def find_child(parent_id, name, is_folder=False):
    mime_filter = "and mimeType='application/vnd.google-apps.folder'" if is_folder else ""
    q = f"'{parent_id}' in parents and name='{name}' and trashed=false {mime_filter}"
    res = drive_service.files().list(q=q, fields="files(id, name)").execute()
    files = res.get("files", [])
    return files[0]["id"] if files else None

def download_file(file_id, dest_path):
    req = drive_service.files().get_media(fileId=file_id)
    with io.FileIO(dest_path, "wb") as fh:
        downloader = MediaIoBaseDownload(fh, req)
        done = False
        while not done:
            _, done = downloader.next_chunk()

def upload_or_update(parent_id, filename, local_path, mime_type="application/octet-stream"):
    existing_id = find_child(parent_id, filename)
    media = MediaFileUpload(local_path, mimetype=mime_type, resumable=True)
    if existing_id:
        drive_service.files().update(fileId=existing_id, media_body=media).execute()
        return existing_id
    meta = {"name": filename, "parents": [parent_id]}
    created = drive_service.files().create(body=meta, media_body=media, fields="id").execute()
    return created["id"]

def slugify(txt, max_len=35):
    return re.sub(r"[^A-Za-z0-9]+", "_", str(txt or "sp")).strip("_")[:max_len] or "sp"

# ==============================================================================
# SCHEMAS PYDANTIC (MESMO PADRÃO DO NOTEBOOK 08 v2)
# ==============================================================================
class BodyBox(BaseModel):
    label: Literal["lateral_body", "dorsal_body", "carapace_lateral", "carapace_dorsal", "scale_bar"]
    panel_letter: str = ""
    species_name: str = ""
    specimen_provenance: Literal["holotype", "paratype", "allotype", "lectotype", "neotype", "unspecified"] = "unspecified"
    is_sem_or_photo: bool = False
    box_2d: List[int]
    confidence: float = 0.9

class PlateDetectionResult(BaseModel):
    page_has_whole_body_or_carapace_view: bool
    figure_number: str = ""
    caption_verbatim: str = ""
    dorsal_scope: Literal["whole_body", "carapace_only", "not_present"] = "not_present"
    scale_bar_present: bool = False
    editorial_anomaly_note: str = ""
    boxes: List[BodyBox] = Field(default_factory=list)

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
    pending = df_index[~df_index["sha256"].astype(str).isin(done_set)].head(MAX_PDFS_PER_DAY)
    print(f"🚀 Lote diário: até {len(pending)} PDFs (concluídos antes: {len(done_set)}/{len(df_index)})")

    if pending.empty:
        print("🎉 Todos os PDFs já foram processados!")
        return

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
            resp_txt = gemini_client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt_txt,
                config={"response_mime_type": "application/json", "response_schema": ArticleExtractionResult},
            )
            time.sleep(REQUEST_SLEEP_SEC)
            text_res = ArticleExtractionResult.model_validate_json(resp_txt.text)

            sp_order_map = {}
            for sp in text_res.species:
                ord_final = sp.order_corrected if sp.order_corrected in order_folders else fallback_order
                sp_order_map[sp.species_name.lower()] = ord_final
                ckpt["desc_records"].append({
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
                    "Identifique apenas vistas externas macroscópicas (lateral_body, dorsal_body, carapace_lateral, carapace_dorsal, scale_bar). "
                    "Ignore apêndices dissecados. Formato obrigatório de box_2d: [ymin, xmin, ymax, xmax] normalizado 0-1000.\n"
                    f"Texto da página:\n{ptext}"
                )
                resp_vis = gemini_client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=[img_det, prompt_vis],
                    config={"response_mime_type": "application/json", "response_schema": PlateDetectionResult},
                )
                time.sleep(REQUEST_SLEEP_SEC)
                det = PlateDetectionResult.model_validate_json(resp_vis.text)
                if not det.page_has_whole_body_or_carapace_view or not det.boxes:
                    continue

                pix_hi = pg.get_pixmap(dpi=CROP_DPI)
                img_hi = Image.frombytes("RGB", [pix_hi.width, pix_hi.height], pix_hi.samples)
                for b_idx, box in enumerate(det.boxes, 1):
                    y1, x1, y2, x2 = [float(v) / 1000.0 for v in box.box_2d]
                    px1, py1 = max(0, int(x1 * img_hi.width)), max(0, int(y1 * img_hi.height))
                    px2, py2 = min(img_hi.width, int(x2 * img_hi.width)), min(img_hi.height, int(y2 * img_hi.height))
                    if (px2 - px1) < 40 or (py2 - py1) < 25:
                        continue
                    fname = f"{sha[:8]}_p{pno+1:03d}_{slugify(box.species_name, 24)}_{box.label}_{slugify(box.panel_letter or f'b{b_idx}', 6)}.png"
                    local_png = f"work/imgs/{fname}"
                    img_hi.crop((px1, py1, px2, py2)).save(local_png, format="PNG", optimize=True)

                    ord_img = sp_order_map.get(box.species_name.lower(), fallback_order)
                    if ord_img not in order_folders:
                        ord_img = fallback_order
                    #upload_or_update(order_folders[ord_img], fname, local_png, "image/png")

                    ckpt["img_records"].append({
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

            doc.close()
            ckpt["done_sha"].append(sha)
            with open("work/checkpoint_vlm.json", "w", encoding="utf-8") as f:
                json.dump(ckpt, f, ensure_ascii=False)
            upload_or_update(vlm_id, "checkpoint_vlm.json", "work/checkpoint_vlm.json", "application/json")
            os.remove(local_pdf)

        except Exception as e:
            msg = str(e)
            print(f"  ⚠️ Parada/erro em {pdf_name}: {msg[:140]}")
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                print("🛑 Cota diária atingida — encerrando o lote de hoje de forma limpa!")
                break

    # Atualiza CSVs de saída no Drive
    pd.DataFrame(ckpt["desc_records"]).to_csv("work/peracarida_descricoes_vlm.csv", index=False, encoding="utf-8-sig")
    upload_or_update(vlm_desc_id, "peracarida_descricoes_vlm.csv", "work/peracarida_descricoes_vlm.csv", "text/csv")

    pd.DataFrame(ckpt["img_records"]).to_csv("work/peracarida_imagens_vlm.csv", index=False, encoding="utf-8-sig")
    upload_or_update(vlm_img_id, "peracarida_imagens_vlm.csv", "work/peracarida_imagens_vlm.csv", "text/csv")
    print(f"✅ Fim do lote diário! Total acumulado: {len(ckpt['done_sha'])}/{len(df_index)} PDFs.")

if __name__ == "__main__":
    main()
