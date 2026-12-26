#!/usr/bin/env python3
"""Auditoria visual em 2 fases para recortes PNG existentes (Drive e/ou local).

Fase A (determinística, 0 chamadas Gemini):
  - ``NON_WHOLE_BODY_LABEL`` (nome do arquivo contém ``scale_bar``, ``carapace_lateral`` ou ``carapace_dorsal``)
  - ``TINY_CROP_AREA``
  - ``EXTREME_ASPECT_RATIO``
  - ``LOW_INK_EMPTY`` / ``HIGH_INK_SOLID``
  - ``LIKELY_SCALE_BAR``
  - ``LIKELY_CAPTION_STRIP``

Fase B (opcional ``--use-gemini``, super econômica):
  - Agrupa os PNGs que passaram na Fase A em **contact sheets 4x4 (16 imagens numeradas por folha)**.
  - Envia 1 chamada Gemini por folha classificando cada célula (1..16) em:
    - ``OK_LATERAL``
    - ``OK_DORSAL``
    - ``SCALE_OR_CAPTION``
    - ``CUT_OFF_BODY``
    - ``HAS_OTHER_PARTS_OR_APPENDAGES``

Saídas geradas em ``--output-dir`` (padrão: ``visual_gate_out/``):
  - ``visual_gate_report.csv`` (UTF-8-SIG)
  - ``quarantine_records.json`` (preserva itens anteriores e adiciona todos os reprovados, **sem apagar nada do Google Drive**)
  - ``contact_sheets/*.png`` (quando ``--save-sheets`` ou ``--use-gemini``)

Exemplos de uso:
    # Fase A gratuita (Drive -> CSV + quarentena)
    python -u visual_gate_crops.py

    # Fase A + Fase B (contact sheets 4x4 com Gemini)
    python -u visual_gate_crops.py --use-gemini --max-sheets 0
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import ssl
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple

from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

SHEET_COLS = 4
SHEET_ROWS = 4
CELLS_PER_SHEET = SHEET_COLS * SHEET_ROWS
CELL_SIZE = 320
CELL_PADDING = 10

_SKIP_DRIVE_FOLDERS = {"_staging", "validacao_golden_set"}
_NON_WHOLE_BODY_TOKENS = ("_scale_bar_", "_carapace_lateral_", "_carapace_dorsal_")

VerdictType = Literal[
    "OK_LATERAL",
    "OK_DORSAL",
    "SCALE_OR_CAPTION",
    "CUT_OFF_BODY",
    "HAS_OTHER_PARTS_OR_APPENDAGES",
]
_OK_VERDICTS = {"OK_LATERAL", "OK_DORSAL"}


class SheetCellVerdict(BaseModel):
    cell_index: int = Field(description="Número da célula na grade 4x4 (1 a 16).")
    verdict: VerdictType = Field(
        description=(
            "OK_LATERAL (corpo inteiro lateral limpo), OK_DORSAL (corpo inteiro dorsal limpo), "
            "SCALE_OR_CAPTION (barra de escala/legenda/texto), CUT_OFF_BODY (animal cortado), "
            "HAS_OTHER_PARTS_OR_APPENDAGES (contém apêndices soltos/outras partes/SEM)."
        )
    )
    reason: str = Field(default="", description="Motivo curto (máx. 12 palavras).")


class ContactSheetAuditResult(BaseModel):
    cells: List[SheetCellVerdict] = Field(default_factory=list)


# ==============================================================================
# FASE A — HEURÍSTICA DETERMINÍSTICA (0 CHAMADAS GEMINI)
# ==============================================================================
def analyze_crop_phase_a(img: Image.Image, filename: str, threshold: int = 200) -> Dict[str, Any]:
    """Classifica um recorte PNG com heurísticas determinísticas de geometria e tinta."""
    low_name = filename.lower()
    gray = img.convert("L")
    w, h = gray.size
    ar = round(w / float(h), 3) if h > 0 else 0.0
    total = w * h
    pixels = gray.getdata()
    dark = sum(1 for p in pixels if p < threshold)
    ink_pct = round((dark / float(total)) * 100.0, 2) if total > 0 else 0.0

    flags: List[str] = []
    if any(tok in low_name for tok in _NON_WHOLE_BODY_TOKENS):
        flags.append("NON_WHOLE_BODY_LABEL")
    if w < 60 or h < 40 or total < 4000:
        flags.append("TINY_CROP_AREA")
    if ar > 6.5 or ar < 0.15:
        flags.append("EXTREME_ASPECT_RATIO")
    if ink_pct < 0.5:
        flags.append("LOW_INK_EMPTY")
    elif ink_pct > 65.0:
        flags.append("HIGH_INK_SOLID")

    # Tira fina horizontal/vertical típica de escala ou legenda
    if (h < 110 and ar >= 3.2) or (w < 110 and ar <= 0.31):
        flags.append("LIKELY_SCALE_BAR" if ink_pct < 8.0 else "LIKELY_CAPTION_STRIP")
    elif ar >= 4.2 and h < 220 and 6.0 <= ink_pct <= 45.0:
        flags.append("LIKELY_CAPTION_STRIP")

    return {
        "width_px": w,
        "height_px": h,
        "aspect_ratio": ar,
        "ink_pct": ink_pct,
        "phase_a_flags": flags,
        "phase_a_pass": len(flags) == 0,
    }


# ==============================================================================
# FASE B — CONTACT SHEETS 4x4 + AUDITORIA VLM EM LOTE (SUPER ECONÔMICA)
# ==============================================================================
def build_contact_sheet(
    items: Sequence[Tuple[str, Image.Image]],
    cols: int = SHEET_COLS,
    rows: int = SHEET_ROWS,
    cell_size: int = CELL_SIZE,
    padding: int = CELL_PADDING,
) -> Image.Image:
    """Monta uma grade 4x4 numerada (1..16) com até 16 recortes PNG."""
    sheet_w = cols * cell_size + (cols + 1) * padding
    sheet_h = rows * cell_size + (rows + 1) * padding
    canvas = Image.new("RGB", (sheet_w, sheet_h), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)

    for idx, (_, img) in enumerate(items[: cols * rows]):
        r = idx // cols
        c = idx % cols
        x0 = padding + c * (cell_size + padding)
        y0 = padding + r * (cell_size + padding)
        x1 = x0 + cell_size
        y1 = y0 + cell_size

        draw.rectangle([x0, y0, x1, y1], fill=(255, 255, 255), outline=(140, 140, 140), width=2)

        thumb = img.convert("RGB")
        inner = cell_size - 28
        thumb.thumbnail((inner, inner), Image.Resampling.LANCZOS)
        tx = x0 + (cell_size - thumb.width) // 2
        ty = y0 + 22 + (inner - thumb.height) // 2
        canvas.paste(thumb, (tx, ty))

        # Selo numérico bem visível no canto superior esquerdo (1..16)
        badge_text = f"#{idx + 1}"
        draw.rectangle([x0 + 2, y0 + 2, x0 + 42, y0 + 22], fill=(20, 60, 180))
        draw.text((x0 + 8, y0 + 6), badge_text, fill=(255, 255, 255))

    return canvas


def audit_contact_sheet_gemini(
    sheet_img: Image.Image,
    num_cells: int,
    gemini_caller: Callable[..., Any],
    model: str = "gemini-3.1-flash-lite",
) -> Dict[int, SheetCellVerdict]:
    """Envia uma grade 4x4 ao Gemini e devolve o veredito por número da célula (1..num_cells)."""
    prompt = (
        f"Você é um auditor rigoroso de qualidade visual para um dataset taxonômico 3D de crustáceos Peracarida.\n"
        f"Esta imagem contém uma grade 4x4 numerada (#1 até #{num_cells}).\n"
        f"Classifique CADA célula de 1 a {num_cells} em EXATAMENTE uma categoria:\n"
        "- OK_LATERAL: corpo inteiro completo e limpo em vista lateral (da cabeça/rostro ao telson/urópodos).\n"
        "- OK_DORSAL: corpo inteiro completo e limpo em vista dorsal.\n"
        "- SCALE_OR_CAPTION: barra de escala (mm, régua), legenda, texto ou rótulo isolado.\n"
        "- CUT_OFF_BODY: animal cortado ao meio ou faltando cabeça/cauda pelas bordas.\n"
        "- HAS_OTHER_PARTS_OR_APPENDAGES: contém apêndices dissecados/isolados, peças bucais, carapaça solta, múltiplos bichos ou micrografia SEM.\n"
        "Seja rigoroso: na dúvida entre aprovar ou rejeitar, rejeite na categoria de erro mais adequada."
    )
    resp = gemini_caller(
        contents=[sheet_img, prompt],
        model=model,
        config={"response_mime_type": "application/json", "response_schema": ContactSheetAuditResult},
    )
    raw = getattr(resp, "text", None) if resp is not None else None
    if not raw or not str(raw).strip():
        return {}
    parsed = ContactSheetAuditResult.model_validate_json(raw)
    return {cell.cell_index: cell for cell in parsed.cells if 1 <= cell.cell_index <= num_cells}


class QuotaExhaustedError(Exception):
    """Sinaliza parada limpa ao atingir 429 RESOURCE_EXHAUSTED."""


def _build_gemini_caller(retry_delays: Tuple[int, ...] = (5, 10), sleep_sec: float = 4.0) -> Callable[..., Any]:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY não definida no ambiente.")
    from google import genai

    client = genai.Client(api_key=api_key)

    def _call(contents: Any, model: str = "gemini-3.1-flash-lite", config: Optional[Dict[str, Any]] = None) -> Any:
        kwargs: Dict[str, Any] = {"model": model, "contents": contents}
        if config is not None:
            kwargs["config"] = config
        for attempt in range(len(retry_delays) + 1):
            try:
                resp = client.models.generate_content(**kwargs)
                if sleep_sec > 0:
                    time.sleep(sleep_sec)
                raw = getattr(resp, "text", None) if resp is not None else None
                if raw is None or not str(raw).strip():
                    raise RuntimeError("resposta vazia da API Gemini")
                return resp
            except Exception as exc:
                msg = str(exc).upper()
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    raise QuotaExhaustedError(str(exc)) from exc
                if attempt < len(retry_delays):
                    wait = retry_delays[attempt]
                    print(f"  ⏳ Retry Gemini visual gate ({attempt + 1}/{len(retry_delays)}) em {wait}s...")
                    time.sleep(wait)
                    continue
                raise

    return _call


# ==============================================================================
# GOOGLE DRIVE (SOMENTE LEITURA — NUNCA APAGA NADA DO DRIVE)
# ==============================================================================
def _build_drive_client() -> Optional[Tuple[Any, str]]:
    sa_raw = os.environ.get("GDRIVE_SERVICE_ACCOUNT_JSON", "").strip()
    root_id = os.environ.get("GDRIVE_PERACARIDA_FOLDER_ID", "").strip()
    if not sa_raw or not root_id:
        return None
    from google.oauth2 import service_account
    from googleapiclient.discovery import build

    sa_info = json.loads(sa_raw)
    creds = service_account.Credentials.from_service_account_info(
        sa_info, scopes=["https://www.googleapis.com/auth/drive.readonly"]
    )
    return build("drive", "v3", credentials=creds, cache_discovery=False), root_id


def _drive_is_transient(exc: Exception) -> bool:
    if isinstance(exc, (ssl.SSLError, BrokenPipeError, ConnectionResetError, ConnectionError, TimeoutError, OSError)):
        return True
    msg = str(exc).upper()
    return any(t in msg for t in ("SSL", "UNEXPECTED_EOF", "BROKEN PIPE", "CONNECTION RESET", "TIMEOUT", "503", "502", "500"))


def _drive_exec(req: Any, retries: int = 3, backoff: int = 5) -> Any:
    for attempt in range(retries + 1):
        try:
            return req.execute(num_retries=retries)
        except Exception as exc:
            if not _drive_is_transient(exc) or attempt >= retries:
                raise
            time.sleep(backoff * (2 ** attempt))


def _drive_resolve_path(drive: Any, root_id: str, rel_folder: str) -> Optional[str]:
    curr = root_id
    for part in rel_folder.strip("/").split("/"):
        if not part:
            continue
        q = f"'{curr}' in parents and name='{part}' and mimeType='application/vnd.google-apps.folder' and trashed=false"
        files = _drive_exec(drive.files().list(q=q, fields="files(id, name)", pageSize=10)).get("files", [])
        if not files:
            return None
        curr = files[0]["id"]
    return curr


def _drive_list_pngs(drive: Any, folder_id: str, result: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    if result is None:
        result = {}
    token = None
    subfolders: List[str] = []
    while True:
        q = f"'{folder_id}' in parents and trashed=false"
        res = _drive_exec(
            drive.files().list(
                q=q,
                fields="nextPageToken, files(id, name, mimeType)",
                pageSize=1000,
                pageToken=token,
            )
        )
        for item in res.get("files", []):
            name = str(item.get("name") or "")
            fid = str(item.get("id") or "")
            mime = str(item.get("mimeType") or "")
            if not name or not fid:
                continue
            if mime == "application/vnd.google-apps.folder":
                if name not in _SKIP_DRIVE_FOLDERS:
                    subfolders.append(fid)
            elif name.lower().endswith(".png"):
                result.setdefault(name, fid)
        token = res.get("nextPageToken")
        if not token:
            break
    for sf in subfolders:
        _drive_list_pngs(drive, sf, result)
    return result


def _drive_download(drive: Any, file_id: str, dest: Path, retries: int = 3, backoff: int = 5) -> None:
    from googleapiclient.http import MediaIoBaseDownload

    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries + 1):
        try:
            req = drive.files().get_media(fileId=file_id)
            with io.FileIO(str(dest), "wb") as fh:
                dl = MediaIoBaseDownload(fh, req)
                done = False
                while not done:
                    _, done = dl.next_chunk(num_retries=retries)
            return
        except Exception as exc:
            if not _drive_is_transient(exc) or attempt >= retries:
                raise
            time.sleep(backoff * (2 ** attempt))


# ==============================================================================
# PERSISTÊNCIA DE QUARENTENA E RELATÓRIO
# ==============================================================================
def update_quarantine_file(quarantine_path: Path, rejected_rows: Sequence[Dict[str, Any]]) -> int:
    """Adiciona arquivos reprovados em ``quarantine_records.json`` sem perder registros anteriores."""
    existing: Dict[str, Any] = {"desc_records": [], "img_records": []}
    if quarantine_path.is_file():
        try:
            loaded = json.loads(quarantine_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing["desc_records"] = list(loaded.get("desc_records", []))
                existing["img_records"] = list(loaded.get("img_records", []))
        except Exception:
            pass

    seen_imgs: Set[str] = {
        str(r.get("image_file") or "").strip()
        for r in existing["img_records"]
        if isinstance(r, dict) and r.get("image_file")
    }
    added = 0
    for row in rejected_rows:
        fname = str(row.get("image_file") or "").strip()
        if not fname or fname in seen_imgs:
            continue
        existing["img_records"].append({
            "image_file": fname,
            "quarantine_source": "visual_gate_crops",
            "final_verdict": row.get("final_verdict", ""),
            "phase_a_flags": row.get("phase_a_flags", ""),
            "phase_b_reason": row.get("phase_b_reason", ""),
        })
        seen_imgs.add(fname)
        added += 1

    quarantine_path.parent.mkdir(parents=True, exist_ok=True)
    quarantine_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
    return added


def write_report_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    fieldnames = [
        "image_file",
        "source",
        "width_px",
        "height_px",
        "aspect_ratio",
        "ink_pct",
        "phase_a_pass",
        "phase_a_flags",
        "phase_b_verdict",
        "phase_b_reason",
        "final_status",
        "final_verdict",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Auditoria visual em 2 fases (heurística + contact sheets 4x4 Gemini) para recortes PNG."
    )
    parser.add_argument("--images-dir", type=Path, default=None, help="Pasta local opcional com recortes PNG.")
    parser.add_argument("--skip-drive", action="store_true", help="Não consulta o Google Drive (usa apenas --images-dir).")
    parser.add_argument("--output-dir", type=Path, default=Path("visual_gate_out"), help="Pasta de saída.")
    parser.add_argument("--quarantine-file", type=Path, default=None, help="Caminho de quarantine_records.json (padrão: <output-dir>/quarantine_records.json).")
    parser.add_argument("--use-gemini", action="store_true", help="Ativa Fase B com grades 4x4 (16 imagens por chamada).")
    parser.add_argument("--max-sheets", type=int, default=0, help="Limite de grades 4x4 na Fase B (0 = todas).")
    parser.add_argument("--save-sheets", action="store_true", help="Salva os PNGs das grades 4x4 em <output-dir>/contact_sheets/.")
    parser.add_argument("--gemini-model", default="gemini-3.1-flash-lite", help="Modelo Gemini para Fase B.")
    parser.add_argument("--limit", type=int, default=0, help="Limita total de PNGs auditados (0 = todos).")
    args = parser.parse_args(list(argv) if argv is not None else None)

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    quarantine_path = args.quarantine_file or (out_dir / "quarantine_records.json")
    sheets_dir = out_dir / "contact_sheets"

    # Coleta fontes locais + Google Drive (sem apagar nada do Drive)
    candidates: Dict[str, Tuple[str, Optional[Path], Optional[str]]] = {}
    if args.images_dir and args.images_dir.is_dir():
        for p in sorted(args.images_dir.rglob("*.png")):
            candidates.setdefault(p.name, ("local", p, None))

    drive = None
    if not args.skip_drive:
        built = _build_drive_client()
        if built is not None:
            drive, root_id = built
            img_fid = _drive_resolve_path(drive, root_id, "_dataset_vlm/imagens")
            if img_fid:
                drive_pngs = _drive_list_pngs(drive, img_fid)
                print(f"☁️  Google Drive: {len(drive_pngs)} PNG(s) encontrados em _dataset_vlm/imagens/.")
                for name, fid in sorted(drive_pngs.items()):
                    candidates.setdefault(name, ("drive", None, fid))

    items = sorted(candidates.items())
    if args.limit > 0:
        items = items[: args.limit]
    print(f"🔎 Visual Gate: auditando {len(items)} recorte(s) PNG...")

    report_rows: List[Dict[str, Any]] = []
    phase_b_candidates: List[Tuple[str, Dict[str, Any], Optional[Path], Optional[str]]] = []

    with tempfile.TemporaryDirectory(prefix="vgate_") as tmp:
        tmp_path = Path(tmp)
        for name, (src_type, local_path, drive_fid) in items:
            try:
                if local_path is not None:
                    img_path = local_path
                elif drive is not None and drive_fid is not None:
                    img_path = tmp_path / name
                    _drive_download(drive, drive_fid, img_path)
                else:
                    continue

                with Image.open(img_path) as im:
                    metrics = analyze_crop_phase_a(im, name)
            except Exception as exc:
                report_rows.append({
                    "image_file": name,
                    "source": src_type,
                    "width_px": "",
                    "height_px": "",
                    "aspect_ratio": "",
                    "ink_pct": "",
                    "phase_a_pass": False,
                    "phase_a_flags": f"READ_ERROR:{type(exc).__name__}",
                    "phase_b_verdict": "",
                    "phase_b_reason": "",
                    "final_status": "REJECT",
                    "final_verdict": "CORRUPTED_IMAGE",
                })
                continue

            row = {
                "image_file": name,
                "source": src_type,
                "width_px": metrics["width_px"],
                "height_px": metrics["height_px"],
                "aspect_ratio": metrics["aspect_ratio"],
                "ink_pct": metrics["ink_pct"],
                "phase_a_pass": metrics["phase_a_pass"],
                "phase_a_flags": ";".join(metrics["phase_a_flags"]),
                "phase_b_verdict": "",
                "phase_b_reason": "",
                "final_status": "PASS" if metrics["phase_a_pass"] else "REJECT",
                "final_verdict": "PHASE_A_PASS" if metrics["phase_a_pass"] else metrics["phase_a_flags"][0],
            }
            report_rows.append(row)
            if metrics["phase_a_pass"]:
                # Guarda caminho apenas se local; se do Drive, mantém fid para baixar no lote da folha
                keep_local = local_path if local_path is not None else None
                phase_b_candidates.append((name, row, keep_local, drive_fid))

        # Fase B — Grades 4x4 (16 imagens por folha)
        if args.use_gemini and phase_b_candidates:
            gemini_caller = _build_gemini_caller()
            total_sheets = (len(phase_b_candidates) + CELLS_PER_SHEET - 1) // CELLS_PER_SHEET
            if args.max_sheets > 0:
                total_sheets = min(total_sheets, args.max_sheets)
            print(f"🧠 Fase B (Gemini): {total_sheets} grade(s) 4x4 ({len(phase_b_candidates)} imagens aprovadas na Fase A).")

            for s_idx in range(total_sheets):
                batch = phase_b_candidates[s_idx * CELLS_PER_SHEET : (s_idx + 1) * CELLS_PER_SHEET]
                sheet_items: List[Tuple[str, Image.Image]] = []
                row_refs: List[Dict[str, Any]] = []
                for name, row, local_p, fid in batch:
                    if local_p is not None:
                        p = local_p
                    elif drive is not None and fid is not None:
                        p = tmp_path / name
                        if not p.is_file():
                            _drive_download(drive, fid, p)
                    else:
                        continue
                    with Image.open(p) as im:
                        sheet_items.append((name, im.copy()))
                        row_refs.append(row)

                if not sheet_items:
                    continue
                sheet_img = build_contact_sheet(sheet_items)
                if args.save_sheets:
                    sheets_dir.mkdir(parents=True, exist_ok=True)
                    sheet_img.save(sheets_dir / f"sheet_{s_idx + 1:03d}.png", format="PNG")

                try:
                    verdicts = audit_contact_sheet_gemini(
                        sheet_img, len(sheet_items), gemini_caller, model=args.gemini_model
                    )
                except QuotaExhaustedError:
                    print("🛑 Cota 429 RESOURCE_EXHAUSTED atingida — salvando progresso parcial da Fase B.")
                    break
                except Exception as exc:
                    print(f"  ⚠️ Falha na grade {s_idx + 1}/{total_sheets}: {str(exc)[:120]}")
                    continue

                for cell_idx, row in enumerate(row_refs, start=1):
                    v = verdicts.get(cell_idx)
                    if v is None:
                        continue
                    row["phase_b_verdict"] = v.verdict
                    row["phase_b_reason"] = v.reason
                    row["final_verdict"] = v.verdict
                    row["final_status"] = "PASS" if v.verdict in _OK_VERDICTS else "REJECT"

                print(f"  ✅ Grade {s_idx + 1}/{total_sheets} auditada ({len(sheet_items)} imagens).")

    report_csv = out_dir / "visual_gate_report.csv"
    write_report_csv(report_csv, report_rows)
    rejected = [r for r in report_rows if r["final_status"] == "REJECT"]
    added_q = update_quarantine_file(quarantine_path, rejected)

    status_counts = Counter(r["final_status"] for r in report_rows)
    verdict_counts = Counter(r["final_verdict"] for r in report_rows)
    print("=" * 68)
    print("RESUMO — VISUAL GATE DE RECORTES PNG")
    print("=" * 68)
    print(f"Total: {len(report_rows)} | PASS={status_counts['PASS']} | REJECT={status_counts['REJECT']}")
    print(f"Vereditos: {dict(verdict_counts)}")
    print(f"Novos em quarentena: {added_q} ({quarantine_path})")
    print(f"Relatório CSV: {report_csv}")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
