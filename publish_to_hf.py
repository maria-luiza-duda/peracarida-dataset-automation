#!/usr/bin/env python3
"""Publica e sincroniza incrementalmente o dataset Peracarida (Local + Drive -> Hugging Face).

Envia para ``malududafran/peracarida-multimodal`` (``repo_type="dataset"``):
1. Metadados e descrições limpos (locais e/ou baixados do Google Drive quando
   ausentes localmente):
   - ``master_index.csv``
   - ``peracarida_descricoes_vlm.csv`` / ``peracarida_descricoes_vlm.jsonl``
   - ``peracarida_imagens_vlm.csv``
   - ``peracarida_multimodal_binding_vlm.csv``
   - ``peracarida_vlm_3d_ready.jsonl``
   - ``checkpoint_vlm_remediated.json``
   - ``quarantine_records.json``
   - ``remediation_actions.csv``
   - ``remediation_summary.md``
   - ``data_quality_contract.json``
2. Recortes ``.png`` de forma incremental:
   - Lista ``images/*.png`` já existentes no repositório do Hugging Face.
   - Reúne ``.png`` locais (``work/imgs/``) e do Google Drive
     (``_dataset_vlm/imagens/**``, ignorando ``_staging``).
   - Baixa do Drive e envia **apenas os ``.png`` faltantes**.
   - Respeita o limite ``HF_SYNC_LIMIT`` (padrão: ``300`` PNGs por execução;
     ``0`` = sem limite, envia todos os faltantes).
3. ``README.md`` (Dataset Card com YAML frontmatter do Hugging Face) resumindo o
   snapshot atual (PDFs concluídos de 523, descrições e recortes ativos).

**Regra estrita de direitos autorais:** arquivos ``.pdf`` (os 523 artigos originais)
e credenciais **nunca** são enviados.

Exemplos de uso:
    # Simulação local (sem precisar de HF_TOKEN)
    python publish_to_hf.py --dry-run

    # Sincronizar tudo do Drive -> HF de uma vez
    HF_SYNC_LIMIT=0 python -u publish_to_hf.py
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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

DEFAULT_REPO_ID = "malududafran/peracarida-multimodal"
DEFAULT_TOTAL_PDFS = 523
DEFAULT_SYNC_LIMIT = 300
UPLOAD_CHUNK_SIZE = 100

METADATA_FILENAMES: Tuple[str, ...] = (
    "master_index.csv",
    "peracarida_descricoes_vlm.csv",
    "peracarida_descricoes_vlm.jsonl",
    "peracarida_imagens_vlm.csv",
    "peracarida_multimodal_binding_vlm.csv",
    "peracarida_vlm_3d_ready.jsonl",
    "checkpoint_vlm_remediated.json",
    "quarantine_records.json",
    "visual_gate_report.csv",
    "remediation_actions.csv",
    "remediation_summary.md",
    "data_quality_contract.json",
)

# Pastas no Google Drive dentro de _dataset_vlm/ para buscar metadados
_DRIVE_METADATA_LOCATIONS: Tuple[Tuple[str, str], ...] = (
    ("_pipeline", "master_index.csv"),
    ("_dataset_vlm", "checkpoint_vlm.json"),
    ("_dataset_vlm/descricoes", "peracarida_descricoes_vlm.csv"),
    ("_dataset_vlm/descricoes", "peracarida_descricoes_vlm.jsonl"),
    ("_dataset_vlm/imagens", "peracarida_imagens_vlm.csv"),
    ("_dataset_vlm/binding", "peracarida_multimodal_binding_vlm.csv"),
    ("_dataset_vlm/binding", "peracarida_vlm_3d_ready.jsonl"),
)

_SKIP_DRIVE_FOLDERS = {"_staging", "validacao_golden_set"}
_FORBIDDEN_EXTENSIONS = {".pdf", ".pem", ".key"}
_FORBIDDEN_SUBSTRINGS = ("service_account", "credentials", "token.json")


def _is_safe_to_upload(path: Path) -> bool:
    """Bloqueia explicitamente PDFs originais e arquivos sensíveis."""
    low_name = path.name.lower()
    if low_name == ".env" or low_name.startswith(".env."):
        return False
    if path.suffix.lower() in _FORBIDDEN_EXTENSIONS:
        return False
    if any(tok in low_name for tok in _FORBIDDEN_SUBSTRINGS):
        return False
    return True


def _parse_sync_limit(cli_limit: Optional[int]) -> int:
    if cli_limit is not None:
        return max(0, int(cli_limit))
    raw = os.environ.get("HF_SYNC_LIMIT", "").strip()
    if not raw:
        return DEFAULT_SYNC_LIMIT
    try:
        return max(0, int(raw))
    except ValueError:
        return DEFAULT_SYNC_LIMIT


def _locate_metadata_files(search_dirs: Sequence[Path]) -> List[Tuple[Path, str]]:
    """Localiza arquivos de metadados permitidos sem duplicatas (caminho, nome)."""
    found: List[Tuple[Path, str]] = []
    seen_names: Set[str] = set()
    for filename in METADATA_FILENAMES:
        for base in search_dirs:
            candidate = base / filename
            if candidate.is_file() and _is_safe_to_upload(candidate) and filename not in seen_names:
                found.append((candidate, filename))
                seen_names.add(filename)
                break
    return found


def _collect_local_pngs(images_dir: Path) -> Dict[str, Path]:
    """Mapeia ``nome.png -> Path`` para recortes PNG locais."""
    if not images_dir.is_dir():
        return {}
    result: Dict[str, Path] = {}
    for p in sorted(images_dir.rglob("*.png")):
        if p.is_file() and _is_safe_to_upload(p):
            result.setdefault(p.name, p)
    return result


# ==============================================================================
# INTEGRAÇÃO GOOGLE DRIVE (LISTAGEM E DOWNLOAD INCREMENTAL COM RETRY)
# ==============================================================================
def _build_drive_client() -> Optional[Tuple[Any, str]]:
    """Inicializa cliente Drive se as credenciais estiverem presentes no ambiente."""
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
    service = build("drive", "v3", credentials=creds, cache_discovery=False)
    return service, root_id


def _drive_is_transient_error(exc: Exception) -> bool:
    if isinstance(exc, (ssl.SSLError, BrokenPipeError, ConnectionResetError, ConnectionError, TimeoutError, OSError)):
        return True
    msg = str(exc).upper()
    return any(
        tok in msg
        for tok in ("SSL", "UNEXPECTED_EOF", "BROKEN PIPE", "CONNECTION RESET", "TIMED OUT", "TIMEOUT", "503", "502", "500")
    )


def _drive_execute(request: Any, retries: int = 3, backoff: int = 5) -> Any:
    for attempt in range(retries + 1):
        try:
            return request.execute(num_retries=retries)
        except Exception as exc:
            if not _drive_is_transient_error(exc) or attempt >= retries:
                raise
            wait_sec = backoff * (2 ** attempt)
            print(f"  ⏳ Retry Drive ({type(exc).__name__}) tentativa {attempt + 1}/{retries} em {wait_sec}s...")
            time.sleep(wait_sec)


def _drive_find_child(drive: Any, parent_id: str, name: str, is_folder: bool = False) -> Optional[str]:
    mime_filter = "and mimeType='application/vnd.google-apps.folder'" if is_folder else ""
    q = f"'{parent_id}' in parents and name='{name}' and trashed=false {mime_filter}"
    res = _drive_execute(drive.files().list(q=q, fields="files(id, name)", pageSize=10))
    files = res.get("files", [])
    return files[0]["id"] if files else None


def _drive_resolve_path(drive: Any, root_id: str, rel_folder: str) -> Optional[str]:
    current_id = root_id
    for part in rel_folder.strip("/").split("/"):
        if not part:
            continue
        nxt = _drive_find_child(drive, current_id, part, is_folder=True)
        if not nxt:
            return None
        current_id = nxt
    return current_id


def _drive_download_file(drive: Any, file_id: str, dest_path: Path, retries: int = 3, backoff: int = 5) -> None:
    from googleapiclient.http import MediaIoBaseDownload

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries + 1):
        try:
            req = drive.files().get_media(fileId=file_id)
            with io.FileIO(str(dest_path), "wb") as fh:
                downloader = MediaIoBaseDownload(fh, req)
                done = False
                while not done:
                    _, done = downloader.next_chunk(num_retries=retries)
            return
        except Exception as exc:
            if not _drive_is_transient_error(exc) or attempt >= retries:
                raise
            wait_sec = backoff * (2 ** attempt)
            print(f"  ⏳ Retry download Drive ({dest_path.name}) tentativa {attempt + 1}/{retries} em {wait_sec}s...")
            time.sleep(wait_sec)


def _drive_list_pngs_recursive(drive: Any, folder_id: str, result: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Lista recursivamente ``nome.png -> file_id`` em ``_dataset_vlm/imagens``."""
    if result is None:
        result = {}

    page_token: Optional[str] = None
    subfolders: List[Tuple[str, str]] = []
    while True:
        q = f"'{folder_id}' in parents and trashed=false"
        res = _drive_execute(
            drive.files().list(
                q=q,
                fields="nextPageToken, files(id, name, mimeType)",
                pageSize=1000,
                pageToken=page_token,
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
                    subfolders.append((name, fid))
            elif name.lower().endswith(".png") and _is_safe_to_upload(Path(name)):
                result.setdefault(name, fid)
        page_token = res.get("nextPageToken")
        if not page_token:
            break

    for _, sub_id in subfolders:
        _drive_list_pngs_recursive(drive, sub_id, result)
    return result


def _download_missing_metadata_from_drive(drive: Any, root_id: str, work_dir: Path) -> int:
    """Baixa do Drive metadados ainda não presentes localmente em ``work_dir``."""
    work_dir.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    folder_cache: Dict[str, Optional[str]] = {}
    for rel_folder, filename in _DRIVE_METADATA_LOCATIONS:
        local_dest = work_dir / filename
        if local_dest.is_file():
            continue
        if rel_folder not in folder_cache:
            folder_cache[rel_folder] = _drive_resolve_path(drive, root_id, rel_folder)
        fid_folder = folder_cache[rel_folder]
        if not fid_folder:
            continue
        file_id = _drive_find_child(drive, fid_folder, filename, is_folder=False)
        if not file_id:
            continue
        _drive_download_file(drive, file_id, local_dest)
        downloaded += 1
        print(f"  ⬇️ Baixado metadado do Drive: {filename}")
    return downloaded


# ==============================================================================
# SNAPSHOT E DATASET CARD (README.md)
# ==============================================================================
def _count_csv_rows(csv_path: Optional[Path]) -> int:
    if csv_path is None or not csv_path.is_file():
        return 0
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = sum(1 for _ in csv.reader(fh))
    return max(0, rows - 1)


def _compute_snapshot_stats(
    search_dirs: Sequence[Path],
    local_png_count: int,
    drive_png_count: int,
    remote_png_count: int,
) -> Dict[str, object]:
    total_pdfs = DEFAULT_TOTAL_PDFS
    done_pdfs = 0
    desc_count = 0
    img_count = 0

    meta_map = {name: path for path, name in _locate_metadata_files(search_dirs)}
    idx_path = meta_map.get("master_index.csv")
    if idx_path is not None:
        idx_rows = _count_csv_rows(idx_path)
        if idx_rows > 0:
            total_pdfs = idx_rows

    ckpt_candidates = [meta_map.get("checkpoint_vlm_remediated.json")]
    for base in search_dirs:
        ckpt_candidates.append(base / "checkpoint_vlm.json")

    for ckpt_path in ckpt_candidates:
        if ckpt_path is not None and ckpt_path.is_file():
            try:
                data = json.loads(ckpt_path.read_text(encoding="utf-8"))
                done_pdfs = len({str(s) for s in data.get("done_sha", [])})
                desc_count = len(data.get("desc_records", []))
                img_count = len(data.get("img_records", []))
                break
            except Exception:
                continue

    if desc_count == 0 and "peracarida_descricoes_vlm.csv" in meta_map:
        desc_count = _count_csv_rows(meta_map["peracarida_descricoes_vlm.csv"])
    if img_count == 0 and "peracarida_imagens_vlm.csv" in meta_map:
        img_count = _count_csv_rows(meta_map["peracarida_imagens_vlm.csv"])

    pct = (done_pdfs / total_pdfs * 100.0) if total_pdfs > 0 else 0.0
    return {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "done_pdfs": done_pdfs,
        "total_pdfs": total_pdfs,
        "completion_pct": round(pct, 1),
        "desc_count": desc_count,
        "img_count": img_count,
        "local_png_count": local_png_count,
        "drive_png_count": drive_png_count,
        "remote_png_count": remote_png_count,
    }


def render_hf_dataset_card(
    repo_id: str,
    stats: Dict[str, object],
    uploaded_metadata: Sequence[str],
) -> str:
    files_list = "\n".join(f"- `{name}`" for name in uploaded_metadata) or "- *(nenhum arquivo listado)*"
    return f"""---
license: cc-by-4.0
pretty_name: Peracarida Multimodal Taxonomic Dataset
language:
  - en
  - pt
  - fr
  - de
  - es
tags:
  - taxonomy
  - biodiversity
  - peracarida
  - crustaceans
  - multimodal
  - vlm
  - 3d-reconstruction
---

# Peracarida Multimodal Taxonomic Dataset

Dataset multimodal extraído automaticamente da literatura taxonômica científica nas 5 ordens de crustáceos Peracarida (*Amphipoda*, *Cumacea*, *Isopoda*, *Mysida*, *Tanaidacea*).

> **Aviso de direitos autorais:** os 523 artigos PDF originais **NÃO** são redistribuídos neste repositório. Apenas metadados, DOIs (`master_index.csv`), descrições estruturadas, coordenadas `box_2d_raw` e recortes `.png` do fluxo incremental são publicados aqui.

## Snapshot Atual

- **Última atualização:** `{stats['updated_utc']}`
- **Repositório:** `{repo_id}`
- **PDFs concluídos:** **{stats['done_pdfs']} / {stats['total_pdfs']}** ({stats['completion_pct']:.1f}%)
- **Registros de descrições taxonômicas:** **{stats['desc_count']}**
- **Registros de recortes ativos (metadados):** **{stats['img_count']}**
- **Recortes `.png` no Hugging Face (`images/`):** **{stats['remote_png_count']}** *(Drive indexado: {stats['drive_png_count']} | lote local: {stats['local_png_count']})*

## Arquivos de Metadados Publicados

{files_list}

## Esquema Principal

- **Descrições (`peracarida_descricoes_vlm.csv` / `.jsonl`):** 4 blocos macroscópicos (`diagnosis_habitus`, `carapace_cephalon`, `thorax_pereon`, `abdomen_pleon_telson`), `body_length_mm`, `specimen_provenance_text`, `cited_figure_numbers` e `geometric_cues_3d`.
- **Recortes (`peracarida_imagens_vlm.csv` + `images/*.png`):** vistas `lateral_body`, `dorsal_body`, `carapace_lateral`, `carapace_dorsal` e `scale_bar`, com `box_2d_raw` normalizado em `[0, 1000]`.
- **Binding multimodal (`peracarida_multimodal_binding_vlm.csv` / `peracarida_vlm_3d_ready.jsonl`):** cruza texto e imagem por `pdf_sha256` e `species_name` com trava de proveniência (`SAFE_SINGLE_TYPE` vs. `CHECK_SPECIMEN_MIX`).

## Licenciamento

- **Código do pipeline:** MIT License ([maria-luiza-duda/peracarida-dataset-automation](https://github.com/maria-luiza-duda/peracarida-dataset-automation)).
- **Metadados e JSONL:** CC BY 4.0.
- **PDFs originais:** mantidos apenas como referência via DOI em `master_index.csv` (nunca redistribuídos).
"""


def _resolve_repo_id(explicit_repo_id: Optional[str]) -> str:
    if explicit_repo_id and explicit_repo_id.strip():
        return explicit_repo_id.strip()
    env_repo = os.environ.get("HF_REPO_ID", "").strip()
    if env_repo:
        return env_repo
    return DEFAULT_REPO_ID


def _load_blocked_png_names(search_dirs: Sequence[Path]) -> Set[str]:
    """Lê quarantine_records.json e visual_gate_report.csv e retorna PNGs bloqueados."""
    blocked: Set[str] = set()
    for base in search_dirs:
        q_path = base / "quarantine_records.json"
        if q_path.is_file():
            try:
                data = json.loads(q_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    for rec in data.get("img_records", []):
                        if isinstance(rec, dict) and rec.get("image_file"):
                            blocked.add(Path(str(rec["image_file"]).strip()).name)
            except Exception as exc:
                print(f"  ⚠️ Falha ao ler {q_path}: {str(exc)[:100]}")

        vg_path = base / "visual_gate_report.csv"
        if vg_path.is_file():
            try:
                with vg_path.open("r", encoding="utf-8-sig", newline="") as fh:
                    for row in csv.DictReader(fh):
                        status = str(row.get("final_status") or "").strip().upper()
                        fname = str(row.get("image_file") or "").strip()
                        if status == "REJECT" and fname:
                            blocked.add(Path(fname).name)
            except Exception as exc:
                print(f"  ⚠️ Falha ao ler {vg_path}: {str(exc)[:100]}")
    return blocked


def _load_rescued_png_names(
    explicit_path: Optional[Path],
    search_dirs: Sequence[Path],
) -> Set[str]:
    """Lê ``rescue_list.json`` (opcional) e retorna os ``rescued_filenames``."""
    candidates: List[Path] = []
    if explicit_path is not None:
        candidates.append(explicit_path)
    else:
        for base in search_dirs:
            candidates.append(base / "rescue_list.json")

    rescued: Set[str] = set()
    for cand in candidates:
        if not cand.is_file():
            if explicit_path is not None:
                print(f"  ⚠️ rescue_list.json especificado não encontrado: {cand}")
            continue
        try:
            data = json.loads(cand.read_text(encoding="utf-8"))
            names = data.get("rescued_filenames", []) if isinstance(data, dict) else []
            if isinstance(names, list):
                for entry in names:
                    fname = Path(str(entry).strip()).name
                    if fname:
                        rescued.add(fname)
            print(f"🛟 Carregado {cand}: {len(rescued)} filename(s) na lista de resgate.")
            if explicit_path is not None:
                break
        except Exception as exc:
            print(f"  ⚠️ Falha ao ler {cand}: {str(exc)[:100]}")
    return rescued


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sincroniza incrementalmente metadados e recortes PNG (Local + Google Drive) com o Hugging Face Datasets."
    )
    parser.add_argument("--repo-id", default=None, help=f"Repositório destino (padrão: {DEFAULT_REPO_ID}).")
    parser.add_argument("--work-dir", type=Path, default=Path("work"), help="Pasta de trabalho do lote (padrão: work/).")
    parser.add_argument("--images-dir", type=Path, default=Path("work/imgs"), help="Pasta com recortes PNG locais (padrão: work/imgs/).")
    parser.add_argument("--remediated-dir", type=Path, default=Path("remediated_out"), help="Pasta com saídas de remediação.")
    parser.add_argument("--visual-gate-dir", type=Path, default=Path("visual_gate_out"), help="Pasta com visual_gate_report.csv e quarantine_records.json.")
    parser.add_argument("--rescue-list", type=Path, default=None, help="Caminho opcional para rescue_list.json (padrão: busca na raiz ou em visual_gate_out/).")
    parser.add_argument("--repo-root", type=Path, default=Path("."), help="Raiz do repositório.")
    parser.add_argument("--sync-limit", type=int, default=None, help="Limite de PNGs enviados por rodada (0 = sem limite; padrão env HF_SYNC_LIMIT ou 300).")
    parser.add_argument("--prune-remote", action="store_true", help="Remove do HF imagens em images/ que estejam em quarentena ou reprovadas no visual_gate_report.csv.")
    parser.add_argument("--skip-drive", action="store_true", help="Não consulta o Google Drive (usa apenas arquivos locais).")
    parser.add_argument("--dry-run", action="store_true", help="Simula a sincronização sem enviar nada ao Hugging Face.")
    parser.add_argument("--private", action="store_true", help="Cria o dataset como privado (padrão: público).")
    return parser


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = _build_arg_parser().parse_args(list(argv) if argv is not None else None)
    repo_id = _resolve_repo_id(args.repo_id)
    sync_limit = _parse_sync_limit(args.sync_limit)
    prune_remote = bool(args.prune_remote or os.environ.get("HF_PRUNE_REMOTE", "").strip().lower() in {"1", "true", "yes"})
    search_dirs = [args.repo_root, args.visual_gate_dir, args.work_dir, args.remediated_dir]

    blocked_pngs = _load_blocked_png_names(search_dirs)
    rescued_pngs = _load_rescued_png_names(args.rescue_list, search_dirs)
    effectively_rescued = blocked_pngs & rescued_pngs
    if effectively_rescued:
        blocked_pngs -= effectively_rescued
        print(
            f"🛟 Imagens resgatadas via rescue_list.json: {len(effectively_rescued)} "
            "(não serão ignoradas nem podadas do Hugging Face)."
        )
    elif rescued_pngs:
        print(f"🛟 rescue_list.json lido ({len(rescued_pngs)} nomes), mas nenhum constava na quarentena atual.")
    if blocked_pngs:
        print(f"🚫 Imagens bloqueadas por quarentena / visual_gate: {len(blocked_pngs)}")

    # 1. Conecta ao Google Drive (quando credenciais estiverem disponíveis)
    drive = None
    root_id = ""
    drive_pngs: Dict[str, str] = {}
    if not args.skip_drive:
        try:
            built = _build_drive_client()
            if built is not None:
                drive, root_id = built
                if not args.dry_run:
                    _download_missing_metadata_from_drive(drive, root_id, args.work_dir)
                img_folder_id = _drive_resolve_path(drive, root_id, "_dataset_vlm/imagens")
                if img_folder_id:
                    drive_pngs = _drive_list_pngs_recursive(drive, img_folder_id)
                    print(f"☁️  Google Drive: {len(drive_pngs)} recortes PNG encontrados em _dataset_vlm/imagens/")
                else:
                    print("  ⚠️ Pasta _dataset_vlm/imagens não encontrada no Google Drive.")
            else:
                print("ℹ️ Credenciais do Google Drive não definidas — usando apenas arquivos locais.")
        except Exception as exc:
            print(f"  ⚠️ Falha ao acessar Google Drive (continuando com arquivos locais): {str(exc)[:140]}")

    metadata_files = _locate_metadata_files(search_dirs)
    local_pngs = _collect_local_pngs(args.images_dir)

    print(f"📦 Metadados localizados (sem PDFs): {len(metadata_files)} arquivos")
    for _, remote_name in metadata_files:
        print(f"  - {remote_name}")
    print(f"🖼️  Recortes PNG locais: {len(local_pngs)} | Drive: {len(drive_pngs)} | HF_SYNC_LIMIT={sync_limit} | prune_remote={prune_remote}")

    if args.dry_run:
        all_candidates = (set(local_pngs.keys()) | set(drive_pngs.keys())) - blocked_pngs
        stats = _compute_snapshot_stats(
            search_dirs,
            local_png_count=len(local_pngs),
            drive_png_count=len(drive_pngs),
            remote_png_count=len(all_candidates),
        )
        card = render_hf_dataset_card(repo_id, stats, [n for _, n in metadata_files])
        print(f"\n[DRY-RUN] Destino: {repo_id} (repo_type='dataset', private={args.private})")
        print(
            f"[DRY-RUN] Snapshot: {stats['done_pdfs']}/{stats['total_pdfs']} PDFs "
            f"({stats['completion_pct']:.1f}%) | {stats['desc_count']} descrições | "
            f"{stats['img_count']} registros de imagem | {len(all_candidates)} PNGs limpos"
        )
        print(f"[DRY-RUN] README.md gerado ({len(card)} chars). Nenhum upload realizado.")
        return 0

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        print("ℹ️ HF_TOKEN não definido — pulando publicação no Hugging Face sem falhar o lote.")
        return 0

    try:
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
    except ImportError as exc:
        raise RuntimeError(
            "Biblioteca 'huggingface_hub' não instalada. Execute: pip install huggingface_hub"
        ) from exc

    api = HfApi(token=hf_token)
    print(f"🚀 Sincronizando com Hugging Face Dataset: {repo_id} (private={args.private})")
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=args.private, exist_ok=True)

    existing_files: Set[str] = set(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
    existing_png_names = {
        Path(f).name for f in existing_files if f.startswith("images/") and f.lower().endswith(".png")
    }
    print(f"🌐 Já presentes no Hugging Face (images/): {len(existing_png_names)} PNG(s).")

    # 2. Remove do Hugging Face imagens já publicadas que estão bloqueadas/em quarentena
    deleted_png_count = 0
    if prune_remote and blocked_pngs:
        to_delete = sorted(existing_png_names & blocked_pngs)
        if to_delete:
            print(f"🧹 Removendo {len(to_delete)} PNG(s) reprovado(s)/em quarentena do Hugging Face...")
            del_total_parts = (len(to_delete) + UPLOAD_CHUNK_SIZE - 1) // UPLOAD_CHUNK_SIZE
            for part_idx in range(del_total_parts):
                chunk = to_delete[part_idx * UPLOAD_CHUNK_SIZE : (part_idx + 1) * UPLOAD_CHUNK_SIZE]
                del_ops = [CommitOperationDelete(path_in_repo=f"images/{name}") for name in chunk]
                api.create_commit(
                    repo_id=repo_id,
                    repo_type="dataset",
                    operations=del_ops,
                    commit_message=f"Prune quarantined/rejected PNGs [part {part_idx + 1}/{del_total_parts}] (-{len(del_ops)} PNGs)",
                )
                deleted_png_count += len(del_ops)
                print(f"  🗑️  Prune commit {part_idx + 1}/{del_total_parts} concluído (-{len(del_ops)} PNGs).")
            existing_png_names -= set(to_delete)
        else:
            print("🧹 Nenhum PNG bloqueado encontrado no remoto para remover.")

    # 3. Monta fila incremental de PNGs limpos faltantes (prioriza locais, depois Drive)
    # Trava estrita anti-sobrescrita: nunca reenvia nem sobrescreve arquivos já em images/ no HF.
    missing_queue: List[Tuple[str, Optional[Path], Optional[str]]] = []
    seen_queued: Set[str] = set()
    skipped_blocked = 0
    skipped_existing = 0

    for name in sorted(local_pngs.keys()):
        if name in blocked_pngs:
            skipped_blocked += 1
            continue
        if name in existing_png_names:
            skipped_existing += 1
            continue
        if name not in seen_queued:
            missing_queue.append((name, local_pngs[name], None))
            seen_queued.add(name)

    for name in sorted(drive_pngs.keys()):
        if name in blocked_pngs:
            skipped_blocked += 1
            continue
        if name in existing_png_names:
            skipped_existing += 1
            continue
        if name not in seen_queued:
            missing_queue.append((name, None, drive_pngs[name]))
            seen_queued.add(name)

    if skipped_blocked:
        print(f"🚫 {skipped_blocked} recorte(s) local/Drive ignorado(s) por estarem em quarentena/visual_gate.")
    if skipped_existing:
        print(f"🔒 Trava anti-sobrescrita: {skipped_existing} PNG(s) já presentes em images/ no HF preservados (0 sobrescritas).")

    total_missing = len(missing_queue)
    if sync_limit > 0 and total_missing > sync_limit:
        to_upload = missing_queue[:sync_limit]
        print(f"⏳ Aplicando HF_SYNC_LIMIT={sync_limit}: enviando {len(to_upload)} de {total_missing} PNG(s) faltante(s).")
    else:
        to_upload = missing_queue
        print(f"🔄 PNGs limpos faltantes para enviar nesta rodada: {len(to_upload)}.")

    # 4. Envia metadados + README.md + PNGs em commits em lote (limpando cache temporário)
    uploaded_png_count = 0
    with tempfile.TemporaryDirectory(prefix="hf_sync_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        meta_ops: List[Any] = [
            CommitOperationAdd(path_in_repo=remote_name, path_or_fileobj=str(local_path))
            for local_path, remote_name in metadata_files
            if _is_safe_to_upload(local_path)
        ]

        if not to_upload:
            total_remote_after = len(existing_png_names)
            stats = _compute_snapshot_stats(
                search_dirs, len(local_pngs), len(drive_pngs), total_remote_after
            )
            card_md = render_hf_dataset_card(repo_id, stats, [n for _, n in metadata_files])
            meta_ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card_md.encode("utf-8")))
            api.create_commit(
                repo_id=repo_id,
                repo_type="dataset",
                operations=meta_ops,
                commit_message=(
                    f"Update metadata snapshot: {stats['done_pdfs']}/{stats['total_pdfs']} PDFs "
                    f"(+{0} / -{deleted_png_count} PNGs)"
                ),
            )
            print("  ✅ Metadados e README.md atualizados (nenhum PNG novo pendente).")
        else:
            total_parts = (len(to_upload) + UPLOAD_CHUNK_SIZE - 1) // UPLOAD_CHUNK_SIZE
            for part_idx in range(total_parts):
                chunk = to_upload[part_idx * UPLOAD_CHUNK_SIZE : (part_idx + 1) * UPLOAD_CHUNK_SIZE]
                ops: List[Any] = []
                temp_files_to_clean: List[Path] = []

                for name, local_path, drive_fid in chunk:
                    if local_path is not None:
                        src_path = local_path
                    elif drive is not None and drive_fid is not None:
                        src_path = tmp_path / name
                        try:
                            _drive_download_file(drive, drive_fid, src_path)
                            temp_files_to_clean.append(src_path)
                        except Exception as exc:
                            print(f"  ⚠️ Falha ao baixar {name} do Drive (pulando): {str(exc)[:120]}")
                            continue
                    else:
                        continue
                    if not _is_safe_to_upload(src_path):
                        continue
                    ops.append(CommitOperationAdd(path_in_repo=f"images/{name}", path_or_fileobj=str(src_path)))

                is_last = part_idx == total_parts - 1
                uploaded_png_count += len(ops)
                if is_last:
                    ops.extend(meta_ops)
                    total_remote_after = len(existing_png_names) + uploaded_png_count
                    stats = _compute_snapshot_stats(
                        search_dirs, len(local_pngs), len(drive_pngs), total_remote_after
                    )
                    card_md = render_hf_dataset_card(repo_id, stats, [n for _, n in metadata_files])
                    ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card_md.encode("utf-8")))
                    msg = (
                        f"Sync dataset snapshot: {stats['done_pdfs']}/{stats['total_pdfs']} PDFs "
                        f"(+{uploaded_png_count} / -{deleted_png_count} PNGs) [part {part_idx + 1}/{total_parts}]"
                    )
                else:
                    msg = f"Sync cropped PNGs batch [part {part_idx + 1}/{total_parts}] (+{len(ops)} PNGs)"

                if ops:
                    api.create_commit(repo_id=repo_id, repo_type="dataset", operations=ops, commit_message=msg)
                    print(f"  ✅ Commit {part_idx + 1}/{total_parts} enviado ({len(ops)} arquivos).")

                for tf in temp_files_to_clean:
                    if tf.exists():
                        tf.unlink()

    final_remote = len(existing_png_names) + uploaded_png_count
    print(
        f"✅ Sincronização concluída em https://huggingface.co/datasets/{repo_id} | "
        f"+{uploaded_png_count} / -{deleted_png_count} PNG(s) | total no HF: {final_remote} PNG(s) | "
        f"restantes: {max(0, total_missing - uploaded_png_count)}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
