#!/usr/bin/env python3
"""Publica e atualiza incrementalmente o dataset Peracarida no Hugging Face Datasets.

Envia para ``<HF_USERNAME>/peracarida-multimodal`` (``repo_type="dataset"``):
1. Metadados e descrições limpos (quando disponíveis localmente):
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
2. Recortes ``.png`` de forma incremental (envia apenas imagens que ainda não
   existem no repositório do Hugging Face).
3. ``README.md`` (Dataset Card com YAML frontmatter do Hugging Face) resumindo o
   snapshot atual (PDFs concluídos de 523, descrições e recortes ativos).

**Regra estrita de direitos autorais:** arquivos ``.pdf`` (os 523 artigos originais)
**nunca** são enviados.

Exemplos de uso:
    # Simulação local (sem precisar de HF_TOKEN)
    python publish_to_hf.py --dry-run

    # Publicação real (requer HF_TOKEN no ambiente)
    HF_TOKEN=hf_xxx python -u publish_to_hf.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

DEFAULT_DATASET_NAME = "peracarida-multimodal"
DEFAULT_TOTAL_PDFS = 523

METADATA_FILENAMES: Tuple[str, ...] = (
    "master_index.csv",
    "peracarida_descricoes_vlm.csv",
    "peracarida_descricoes_vlm.jsonl",
    "peracarida_imagens_vlm.csv",
    "peracarida_multimodal_binding_vlm.csv",
    "peracarida_vlm_3d_ready.jsonl",
    "checkpoint_vlm_remediated.json",
    "quarantine_records.json",
    "remediation_actions.csv",
    "remediation_summary.md",
    "data_quality_contract.json",
)

_FORBIDDEN_EXTENSIONS = {".pdf", ".env", ".pem", ".key"}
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


def _locate_metadata_files(
    search_dirs: Sequence[Path],
) -> List[Tuple[Path, str]]:
    """Localiza arquivos de metadados permitidos sem duplicatas (nome -> caminho)."""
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


def _collect_local_pngs(images_dir: Path) -> List[Path]:
    """Lista recortes PNG locais respeitando o bloqueio de PDFs/segredos."""
    if not images_dir.is_dir():
        return []
    pngs = [
        p
        for p in sorted(images_dir.rglob("*.png"))
        if p.is_file() and _is_safe_to_upload(p)
    ]
    return pngs


def _count_csv_rows(csv_path: Optional[Path]) -> int:
    if csv_path is None or not csv_path.is_file():
        return 0
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        rows = sum(1 for _ in reader)
    return max(0, rows - 1)


def _compute_snapshot_stats(
    search_dirs: Sequence[Path],
    local_pngs: Sequence[Path],
    remote_png_count: int = 0,
) -> Dict[str, object]:
    """Calcula resumo do snapshot atual a partir do checkpoint/CSVs disponíveis."""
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

    # Prefere checkpoint_vlm_remediated.json; fallback para work/checkpoint_vlm.json
    ckpt_candidates = [meta_map.get("checkpoint_vlm_remediated.json")]
    for base in search_dirs:
        ckpt_candidates.append(base / "checkpoint_vlm.json")

    for ckpt_path in ckpt_candidates:
        if ckpt_path is not None and ckpt_path.is_file():
            try:
                data = json.loads(ckpt_path.read_text(encoding="utf-8"))
                done_pdfs = len(set(str(s) for s in data.get("done_sha", [])))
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
        "local_png_count": len(local_pngs),
        "remote_png_count": remote_png_count,
    }


def render_hf_dataset_card(
    repo_id: str,
    stats: Dict[str, object],
    uploaded_metadata: Sequence[str],
) -> str:
    """Gera o conteúdo de README.md (Dataset Card) compatível com Hugging Face."""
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
- **Recortes `.png` no repositório HF (após sincronização):** **{stats['remote_png_count']}** *(lote local atual: {stats['local_png_count']})*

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


def _resolve_repo_id(api: object, explicit_repo_id: Optional[str]) -> str:
    if explicit_repo_id and explicit_repo_id.strip():
        return explicit_repo_id.strip()
    env_repo = os.environ.get("HF_REPO_ID", "").strip()
    if env_repo:
        return env_repo
    who = api.whoami()  # type: ignore[attr-defined]
    username = who.get("name") or who.get("username")
    if not username:
        raise RuntimeError("Não foi possível identificar o usuário do Hugging Face a partir de HF_TOKEN.")
    return f"{username}/{DEFAULT_DATASET_NAME}"


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Publica metadados, recortes PNG incrementais e Dataset Card no Hugging Face Datasets."
    )
    parser.add_argument("--repo-id", default=None, help="Repositório destino (ex.: usuario/peracarida-multimodal).")
    parser.add_argument("--work-dir", type=Path, default=Path("work"), help="Pasta de trabalho do lote (padrão: work/).")
    parser.add_argument("--images-dir", type=Path, default=Path("work/imgs"), help="Pasta com recortes PNG (padrão: work/imgs/).")
    parser.add_argument("--remediated-dir", type=Path, default=Path("remediated_out"), help="Pasta com saídas de remediação.")
    parser.add_argument("--repo-root", type=Path, default=Path("."), help="Raiz do repositório (data_quality_contract.json).")
    parser.add_argument("--dry-run", action="store_true", help="Simula o que seria enviado sem fazer upload.")
    parser.add_argument("--private", action="store_true", help="Cria o dataset como privado (padrão: público).")
    return parser


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = _build_arg_parser().parse_args(list(argv) if argv is not None else None)
    search_dirs = [args.work_dir, args.remediated_dir, args.repo_root]

    metadata_files = _locate_metadata_files(search_dirs)
    local_pngs = _collect_local_pngs(args.images_dir)

    print(f"📦 Metadados localizados (sem PDFs): {len(metadata_files)} arquivos")
    for _, remote_name in metadata_files:
        print(f"  - {remote_name}")
    print(f"🖼️  Recortes PNG locais encontrados: {len(local_pngs)}")

    if args.dry_run:
        target_repo = args.repo_id or os.environ.get("HF_REPO_ID", "").strip() or f"<HF_USER>/{DEFAULT_DATASET_NAME}"
        stats = _compute_snapshot_stats(search_dirs, local_pngs, remote_png_count=len(local_pngs))
        card = render_hf_dataset_card(target_repo, stats, [n for _, n in metadata_files])
        print(f"\n[DRY-RUN] Destino: {target_repo} (repo_type='dataset', private={args.private})")
        print(
            f"[DRY-RUN] Snapshot: {stats['done_pdfs']}/{stats['total_pdfs']} PDFs "
            f"({stats['completion_pct']:.1f}%) | {stats['desc_count']} descrições | "
            f"{stats['img_count']} registros de imagem | {len(local_pngs)} PNGs locais"
        )
        print(f"[DRY-RUN] README.md gerado ({len(card)} chars). Nenhum upload realizado.")
        return 0

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        print("ℹ️ HF_TOKEN não definido — pulando publicação no Hugging Face sem falhar o lote.")
        return 0

    try:
        from huggingface_hub import CommitOperationAdd, HfApi
    except ImportError as exc:
        raise RuntimeError(
            "Biblioteca 'huggingface_hub' não instalada. Execute: pip install huggingface_hub"
        ) from exc

    api = HfApi(token=hf_token)
    repo_id = _resolve_repo_id(api, args.repo_id)
    print(f"🚀 Publicando no Hugging Face Dataset: {repo_id} (private={args.private})")

    api.create_repo(
        repo_id=repo_id,
        repo_type="dataset",
        private=args.private,
        exist_ok=True,
    )

    existing_files: Set[str] = set(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
    existing_pngs = {f for f in existing_files if f.startswith("images/") and f.lower().endswith(".png")}

    # 1. Prepara operações de metadados (sempre atualiza o snapshot mais recente)
    operations: List[CommitOperationAdd] = []
    for local_path, remote_name in metadata_files:
        if not _is_safe_to_upload(local_path):
            continue
        operations.append(CommitOperationAdd(path_in_repo=remote_name, path_or_fileobj=str(local_path)))

    # 2. Sincronização incremental de recortes PNG (envia apenas os novos)
    new_pngs: List[Tuple[Path, str]] = []
    for png_path in local_pngs:
        remote_path = f"images/{png_path.name}"
        if remote_path in existing_pngs:
            continue
        if not _is_safe_to_upload(png_path):
            continue
        new_pngs.append((png_path, remote_path))
        operations.append(CommitOperationAdd(path_in_repo=remote_path, path_or_fileobj=str(png_path)))

    print(
        f"🔄 Sincronização incremental: {len(new_pngs)} PNG(s) novo(s) "
        f"({len(local_pngs) - len(new_pngs)} já presentes no HF | {len(existing_pngs)} no remoto antes)."
    )

    # 3. Gera README.md (Dataset Card) atualizado
    total_remote_pngs_after = len(existing_pngs) + len(new_pngs)
    stats = _compute_snapshot_stats(search_dirs, local_pngs, remote_png_count=total_remote_pngs_after)
    card_md = render_hf_dataset_card(repo_id, stats, [n for _, n in metadata_files])
    operations.append(
        CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card_md.encode("utf-8"))
    )

    # 4. Envia tudo em commits atômicos (lotes para não sobrecarregar em muitos PNGs)
    chunk_size = 100
    for i in range(0, len(operations), chunk_size):
        chunk = operations[i : i + chunk_size]
        part = (i // chunk_size) + 1
        total_parts = (len(operations) + chunk_size - 1) // chunk_size
        api.create_commit(
            repo_id=repo_id,
            repo_type="dataset",
            operations=chunk,
            commit_message=(
                f"Update dataset snapshot: {stats['done_pdfs']}/{stats['total_pdfs']} PDFs "
                f"(+{len(new_pngs)} PNGs) [part {part}/{total_parts}]"
            ),
        )
        print(f"  ✅ Commit {part}/{total_parts} enviado ({len(chunk)} arquivos).")

    print(
        f"✅ Publicação concluída em https://huggingface.co/datasets/{repo_id} | "
        f"{stats['done_pdfs']}/{stats['total_pdfs']} PDFs | {len(new_pngs)} novos PNGs."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
