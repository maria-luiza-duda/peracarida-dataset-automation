#!/usr/bin/env python3
"""Auto-cura direcionada para espécies com ``binding_perfect = NÃO``.

Lê ``species_completeness_audit.csv`` (gerado por ``build_species_audit_table.py``),
filtra apenas as espécies incompletas e prioriza aquelas que precisam de menos
chamadas para atingir ``binding_perfect = SIM``:
  1. Falta apenas 1 campo (``FALTA_TEXTO``, ``FALTA_LATERAL`` ou ``FALTA_DORSAL``)
  2. Faltam 2 campos (``FALTA_LATERAL_E_DORSAL``, ``FALTA_LATERAL_E_TEXTO``, ``FALTA_DORSAL_E_TEXTO``)
  3. Faltam os 3 campos (``REFAZER_CROP_E_TEXTO``)

Comportamento:
- Com ``--dry-run`` (ou ``--max-gemini-calls 0``): **0 chamadas Gemini** — apenas
  lista o plano completo de auto-cura em ``heal_actions.csv`` e ``heal_summary.md``.
- Sem ``--dry-run`` e com orçamento > 0:
  - Re-extrai **apenas** os blocos macroscópicos faltantes da descrição no PDF.
  - Re-recorta **apenas** as vistas faltantes (``lateral_body`` / ``dorsal_body``)
    em 300 DPI com padding seguro de 4% e trava anti-escala/anti-legenda.
  - Para de forma limpa em ``429 RESOURCE_EXHAUSTED``, preservando todo o progresso.

Nunca altera o ``checkpoint_vlm.json`` original; grava em ``--output-dir``:
- ``checkpoint_vlm_healed.json``
- ``peracarida_descricoes_vlm.csv`` / ``peracarida_imagens_vlm.csv``
- ``peracarida_multimodal_binding_vlm.csv`` / ``peracarida_vlm_3d_ready.jsonl``
- ``heal_actions.csv`` (UTF-8-SIG)
- ``heal_summary.md``
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple

from PIL import Image
from pydantic import BaseModel, Field

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

DETECT_DPI = 140
CROP_DPI = 300
CROP_PADDING_RATIO = 0.04
MAX_PLATES_PER_SPECIES = 6

MACROSCOPIC_FIELDS: Tuple[str, ...] = (
    "diagnosis_habitus",
    "carapace_cephalon",
    "thorax_pereon",
    "abdomen_pleon_telson",
)

_PRIORITY_ORDER: Dict[str, int] = {
    "FALTA_TEXTO": 1,
    "FALTA_LATERAL": 1,
    "FALTA_DORSAL": 1,
    "FALTA_LATERAL_E_DORSAL": 2,
    "FALTA_LATERAL_E_TEXTO": 2,
    "FALTA_DORSAL_E_TEXTO": 2,
    "REFAZER_CROP_E_TEXTO": 3,
}


class HealedSpeciesDescription(BaseModel):
    body_length_mm: Optional[float] = None
    diagnosis_habitus: str = ""
    carapace_cephalon: str = ""
    thorax_pereon: str = ""
    abdomen_pleon_telson: str = ""


class HealedBox(BaseModel):
    label: Literal["lateral_body", "dorsal_body"]
    panel_letter: str = ""
    specimen_provenance: Literal[
        "holotype", "paratype", "allotype", "lectotype", "neotype", "unspecified"
    ] = "unspecified"
    is_sem_or_photo: bool = False
    box_2d: List[int] = Field(description="[ymin, xmin, ymax, xmax] normalizado 0-1000.")
    confidence: float = 0.9


class HealedPlateDetection(BaseModel):
    found_requested_view: bool = False
    figure_number: str = ""
    boxes: List[HealedBox] = Field(default_factory=list)


class QuotaExhaustedError(Exception):
    """Parada limpa imediata ao atingir 429 RESOURCE_EXHAUSTED."""


def _slugify(text: str, max_len: int = 24) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text or "sp")).strip("_")[:max_len] or "sp"


def _compute_padded_box(
    box_2d: Sequence[float], img_w: int, img_h: int, padding_ratio: float = CROP_PADDING_RATIO
) -> Tuple[int, int, int, int]:
    y1, x1, y2, x2 = [float(v) / 1000.0 for v in box_2d]
    rx1, ry1 = int(round(x1 * img_w)), int(round(y1 * img_h))
    rx2, ry2 = int(round(x2 * img_w)), int(round(y2 * img_h))
    pad_x = int(round(max(0, rx2 - rx1) * padding_ratio))
    pad_y = int(round(max(0, ry2 - ry1) * padding_ratio))
    return (
        max(0, rx1 - pad_x),
        max(0, ry1 - pad_y),
        min(img_w, rx2 + pad_x),
        min(img_h, ry2 + pad_y),
    )


def _is_bad_crop(crop_img: Image.Image, threshold: int = 200) -> Tuple[bool, str]:
    gray = crop_img.convert("L")
    w, h = gray.size
    if w < 60 or h < 40 or (w * h) < 4000:
        return True, "TINY_CROP_AREA"
    ar = w / float(h)
    if ar > 6.5 or ar < 0.15:
        return True, "EXTREME_ASPECT_RATIO"
    pixels = gray.getdata()
    dark = sum(1 for p in pixels if p < threshold)
    ink = dark / float(w * h)
    if ink < 0.005:
        return True, "LOW_INK_EMPTY"
    if ink > 0.65:
        return True, "HIGH_INK_SOLID"
    if (h < 110 and ar >= 3.2) or (w < 110 and ar <= 0.31):
        return True, "LIKELY_SCALE_BAR" if ink < 0.08 else "LIKELY_CAPTION_STRIP"
    return False, ""


class BudgetedGeminiCaller:
    """Wrapper com orçamento estrito, retry curto (5s, 10s) e parada em 429."""

    def __init__(self, max_calls: int, model: str = "gemini-3.1-flash-lite", sleep_sec: float = 4.0) -> None:
        self.max_calls = max(0, int(max_calls))
        self.model = model
        self.sleep_sec = sleep_sec
        self.calls_made = 0
        self.quota_exhausted = False
        self._client = None

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY não definida no ambiente.")
        from google import genai

        self._client = genai.Client(api_key=api_key)
        return self._client

    def can_call(self) -> bool:
        return not self.quota_exhausted and self.calls_made < self.max_calls

    def call(self, contents: Any, schema: Any) -> Optional[str]:
        if not self.can_call():
            return None
        client = self._ensure_client()
        delays = (5, 10)
        for attempt in range(len(delays) + 1):
            try:
                self.calls_made += 1
                resp = client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config={"response_mime_type": "application/json", "response_schema": schema},
                )
                if self.sleep_sec > 0:
                    time.sleep(self.sleep_sec)
                raw = getattr(resp, "text", None) if resp is not None else None
                if raw is None or not str(raw).strip():
                    raise RuntimeError("resposta vazia da API Gemini")
                return str(raw)
            except Exception as exc:
                msg = str(exc).upper()
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    print("🛑 Cota 429 RESOURCE_EXHAUSTED atingida — encerrando auto-cura com segurança.")
                    self.quota_exhausted = True
                    raise QuotaExhaustedError(str(exc)) from exc
                if attempt < len(delays):
                    print(f"  ⏳ Retry Gemini auto-cura ({attempt + 1}/{len(delays)}) em {delays[attempt]}s...")
                    time.sleep(delays[attempt])
                    continue
                print(f"  ⚠️ Falha Gemini na auto-cura: {str(exc)[:120]}")
                return None


def _read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_actions_csv(path: Path, actions: Sequence[Dict[str, str]]) -> None:
    fieldnames = ["order", "species_name", "pdf_file", "missing_summary", "action", "status", "detail"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for a in actions:
            writer.writerow({k: a.get(k, "") for k in fieldnames})


def _extract_relevant_text(pdf_path: Path, species_name: str, max_chars: int = 36000) -> str:
    if fitz is None or not pdf_path.is_file():
        return ""
    tokens = species_name.lower().split()
    epithet = tokens[1] if len(tokens) >= 2 else (tokens[0] if tokens else "")
    chunks: List[str] = []
    total = 0
    doc = fitz.open(str(pdf_path))
    try:
        for pno in range(len(doc)):
            txt = (doc[pno].get_text("text") or "").strip()
            if not txt:
                continue
            if pno < 2 or (epithet and epithet in txt.lower()) or re.search(
                r"\b(diagnosis|description|carapace|pereon|pleon|holotype)\b", txt, re.I
            ):
                piece = f"\n--- [PÁGINA {pno + 1}] ---\n{txt}"
                if total + len(piece) > max_chars:
                    break
                chunks.append(piece)
                total += len(piece)
    finally:
        doc.close()
    return "".join(chunks)


def _heal_description(
    desc_rec: Dict[str, Any],
    pdf_path: Path,
    caller: BudgetedGeminiCaller,
) -> Tuple[bool, str]:
    missing_fields = [f for f in MACROSCOPIC_FIELDS if not str(desc_rec.get(f) or "").strip()]
    if not missing_fields:
        return False, "no_missing_fields"
    text = _extract_relevant_text(pdf_path, str(desc_rec.get("species_name") or ""))
    if not text:
        return False, "pdf_text_empty"
    sp = desc_rec.get("species_name", "")
    prompt = (
        f"Extraia SOMENTE os blocos morfológicos macroscópicos faltantes ({', '.join(missing_fields)}) "
        f"e body_length_mm (se presente) para a espécie '{sp}'.\n"
        "Use apenas informações reais do artigo, no idioma original, sem peças bucais/apêndices.\n"
        f"<<<ARTICLE_TEXT>>>\n{text}\n<<<END_ARTICLE_TEXT>>>"
    )
    raw = caller.call(prompt, HealedSpeciesDescription)
    if not raw:
        return False, "empty_or_budget"
    res = HealedSpeciesDescription.model_validate_json(raw)
    updated: List[str] = []
    for f in missing_fields:
        val = str(getattr(res, f, "") or "").strip()
        if val:
            desc_rec[f] = val
            updated.append(f)
    if desc_rec.get("body_length_mm") in (None, "") and res.body_length_mm is not None:
        if 0.1 <= res.body_length_mm <= 500.0:
            desc_rec["body_length_mm"] = res.body_length_mm
            updated.append("body_length_mm")
    return bool(updated), ",".join(updated) if updated else "no_new_content"


def _heal_missing_views(
    species_name: str,
    sha: str,
    order: str,
    missing_views: List[str],
    pdf_path: Path,
    images_dir: Path,
    caller: BudgetedGeminiCaller,
) -> List[Dict[str, Any]]:
    if fitz is None or not pdf_path.is_file() or not missing_views:
        return []
    images_dir.mkdir(parents=True, exist_ok=True)
    new_records: List[Dict[str, Any]] = []
    remaining = set(missing_views)
    tokens = species_name.lower().split()
    epithet = tokens[1] if len(tokens) >= 2 else (tokens[0] if tokens else "")

    doc = fitz.open(str(pdf_path))
    try:
        candidates: List[Tuple[int, str]] = []
        for pno in range(len(doc)):
            pg = doc[pno]
            t = pg.get_text("text") or ""
            if len(pg.get_images(full=True)) == 0 and len(pg.get_drawings()) < 30:
                continue
            if re.search(r"\b(habitus|lateral|dorsal|holotype|paratype)\b", t, re.I):
                if not epithet or epithet in t.lower() or len(candidates) < 2:
                    candidates.append((pno, t[:1800]))
        for pno, ptext in candidates[:MAX_PLATES_PER_SPECIES]:
            if not remaining or not caller.can_call():
                break
            pg = doc[pno]
            pix_det = pg.get_pixmap(dpi=DETECT_DPI)
            img_det = Image.frombytes("RGB", [pix_det.width, pix_det.height], pix_det.samples)
            want = ", ".join(sorted(remaining))
            prompt = (
                f"Procure SOMENTE a(s) vista(s) completa(s) de corpo inteiro [{want}] da espécie '{species_name}'.\n"
                "EXCLUIR SEMPRE: barras de escala, legendas/textos, apêndices isolados, peças bucais e SEM.\n"
                "box_2d obrigatório: [ymin, xmin, ymax, xmax] normalizado 0-1000.\n"
                f"Texto da página:\n{ptext}"
            )
            raw = caller.call([img_det, prompt], HealedPlateDetection)
            if not raw:
                continue
            det = HealedPlateDetection.model_validate_json(raw)
            if not det.found_requested_view or not det.boxes:
                continue

            pix_hi = pg.get_pixmap(dpi=CROP_DPI)
            img_hi = Image.frombytes("RGB", [pix_hi.width, pix_hi.height], pix_hi.samples)
            for b_idx, box in enumerate(det.boxes, 1):
                if box.label not in remaining or box.is_sem_or_photo:
                    continue
                px1, py1, px2, py2 = _compute_padded_box(box.box_2d, img_hi.width, img_hi.height)
                if (px2 - px1) < 60 or (py2 - py1) < 40:
                    continue
                crop = img_hi.crop((px1, py1, px2, py2))
                is_bad, _ = _is_bad_crop(crop)
                if is_bad:
                    continue
                panel = re.sub(r"[^A-Za-z0-9]+", "_", box.panel_letter or f"heal{b_idx}").strip("_")[:8] or f"h{b_idx}"
                fname = f"{sha[:8]}_p{pno + 1:03d}_{_slugify(species_name)}_{box.label}_{panel}.png"
                crop.save(images_dir / fname, format="PNG", optimize=True)
                new_records.append({
                    "image_file": fname,
                    "pdf_sha256": sha,
                    "order_corrected": order,
                    "page_number": pno + 1,
                    "figure_number": det.figure_number,
                    "label": box.label,
                    "panel_letter": box.panel_letter,
                    "species_name": species_name,
                    "specimen_provenance": box.specimen_provenance,
                    "box_2d_raw": box.box_2d,
                    "confidence": box.confidence,
                })
                remaining.discard(box.label)
    finally:
        doc.close()
    return new_records


def _export_consolidated_outputs(ckpt: Dict[str, Any], out_dir: Path) -> None:
    """Exporta CSVs e JSONL atualizados a partir do checkpoint curado."""
    try:
        import pandas as pd
        import run_daily_batch as rdb

        desc_records = ckpt.get("desc_records", [])
        img_records = ckpt.get("img_records", [])
        pd.DataFrame(desc_records).to_csv(out_dir / "peracarida_descricoes_vlm.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(img_records).to_csv(out_dir / "peracarida_imagens_vlm.csv", index=False, encoding="utf-8-sig")
        rdb.consolidate_multimodal_outputs(
            desc_records,
            img_records,
            str(out_dir / "peracarida_multimodal_binding_vlm.csv"),
            str(out_dir / "peracarida_vlm_3d_ready.jsonl"),
        )
    except Exception as exc:
        print(f"  ⚠️ Aviso ao consolidar CSVs/JSONL pós-cura: {str(exc)[:140]}")


def render_summary_md(
    actions: Sequence[Dict[str, str]],
    dry_run: bool,
    calls_made: int,
    max_calls: int,
    incomplete_total: int,
    healed_images_added: int,
    healed_descriptions_updated: int,
) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    by_status = Counter(a["status"] for a in actions)
    by_action = Counter(a["action"] for a in actions)
    lines = [
        "# Resumo — Auto-Cura Direcionada (`heal_incomplete_species.py`)",
        "",
        f"- **Gerado em:** `{now}`",
        f"- **Modo:** `{'DRY-RUN (0 chamadas Gemini)' if dry_run else 'APLICADO'}`",
        f"- **Espécies na fila de auto-cura (`TIER_3_BRONZE_INCOMPLETE` / opcionais):** **{incomplete_total}**",
        f"- **Chamadas Gemini:** **{calls_made} / {0 if dry_run else max_calls}**",
        f"- **Descrições curadas:** **{healed_descriptions_updated}**",
        f"- **Novos recortes salvos (300 DPI):** **{healed_images_added}**",
        "",
        "## Status das Ações",
        "",
        "| Status | Quantidade |",
        "| :--- | ---: |",
    ]
    for k, v in by_status.most_common():
        lines.append(f"| `{k}` | {v} |")
    lines.extend(["", "## Tipos de Ação", "", "| Ação | Quantidade |", "| :--- | ---: |"])
    for k, v in by_action.most_common():
        lines.append(f"| `{k}` | {v} |")
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Auto-cura direcionada para espécies com binding_perfect = NÃO."
    )
    parser.add_argument("--audit-csv", type=Path, required=True, help="Caminho de species_completeness_audit.csv.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Caminho do checkpoint de entrada.")
    parser.add_argument("--pdf-dir", type=Path, default=None, help="Pasta com os PDFs originais.")
    parser.add_argument("--images-dir", type=Path, default=Path("work/imgs"), help="Pasta para salvar novos PNGs curados.")
    parser.add_argument("--output-dir", type=Path, default=Path("healed_out"), help="Pasta de saída.")
    parser.add_argument("--max-gemini-calls", type=int, default=None, help="Orçamento máximo de chamadas Gemini.")
    parser.add_argument("--gemini-model", default="gemini-3.1-flash-lite", help="Modelo Gemini.")
    parser.add_argument("--dry-run", action="store_true", help="Apenas lista o que falta sem gastar cota Gemini.")
    parser.add_argument(
        "--include-recovery-candidates",
        action="store_true",
        help="Inclui também espécies TIER_2_SILVER_CANONICAL com missing_reason == CANDIDATE_EXTRACTION_LOSS.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    env_max = os.environ.get("HEAL_MAX_GEMINI_CALLS", "").strip()
    if args.max_gemini_calls is not None:
        max_calls = max(0, int(args.max_gemini_calls))
    elif env_max:
        max_calls = max(0, int(env_max))
    else:
        max_calls = 80

    dry_run = bool(args.dry_run or max_calls == 0)
    audit_rows = _read_csv(args.audit_csv)
    incomplete: List[Dict[str, str]] = []
    for r in audit_rows:
        tier = (r.get("completeness_tier") or "").strip().upper()
        reason = (r.get("missing_reason") or "").strip().upper()
        if tier:
            if tier == "TIER_3_BRONZE_INCOMPLETE":
                incomplete.append(r)
            elif (
                args.include_recovery_candidates
                and tier == "TIER_2_SILVER_CANONICAL"
                and reason == "CANDIDATE_EXTRACTION_LOSS"
            ):
                incomplete.append(r)
        elif (r.get("binding_perfect") or "").strip().upper() == "NÃO":
            # Compatibilidade com CSV legado sem coluna completeness_tier
            incomplete.append(r)

    priority_orders = {"AMPHIPODA", "CUMACEA", "ISOPODA"}
    incomplete.sort(
        key=lambda r: (
            0 if (r.get("completeness_tier") or "").strip().upper() == "TIER_3_BRONZE_INCOMPLETE" else 1,
            0 if (
                (r.get("missing_reason") or "").strip().upper() == "CANDIDATE_EXTRACTION_LOSS"
                and (r.get("order") or "").strip().upper() in priority_orders
            ) else (
                1 if (r.get("missing_reason") or "").strip().upper() == "CANDIDATE_EXTRACTION_LOSS" else 2
            ),
            _PRIORITY_ORDER.get((r.get("missing_summary") or "").strip(), 9),
        )
    )

    ckpt = json.loads(args.checkpoint.read_text(encoding="utf-8"))
    healed_ckpt = copy.deepcopy(ckpt)
    desc_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for dr in healed_ckpt.get("desc_records", []):
        key = (str(dr.get("pdf_file") or "").strip().lower(), str(dr.get("species_name") or "").strip().lower())
        desc_by_key[key] = dr

    pdf_index: Dict[str, Path] = {}
    if args.pdf_dir and args.pdf_dir.is_dir():
        pdf_index = {p.name.lower(): p for p in args.pdf_dir.rglob("*.pdf")}

    actions: List[Dict[str, str]] = []
    healed_imgs_added = 0
    healed_descs_updated = 0
    caller = None if dry_run else BudgetedGeminiCaller(max_calls=max_calls, model=args.gemini_model)

    print(
        f"🩺 Auto-cura direcionada: {len(incomplete)} espécie(s) na fila "
        f"(include_recovery_candidates={args.include_recovery_candidates}) "
        f"| dry_run={dry_run} | max_calls={max_calls}"
    )

    try:
        for row in incomplete:
            order = (row.get("order") or "").strip()
            sp_name = (row.get("species_name") or "").strip()
            pdf_file = (row.get("pdf_file") or "").strip()
            missing = (row.get("missing_summary") or "").strip()
            tier = (row.get("completeness_tier") or "").strip().upper()
            canon_req = (row.get("canonical_view_required") or "").strip().lower()
            canon_present = (row.get("canonical_view_present") or "").strip().upper() == "SIM"
            need_lat = (row.get("has_lateral_img") or "").strip().upper() != "SIM"
            need_dor = (row.get("has_dorsal_img") or "").strip().upper() != "SIM"
            need_txt = (row.get("has_body_description") or "").strip().upper() != "SIM"

            missing_views: List[str] = []
            if tier == "TIER_3_BRONZE_INCOMPLETE" and canon_req in {"lateral", "dorsal", "lateral_or_dorsal"}:
                if not canon_present:
                    if canon_req == "lateral" and need_lat:
                        missing_views.append("lateral_body")
                    elif canon_req == "dorsal" and need_dor:
                        missing_views.append("dorsal_body")
                    elif canon_req == "lateral_or_dorsal":
                        if need_lat:
                            missing_views.append("lateral_body")
                        if need_dor:
                            missing_views.append("dorsal_body")
            else:
                if need_lat:
                    missing_views.append("lateral_body")
                if need_dor:
                    missing_views.append("dorsal_body")

            if dry_run:
                if need_txt:
                    actions.append({"order": order, "species_name": sp_name, "pdf_file": pdf_file, "missing_summary": missing, "action": "REEXTRACT_DESCRIPTION", "status": "PLANNED_DRY_RUN", "detail": "dry_run"})
                for mv in missing_views:
                    actions.append({"order": order, "species_name": sp_name, "pdf_file": pdf_file, "missing_summary": missing, "action": f"RECROP_{mv.upper()}", "status": "PLANNED_DRY_RUN", "detail": "dry_run"})
                continue

            if caller is None or not caller.can_call():
                actions.append({"order": order, "species_name": sp_name, "pdf_file": pdf_file, "missing_summary": missing, "action": "SKIPPED", "status": "BUDGET_REACHED", "detail": ""})
                continue

            pdf_path = pdf_index.get(Path(pdf_file).name.lower()) if pdf_file else None
            if pdf_path is None:
                actions.append({"order": order, "species_name": sp_name, "pdf_file": pdf_file, "missing_summary": missing, "action": "SKIPPED", "status": "PDF_NOT_AVAILABLE", "detail": ""})
                continue

            desc_rec = desc_by_key.get((pdf_file.lower(), sp_name.lower()))
            sha = str(desc_rec.get("pdf_sha256") or "") if desc_rec else ""

            if need_txt and desc_rec is not None:
                ok, detail = _heal_description(desc_rec, pdf_path, caller)
                if ok:
                    healed_descs_updated += 1
                actions.append({"order": order, "species_name": sp_name, "pdf_file": pdf_file, "missing_summary": missing, "action": "REEXTRACT_DESCRIPTION", "status": "HEALED" if ok else "NO_CHANGE", "detail": detail})

            if missing_views and sha and caller.can_call():
                new_imgs = _heal_missing_views(sp_name, sha, order, missing_views, pdf_path, args.images_dir, caller)
                if new_imgs:
                    healed_ckpt["img_records"].extend(new_imgs)
                    healed_imgs_added += len(new_imgs)
                found_labels = ",".join(r["label"] for r in new_imgs)
                actions.append({
                    "order": order,
                    "species_name": sp_name,
                    "pdf_file": pdf_file,
                    "missing_summary": missing,
                    "action": f"RECROP_{'_'.join(v.upper() for v in missing_views)}",
                    "status": "HEALED" if new_imgs else "NO_CHANGE",
                    "detail": found_labels or "not_found_on_plates",
                })
    except QuotaExhaustedError:
        pass

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_actions_csv(out_dir / "heal_actions.csv", actions)
    calls_made = caller.calls_made if caller else 0
    (out_dir / "heal_summary.md").write_text(
        render_summary_md(actions, dry_run, calls_made, max_calls, len(incomplete), healed_imgs_added, healed_descs_updated),
        encoding="utf-8",
    )

    if not dry_run:
        (out_dir / "checkpoint_vlm_healed.json").write_text(
            json.dumps(healed_ckpt, ensure_ascii=False), encoding="utf-8"
        )
        _export_consolidated_outputs(healed_ckpt, out_dir)
    else:
        (out_dir / "checkpoint_vlm_healed.json").write_text(
            json.dumps(healed_ckpt, ensure_ascii=False), encoding="utf-8"
        )
        _export_consolidated_outputs(healed_ckpt, out_dir)

    print(f"✅ Auto-cura concluída | chamadas Gemini: {calls_made} | descrições curadas: {healed_descs_updated} | novos PNGs: {healed_imgs_added}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
