#!/usr/bin/env python3
"""Pipeline dinâmica de correção (remediação) guiada por contrato de Data Quality.

Lê:
- ``data_quality_contract.json`` (regras, limiares e política dinâmica de correção);
- ``checkpoint_vlm.json`` (dados originais — **nunca sobrescritos**);
- ``validation_text_report.csv`` e ``validation_image_report.csv`` gerados por
  ``validate_dataset_vlm.py``.

Aplica correções na ordem de menor custo:
1. **Camada 1 — Determinística (0 chamadas de API, 100% grátis):**
   resgate via PDF/regex, limpeza de valores implausíveis, remoção de duplicatas
   IoU, ajuste/expansão de caixas ``CLIPPED_*`` (com re-corte em 300 DPI quando há
   PDF local), normalização de rótulos e quarentena segura de itens corrompidos.
2. **Camada 2 — Gemini Free Tier sob orçamento explícito (opcional ``--use-gemini``):**
   desativada por padrão para zero consumo de cota; quando ativada, respeita
   ``--max-gemini-calls`` e para imediatamente em erro ``429 RESOURCE_EXHAUSTED``.

Saídas geradas em ``--output-dir`` (padrão: ``remediated_out/``):
- ``checkpoint_vlm_remediated.json``
- ``quarantine_records.json``
- ``remediation_actions.csv`` (UTF-8-SIG, trilha de auditoria completa)
- ``remediation_summary.md``
- ``recrops/*.png`` (quando há PDFs locais e caixas ``CLIPPED_*`` foram expandidas)

Exemplos de uso:
    # Simulação sem gravar novo checkpoint (zero chamadas de API)
    python remediate_dataset_vlm.py --checkpoint checkpoint_vlm.json --validation-dir validation_out --dry-run

    # Correção determinística completa (zero chamadas de API)
    python remediate_dataset_vlm.py --checkpoint checkpoint_vlm.json --validation-dir validation_out --pdf-dir ./pdfs

    # Correção com orçamento máximo de 10 chamadas no Gemini Free Tier
    python remediate_dataset_vlm.py --checkpoint checkpoint_vlm.json --validation-dir validation_out --pdf-dir ./pdfs --use-gemini --max-gemini-calls 10
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from remediators.image_remediator import remediate_image_records
from remediators.text_remediator import remediate_text_records


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _read_csv_if_exists(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["domain", "item_id", "flag", "strategy", "source", "status", "before", "after"]
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _build_pdf_sha_map(desc_records: Sequence[Dict[str, Any]], pdf_dir: Optional[Path]) -> Dict[str, Path]:
    if pdf_dir is None or not pdf_dir.is_dir():
        return {}
    by_name = {p.name.lower(): p for p in pdf_dir.rglob("*.pdf")}
    sha_map: Dict[str, Path] = {}
    for rec in desc_records:
        sha = str(rec.get("pdf_sha256") or "").strip()
        name = Path(str(rec.get("pdf_file") or "")).name.lower()
        if sha and name in by_name:
            sha_map[sha] = by_name[name]
    return sha_map


class BudgetedGeminiCaller:
    """Wrapper que impõe orçamento máximo de chamadas e para em 429 RESOURCE_EXHAUSTED."""

    def __init__(self, max_calls: int, retry_delays: Sequence[int] = (5, 15)) -> None:
        self.max_calls = max(0, int(max_calls))
        self.retry_delays = tuple(retry_delays)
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

    def __call__(
        self,
        contents: Any,
        model: str = "gemini-3.1-flash-lite",
        config: Optional[Dict[str, Any]] = None,
    ) -> Any:
        if self.quota_exhausted:
            return None
        if self.calls_made >= self.max_calls:
            return None

        client = self._ensure_client()
        kwargs: Dict[str, Any] = {"model": model, "contents": contents}
        if config is not None:
            kwargs["config"] = config

        for attempt in range(len(self.retry_delays) + 1):
            try:
                self.calls_made += 1
                resp = client.models.generate_content(**kwargs)
                raw = getattr(resp, "text", None) if resp is not None else None
                if raw is None or not str(raw).strip():
                    raise RuntimeError("resposta vazia da API Gemini")
                return resp
            except Exception as exc:
                msg = str(exc).upper()
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    print("🛑 Cota 429 RESOURCE_EXHAUSTED atingida — interrompendo chamadas Gemini da remediação.")
                    self.quota_exhausted = True
                    return None
                if attempt < len(self.retry_delays):
                    wait_sec = self.retry_delays[attempt]
                    print(f"  ⏳ Retry Gemini remediação ({attempt + 1}/{len(self.retry_delays)}) em {wait_sec}s...")
                    time.sleep(wait_sec)
                    continue
                print(f"  ⚠️ Falha Gemini na remediação (item mantido sem alteração): {str(exc)[:120]}")
                return None


def render_remediation_summary(
    contract_version: str,
    actions: Sequence[Dict[str, Any]],
    text_quarantined: int,
    img_quarantined: int,
    total_desc_out: int,
    total_img_out: int,
    dry_run: bool,
    gemini_calls_made: int,
    gemini_max_calls: int,
    used_gemini: bool,
) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    by_status = Counter(a["status"] for a in actions)
    by_source = Counter(a["source"] for a in actions)
    by_flag = Counter(a["flag"] for a in actions).most_common(12)

    lines: List[str] = [
        "# Relatório de Remediação (Correção Dinâmica) — Dataset Peracarida VLM",
        "",
        f"- **Gerado em:** {now}",
        f"- **Contrato utilizado:** `v{contract_version}` (`data_quality_contract.json`)",
        f"- **Modo:** {'`DRY-RUN` (simulação)' if dry_run else '`APLICADO` (novo checkpoint salvo)'}",
        f"- **Chamadas Gemini:** {gemini_calls_made}/{gemini_max_calls if used_gemini else 0}"
        + ("" if used_gemini else " *(desativado — 0 consumo de cota)*"),
        "",
        "## 1. Resumo das Ações",
        "",
        "| Status | Quantidade |",
        "| :--- | ---: |",
    ]
    for st, cnt in sorted(by_status.items()):
        lines.append(f"| `{st}` | {cnt} |")

    lines.extend([
        "",
        "| Origem | Quantidade |",
        "| :--- | ---: |",
    ])
    for src, cnt in sorted(by_source.items()):
        lines.append(f"| `{src}` | {cnt} |")

    lines.extend([
        "",
        "## 2. Resultado no Dataset",
        "",
        f"- **Descrições mantidas no checkpoint remediado:** {total_desc_out} (em quarentena: {text_quarantined})",
        f"- **Recortes mantidos no checkpoint remediado:** {total_img_out} (em quarentena/duplicados: {img_quarantined})",
        "",
    ])

    if by_flag:
        lines.extend(["### Principais Violações Tratadas", "", "| Flag | Ocorrências |", "| :--- | ---: |"])
        for flag, cnt in by_flag:
            lines.append(f"| `{flag}` | {cnt} |")
        lines.append("")

    len_actions = [a for a in actions if a.get("flag") == "MISSING_BODY_LENGTH"]
    if len_actions:
        len_applied = sum(1 for a in len_actions if a.get("status") == "APPLIED")
        len_skipped = sum(1 for a in len_actions if a.get("status") == "SKIPPED_NO_MATCH")
        lines.extend([
            "### Detalhamento `MISSING_BODY_LENGTH`",
            "",
            f"- **Total avaliado:** {len(len_actions)}",
            f"- **`APPLIED` (resgatado deterministicamente):** {len_applied}",
            f"- **`SKIPPED_NO_MATCH` (sem medida `mm` encontrada no texto disponível):** {len_skipped}",
            "",
        ])

    quar_actions = [a for a in actions if a.get("status") == "QUARANTINED"]
    if quar_actions:
        quar_by_flag = Counter((a.get("domain", ""), a.get("flag", "")) for a in quar_actions)
        lines.extend([
            "### Detalhamento de Quarentena (`QUARANTINED`)",
            "",
            "| Domínio | Flag | Quantidade |",
            "| :--- | :--- | ---: |",
        ])
        for (domain, flag), cnt in quar_by_flag.most_common():
            lines.append(f"| `{domain}` | `{flag}` | {cnt} |")
        lines.append(f"| **Total** | — | **{len(quar_actions)}** |")
        lines.append("")

    lines.extend([
        "## 3. Arquivos Gerados",
        "",
        "- `remediation_actions.csv` — trilha auditável de cada ação (antes/depois).",
        "- `remediation_summary.md` — este resumo.",
        "- `checkpoint_vlm_remediated.json` — novo checkpoint corrigido *(não sobrescreve o original)*.",
        "- `quarantine_records.json` — registros separados para revisão humana.",
        "",
    ])
    return "\n".join(lines)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aplica correções dinâmicas guiadas por data_quality_contract.json sobre os resultados da validação."
    )
    parser.add_argument("--contract", type=Path, default=Path("data_quality_contract.json"), help="Caminho do contrato JSON.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Caminho do checkpoint_vlm.json de entrada.")
    parser.add_argument("--validation-dir", type=Path, default=Path("validation_out"), help="Pasta com validation_*_report.csv.")
    parser.add_argument("--pdf-dir", type=Path, default=None, help="Pasta com PDFs originais (habilita resgate regex e re-corte 300 DPI).")
    parser.add_argument("--output-dir", type=Path, default=Path("remediated_out"), help="Pasta de saída.")
    parser.add_argument("--dry-run", action="store_true", help="Simula ações e gera relatórios sem salvar checkpoint remediado.")
    parser.add_argument("--use-gemini", action="store_true", help="Ativa re-extração cirúrgica via Gemini Free Tier.")
    parser.add_argument("--max-gemini-calls", type=int, default=None, help="Limite máximo de chamadas Gemini nesta execução.")
    parser.add_argument("--gemini-model", default="gemini-3.1-flash-lite", help="Modelo Gemini para --use-gemini.")
    return parser


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = _build_arg_parser().parse_args(list(argv) if argv is not None else None)
    contract = _load_json(args.contract)
    ckpt = _load_json(args.checkpoint)

    desc_records = list(ckpt.get("desc_records", []))
    img_records = list(ckpt.get("img_records", []))
    done_sha = list(ckpt.get("done_sha", []))

    text_val_rows = _read_csv_if_exists(args.validation_dir / "validation_text_report.csv")
    img_val_rows = _read_csv_if_exists(args.validation_dir / "validation_image_report.csv")

    budget_cfg = contract.get("gemini_budget", {})
    env_max_raw = os.environ.get("REMEDIATION_MAX_GEMINI_CALLS", "").strip()
    if args.max_gemini_calls is not None:
        max_calls = max(0, int(args.max_gemini_calls))
    elif env_max_raw:
        max_calls = max(0, int(env_max_raw))
    else:
        max_calls = max(0, int(budget_cfg.get("default_max_calls_per_run", 0)))

    retry_delays = budget_cfg.get("retry_delays_sec", [5, 15])
    use_gemini_active = bool(args.use_gemini and max_calls > 0)
    gemini_caller = (
        BudgetedGeminiCaller(max_calls=max_calls, retry_delays=retry_delays)
        if use_gemini_active
        else None
    )

    pdf_sha_map = _build_pdf_sha_map(desc_records, args.pdf_dir)
    recrop_dir = (args.output_dir / "recrops") if (args.pdf_dir is not None and not args.dry_run) else None

    remediated_desc, text_actions, text_quar_idx = remediate_text_records(
        desc_records=desc_records,
        text_validation_rows=text_val_rows,
        contract=contract,
        pdf_dir=args.pdf_dir,
        gemini_caller=gemini_caller,
        gemini_model=args.gemini_model,
    )
    remediated_img, img_actions, img_quar_idx = remediate_image_records(
        img_records=img_records,
        image_validation_rows=img_val_rows,
        contract=contract,
        pdf_sha_to_path=pdf_sha_map,
        recrop_out_dir=recrop_dir,
        desc_records=desc_records,
    )

    all_actions = [*text_actions, *img_actions]
    clean_desc = [r for i, r in enumerate(remediated_desc) if i not in text_quar_idx]
    quar_desc = [remediated_desc[i] for i in sorted(text_quar_idx)]
    clean_img = [r for i, r in enumerate(remediated_img) if i not in img_quar_idx]
    quar_img = [remediated_img[i] for i in sorted(img_quar_idx)]

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "remediation_actions.csv", all_actions)

    gemini_calls_made = gemini_caller.calls_made if gemini_caller is not None else 0
    summary_md = render_remediation_summary(
        contract_version=str(contract.get("contract_version", "1.0.0")),
        actions=all_actions,
        text_quarantined=len(quar_desc),
        img_quarantined=len(quar_img),
        total_desc_out=len(clean_desc),
        total_img_out=len(clean_img),
        dry_run=args.dry_run,
        gemini_calls_made=gemini_calls_made,
        gemini_max_calls=max_calls,
        used_gemini=args.use_gemini,
    )
    (out_dir / "remediation_summary.md").write_text(summary_md, encoding="utf-8")

    if not args.dry_run:
        remediated_ckpt = {
            "done_sha": done_sha,
            "desc_records": clean_desc,
            "img_records": clean_img,
        }
        (out_dir / "checkpoint_vlm_remediated.json").write_text(
            json.dumps(remediated_ckpt, ensure_ascii=False), encoding="utf-8"
        )
        (out_dir / "quarantine_records.json").write_text(
            json.dumps({"desc_records": quar_desc, "img_records": quar_img}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    by_status = Counter(a["status"] for a in all_actions)
    print("=" * 68)
    print("RESUMO DA REMEDIAÇÃO (CONTRATO DE DATA QUALITY)")
    print("=" * 68)
    print(f"Modo:    {'DRY-RUN' if args.dry_run else 'APLICADO'}")
    print(f"Ações:   {dict(by_status)}")
    print(f"Gemini:  {gemini_calls_made} chamadas utilizadas")
    print(f"Saída:   {len(clean_desc)} descrições ({len(quar_desc)} em quarentena) | {len(clean_img)} recortes ({len(quar_img)} em quarentena)")
    print(f"Arquivos salvos em: {out_dir}")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
