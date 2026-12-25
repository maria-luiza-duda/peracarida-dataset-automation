# 05 — Arquitetura de Pipeline Contínuo (*Living Dataset*)

Este documento descreve a evolução do `peracarida-dataset-automation` para um fluxo contínuo, agendado e monitorado em **4 estágios encadeados** — mantendo o `daily_vlm.yml` atual funcionando normalmente até a conclusão dos **523 PDFs**.

```mermaid
flowchart LR
    S1["Estágio 1: Descoberta & Monitoramento\n(discover_new_papers.py)"] --> S2["Estágio 2: Ingestão Incremental\n(run_daily_batch.py)"]
    S2 --> S3["Estágio 3: Validação Automática\n(audit_dataset_vlm.py + validate_dataset_vlm.py)"]
    S3 --> S4["Estágio 4: Remediação por Contrato\n(remediate_dataset_vlm.py | v1.1.0)"]
    S4 --> A["Artifacts: audit_report.md,\nvalidation_* e remediation_*"]
```

## Estágios do Pipeline

| Estágio | Script Principal | Responsabilidade | Custo Gemini |
| :--- | :--- | :--- | :--- |
| **1. Descoberta & Monitoramento** | `discover_new_papers.py` | Consulta periódica por novas descrições das 5 ordens (Crossref) e re-checagem de artigos `paywall`/`unavailable` em `acquisition_catalog.csv` (Unpaywall) | **0** |
| **2. Ingestão Incremental** | `run_daily_batch.py` (`daily_vlm.yml`) | Deduplica por `pdf_sha256` / DOI via `master_index.csv` e extrai texto + recortes 300 DPI respeitando a cota diária Free Tier (`BATCH_SIZE=45`, checkpoint a cada 5 PDFs) | Free Tier (100% reservado a este estágio) |
| **3. Validação Automática** | `audit_dataset_vlm.py` + `validate_dataset_vlm.py` | Audita progresso, completude dos 4 blocos + `body_length_mm`, `box_2d_raw`, área relativa, sobreposição IoU e gera relatórios | **0** (modo offline padrão) |
| **4. Remediação por Contrato** | `remediate_dataset_vlm.py` | Aplica `data_quality_contract.json` (`v1.1.0`), gerando `checkpoint_vlm_remediated.json`, `quarantine_records.json` e `remediation_actions.csv` | **0** (`REMEDIATION_MAX_GEMINI_CALLS=0`, `DRY-RUN` enquanto houver extração pendente) |

## Concorrência e Segurança (`concurrency`)

No workflow [`.github/workflows/living_dataset_chain.yml`](../.github/workflows/living_dataset_chain.yml):

```yaml
concurrency:
  group: peracarida-vlm-checkpoint
  cancel-in-progress: false
```

- Impede que duas execuções acessem ou alterem `checkpoint_vlm.json` simultaneamente.
- `cancel-in-progress: false` garante que uma rodada já iniciada **não seja interrompida** no meio — a próxima aguarda em fila.

## Triggers do Workflow Encadeado

1. **`schedule` (semanal):** `0 12 * * 0` (domingo às 12:00 UTC, afastado do lote diário das 09:00 UTC). Para mudar para mensal, use `0 12 1 * *`.
2. **`workflow_dispatch` (manual):** permite rodar com inputs opcionais (`dry_run`, `run_discovery`, `max_recheck`).
3. **`workflow_run` (encadeado):** dispara automaticamente após a conclusão de `Daily Peracarida VLM Batch` — rodando sempre os Estágios 3 e 4 com **0 chamadas Gemini** e `DRY-RUN` por padrão enquanto os 523 PDFs ainda estão sendo processados.

## Transição após concluir os 523 PDFs

1. Arquivar os notebooks originais em `00_acquisition_crawlers/` e rodar `export_attrition_table.py` para gerar a **Table 1**.
2. Configurar o secret opcional `UNPAYWALL_EMAIL` no GitHub para habilitar re-checagem automática de artigos `paywall_non_oa`.
3. Alterar `dry_run` de `true` para `false` no Estágio 4 quando desejar gerar `checkpoint_vlm_remediated.json` oficial após revisão da quarentena.
4. Manter `REMEDIATION_MAX_GEMINI_CALLS=0` durante qualquer lote ativo de extração; liberar chamadas pontuais apenas em rodadas dedicadas.
