# Reconstrução 3D Multimodal Consciente de Observabilidade (IA Híbrida / Neuro-Simbólica)

Repositório central de gerenciamento da tese de doutorado em **Ciência da Computação — CIn-UFPE** (template oficial `UFPEThesis.cls`).

> **Escopo:** repositório **privado** para coordenação da pesquisa (documentação, decisões, checklist Overleaf, organização de experimentos e quadro de issues/milestones). Nenhum PDF, recorte pesado, malha `.obj` grande ou credencial é versionado aqui.

## Visão Geral

- **Problema central:** *cegueira epistêmica* em reconstrução 3D a partir de vistas ortográficas esparsas — tanto métodos clássicos (ex.: Visual Hull com erro volumétrico de `-15,5%` em *Campylaspis capsa* mesmo com $\text{RMSE}_{2\text{D}} \approx 0$) quanto IA generativa 3D pura (ex.: TripoSR achatando a largura para `11,6%` do comprimento) falham em distinguir geometria observada, inferida por texto e não observável, produzindo alucinações silenciosas.
- **Solução proposta:** arquitetura híbrida neuro-simbólica em 4 estágios:
  `VLM/LLM → JSON auditável com trava provenance_guard → camada epistêmica 3D → malha calibrada + mapa espacial de incerteza + recomendação ativa de 3ª vista ótima / NBV (φ* = 47,5°)`
- **Fase atual:** **Pré-Qualificação** (alinhamento com o orientador, reconciliação documental e fechamento do documento de qualificação).

## Arquitetura do Projeto

```mermaid
flowchart LR
    A["Texto + Pranchas (PDFs OA)"] --> B["VLM/LLM (Etapa 5A)"]
    B --> C["JSON Auditável + provenance_guard"]
    C --> D["Camada Epistêmica 3D"]
    D --> E["Malha Calibrada (.obj)"]
    D --> F["Mapa Espacial de Incerteza"]
    D --> G["NBV Ativo (φ* = 47,5°)"]
```

## Links e Repositórios Relacionados

| Recurso | Finalidade | Link / Referência |
| :--- | :--- | :--- |
| **Repositório irmão (pipeline VLM)** | Automação diária via GitHub Actions para os 523 PDFs Open Access de Peracarida (conectado ao Google Drive) | [maria-luiza-duda/peracarida-dataset-automation](https://github.com/maria-luiza-duda/peracarida-dataset-automation) *(não duplicar código aqui)* |
| **Overleaf (`UFPEThesis.cls`)** | Escrita e compilação do documento de qualificação e tese | *(adicionar link privado do projeto Overleaf)* |
| **Google Drive (`_dataset_vlm/`)** | Armazenamento de PDFs, recortes `.png`, `checkpoint_vlm.json`, CSVs/JSONL e Golden Set | *(adicionar link da pasta privada no Drive)* |

## Recorte: Qualificação vs. Tese Final

| Dimensão | Qualificação (M1–M4) | Tese Final (M5) |
| :--- | :--- | :--- |
| **Objetivo** | Validar o problema de *cegueira epistêmica*, a arquitetura híbrida e a evidência piloto | Escalar e consolidar a contribuição científica completa (*MorphoLab AI*) |
| **Espécimes / Dados** | Piloto real calibrado (*C. capsa*, *C. guerragarciai*), peça CAD e Golden Set 3-shot / 7-shot | Escala multi-ordem nos 523 PDFs OA de Peracarida + eventual Data Paper |
| **IA Híbrida (Etapa 5A)** | Tirar o módulo VLM/LLM do modo `--mock` com dados reais e trava `provenance_guard` | Escala em hardware local e edição multimodal interativa |
| **Revisão da Literatura** | PRISMA-ScR auditável (reconciliado e deduplicado no Rayyan) | Revisão narrativa (*Related Work* / Data Paper) do dataset Peracarida |
| **Artefatos Públicos** | Documento de qualificação (`UFPEThesis.cls`) e apresentação ao orientador | Código aberto (MIT/Apache 2.0) e metadados/JSONL (CC BY 4.0) no Zenodo (DOI) / Hugging Face |

## Estrutura do Repositório

- `run_daily_batch.py`, `audit_dataset_vlm.py`, `dataloader_vlm.py`, `export_csv_excel.py`, `.github/workflows/daily_vlm.yml` — pipeline automatizado diário de extração VLM para os 523 PDFs Open Access de Peracarida.
- [`docs/`](docs/) — contexto da pesquisa, auditoria de proveniência, protocolo PRISMA-ScR, dataset Peracarida e diário de decisões.
- [`overleaf/`](overleaf/README.md) — checklist de sincronização dos arquivos `.tex`/`.bib` do projeto Overleaf (`UFPEThesis`).
- [`experiments/`](experiments/) — organização lógica de `synthetic_cad_nbv/`, `real_calibrated/`, `baseline_triposr/` e `vlm_constraints/`.
- [`scripts/`](scripts/README.md) — documentação dos scripts conhecidos e [`bootstrap_github_project.py`](scripts/bootstrap_github_project.py) para provisionar labels, milestones e issues via `gh` CLI.

## Como Gerenciar o Quadro no GitHub

Para criar ou atualizar labels, milestones e issues de forma idempotente (sem duplicatas):

```bash
python3 scripts/bootstrap_github_project.py
```

Consulte `--dry-run` para inspecionar o plano antes de aplicar.

## Related Work & Rapid Review

A documentação completa do dataset (escopo, esquemas Pydantic, trava de proveniência, protocolo Golden Set, auditoria técnica preliminar de 24/12/2026 e licenciamento) está em [`DATASET_CARD.md`](DATASET_CARD.md).

Contagens brutas da busca nos 3 eixos temáticos (**E1:** extração PDF→dados; **E2:** segmentação de pranchas e datasets multimodais; **E3:** qualidade, Golden Sets e proveniência):

| Base | E1 | E2 | E3 |
| :--- | ---: | ---: | ---: |
| **Scopus** | 15 | 17 | 14 |
| **IEEE Xplore** | 9 | 0 | 6 |
| **Web of Science** | 8 | 12 | 15 |
| **ACM Digital Library** | 2 | 0 | 1 |
