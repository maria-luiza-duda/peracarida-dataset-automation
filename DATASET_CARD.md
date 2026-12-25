# DATASET CARD — Peracarida Multimodal Taxonomic Dataset

> **Status:** em construção — lote diário em execução via GitHub Actions; aguardando conclusão dos 523 PDFs, validação humana final do Golden Set e consolidação pós-triagem da revisão rápida no Rayyan.

## 1. Nome e Escopo

- **Nome:** Peracarida Multimodal Taxonomic Dataset
- **Escopo:** **523 PDFs taxonômicos** distribuídos em **5 ordens** de crustáceos Peracarida:
  - *Amphipoda*
  - *Cumacea*
  - *Isopoda*
  - *Mysida*
  - *Tanaidacea*
- **Catálogo mestre:** `master_index.csv` contendo `sha256`, `doi` e mapeamento taxonômico WoRMS.

## 2. Pipeline e Esquemas

- **Extração automatizada:** executada via GitHub Actions (`daily_vlm.yml` → `run_daily_batch.py`) usando **Gemini VLM** com schemas **Pydantic** validados.
- **Recortes de pranchas em 300 DPI (`peracarida_imagens_vlm.csv`):**
  - Vistas corporais principais: `lateral_body`, `dorsal_body` (além de `carapace_lateral`, `carapace_dorsal` e `scale_bar`).
  - Campos de rastreabilidade: `image_file`, `pdf_sha256`, `order_corrected`, `page_number`, `figure_number`, `label`, `panel_letter`, `species_name`, `specimen_provenance`, `box_2d_raw`, `confidence`.
- **Descrições morfológicas estruturadas (`peracarida_descricoes_vlm.csv`):**
  - **4 blocos descritivos macroscópicos:**
    1. `diagnosis_habitus`
    2. `carapace_cephalon`
    3. `thorax_pereon`
    4. `abdomen_pleon_telson`
  - **Metadados e medidas associados:** `body_length_mm` e indicador `scale_bar_present` (nos registros de prancha / schema `PlateDetectionResult`), além de `species_id`, `pdf_sha256`, `doi`, `order_corrected`, `specimen_provenance_text`, `cited_figure_numbers` e `geometric_cues_3d`.
- **Consolidação multimodal:** `peracarida_multimodal_binding_vlm.csv` e `peracarida_vlm_3d_ready.jsonl` cruzando descrições e recortes por `pdf_sha256` e `species_name`.

## 3. Trava de Proveniência

Na consolidação multimodal, cada par descrição ↔ imagem recebe a flag `provenance_guard_status`:

- **`SAFE_SINGLE_TYPE`:** texto e vistas corporais consistentes com um único espécime-tipo (`holotype`, `lectotype`, `neotype` ou `allotype`).
- **`CHECK_SPECIMEN_MIX`:** sinaliza potencial mistura de espécimes ou proveniência incompleta (ex.: combinação de **holótipo** e **parátipo**, como desenhos ortográficos do holótipo misturados com micrografias SEM de parátipo, conflito texto vs. imagem ou proveniência `unspecified`/`paratype`).

## 4. Protocolo de Validação (Golden Set)

- **Golden Set de 10 artigos:**
  - **3 artigos *few-shot* de calibração:** cobrindo *Amphipoda*, *Cumacea* e *Isopoda*.
  - **7 artigos de validação oficial sem vazamento**, sendo **4 *zero-shot*** em *Mysida* e *Tanaidacea* (mantidas estritamente fora do split *few-shot*).

## 5. Auditoria Técnica Preliminar (24/12/2026 — modo determinístico offline)

Avaliação executada sem consumo de cota Gemini via `validate_dataset_vlm.py` (verificação determinística de completude, consistência e geometria):

### Textos (`n = 1.170`)
- **Completude média:** `59,6%`
- **Distribuição de status:**
  - `PASS`: **504** (`43,1%`)
  - `REVIEW`: **311** (`26,6%`)
  - `FAIL`: **355** (`30,3%`)
- **Principais alertas:**
  - `MISSING_BODY_LENGTH`: **656**
  - Blocos ausentes: `thorax_pereon` (**468**), `abdomen_pleon_telson` (**437**), `carapace_cephalon` (**415**), `diagnosis_habitus` (**386**)
  - `POSSIBLE_APPENDIX_NOISE`: **87**

### Imagens (`n = 1.469`)
- **Score geométrico médio:** `99,2 / 100`
- **Distribuição de status:**
  - `PASS`: **1.394** (`94,9%`)
  - `REVIEW`: **75** (`5,1%`)
  - `FAIL`: **0** (`0,0%`)
- **Principais alertas:**
  - `MISSING_SPECIES_NAME`: **53**
  - `DUPLICATE_OR_OVERLAPPING_BOX`: **24**
  - `TINY_CROP_AREA`: **5**

## 6. Licenciamento e Direitos Autorais

- **Código:** **MIT License** no GitHub.
- **Metadados e JSONL:** **CC BY 4.0** (publicação planejada no **Zenodo** com DOI).
- **PDFs sob copyright:** **NÃO** são redistribuídos — apenas **DOIs** em `master_index.csv`, coordenadas **`box_2d_raw`** e o script reprodutível de recorte.
- **Recortes PNG:** disponibilizados abertamente **apenas** para o subconjunto **Open Access**.

## 7. Revisão Rápida (*Related Work*) — Status e Tabela Comparativa

Acompanhe o checklist completo em [`ACTIVITIES.md`](ACTIVITIES.md) e as contagens brutas das buscas em [`README.md`](README.md#related-work--rapid-review).

- **[Concluído]** 3 eixos temáticos definidos: (1) Extração de literatura taxonômica (`PDF → Dados`), (2) Segmentação de pranchas e datasets multimodais em biodiversidade, (3) Qualidade, Golden Sets e proveniência em acervos históricos.
- **[Concluído]** Strings booleanas adaptadas e executadas nas 4 bases (**Scopus**, **IEEE Xplore**, **Web of Science**, **ACM Digital Library**).
- **[Concluído]** Esboço da tabela comparativa (6 colunas) e estrutura de 5 parágrafos da seção de *Related Work*.
- **[Pendente]** Concluir deduplicação/triagem no Rayyan (`Peracarida Multimodal Dataset — Related Work`), selecionar 8–12 referências-chave (3–4 por eixo) e preencher a tabela comparativa abaixo.

### Tabela Comparativa (esboço — 6 colunas, pendente de preenchimento)

| Referência | Eixo | Fonte / Entrada | Método / Pipeline | Dataset / Golden Set | Proveniência / Limitação |
| :--- | :--- | :--- | :--- | :--- | :--- |
| *(preencher após triagem no Rayyan — 3–4 refs por eixo)* | — | — | — | — | — |
| **Peracarida Multimodal Taxonomic Dataset (este trabalho)** | Eixos 1–3 | 523 PDFs taxonômicos (5 ordens) | Gemini VLM + Pydantic + GitHub Actions | Golden Set 10 artigos (3 *few-shot* / 7 validação, 4 *zero-shot*) | Trava `SAFE_SINGLE_TYPE` vs. `CHECK_SPECIMEN_MIX` |
