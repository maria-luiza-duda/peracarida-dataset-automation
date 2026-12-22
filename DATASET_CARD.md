# DATASET CARD — Peracarida Multimodal Dataset

> **Status:** em construção (rascunho inicial — aguardando conclusão dos 523 PDFs, validação humana do Golden Set e preenchimento final após a Revisão Rápida no Rayyan).

## 1. Visão Geral

- **Nome:** Peracarida Multimodal Dataset
- **Domínio:** literatura taxonômica científica (descrições morfológicas macroscópicas + recortes de pranchas científicas em vista lateral/dorsal e barra de escala)
- **Ordens cobertas (5):** `Amphipoda`, `Cumacea`, `Isopoda`, `Mysida`, `Tanaidacea`
- **Pipeline de extração:** `run_daily_batch.py` (GitHub Actions diário, conectado ao Google Drive em `_dataset_vlm/`)
- **Auditoria e leitura:** `audit_dataset_vlm.py`, `dataloader_vlm.py`, `export_csv_excel.py`

## 2. Estado Atual do Acervo (verificado em 2026-12-22)

- **PDFs Open Access processados:** `189/523` concluídos (`334` pendentes, `36,1%`)
- **Registros de espécies extraídos:** `753` (`642` pares únicos `pdf_sha256` + espécie)
- **Recortes de imagem detectados:** `1101`
- **Protocolo Golden Set (3-shot / 7-shot zero-shot):** 10 arquivos `rascunho_extracao.json` em `_golden_set/` para validação humana (`approved_by_human: true`), mantendo *Mysida* e *Tanaidacea* fora do split `few_shot`.

## 3. Esquema e Guarda de Proveniência

- **Descrições (`peracarida_descricoes_vlm.csv`):** 19 colunas planas incluindo os 4 blocos macroscópicos (`diagnosis_habitus`, `carapace_cephalon`, `thorax_pereon`, `abdomen_pleon_telson`), `body_length_mm`, `specimen_provenance_text`, `cited_figure_numbers` e `geometric_cues_3d`.
- **Imagens (`peracarida_imagens_vlm.csv`):** `image_file`, `pdf_sha256`, `order_corrected`, `page_number`, `figure_number`, `label` (`lateral_body`, `dorsal_body`, `carapace_lateral`, `carapace_dorsal`, `scale_bar`), `panel_letter`, `species_name`, `specimen_provenance`, `box_2d_raw`, `confidence`.
- **Consolidação multimodal (`peracarida_multimodal_binding_vlm.csv` e `peracarida_vlm_3d_ready.jsonl`):**
  - `SAFE_SINGLE_TYPE`: texto e vistas corporais consistentes com um único tipo de espécime (`holotype`, `lectotype`, `neotype`, `allotype`).
  - `CHECK_SPECIMEN_MIX`: mistura de proveniência (ex.: `holotype` + `paratype`), conflito texto vs. imagem ou proveniência `unspecified`/`paratype`.

## 4. Licenciamento, Privacidade e Publicação Planejada

- **Código:** MIT / Apache 2.0 (GitHub).
- **Metadados e JSONL:** CC BY 4.0 (Zenodo com DOI e Hugging Face).
- **PDFs sob copyright / paywall (incluindo Portal CAPES):** nunca redistribuir; manter apenas DOIs/referências. Não enviar PDFs fechados a APIs Free Tier que utilizem dados para treinamento.
- **Recortes `.png`:** redistribuir apenas de artigos Open Access (CC BY); para o restante, manter coordenadas `box_2d_raw` + script reprodutível.

## 5. Revisão Rápida (*Related Work*) — Status e Tabela Comparativa

Acompanhe o checklist completo em [`ACTIVITIES.md`](ACTIVITIES.md).

- **[Concluído]** 3 eixos temáticos definidos: (1) Extração de literatura taxonômica (`PDF → Dados`), (2) Segmentação de pranchas e datasets multimodais em biodiversidade, (3) Qualidade, Golden Sets e proveniência em acervos históricos.
- **[Concluído]** Strings booleanas adaptadas para **Scopus** (`TITLE-ABS-KEY`), **Web of Science** (`TS=`), **IEEE Xplore** (`All Metadata`) e **ACM Digital Library** (`Abstract`).
- **[Concluído]** Esboço da tabela comparativa (6 colunas) e estrutura de 5 parágrafos da seção de *Related Work*.
- **[Pendente]** Executar as buscas nas 4 bases e registrar data + contagem bruta por base/eixo.
- **[Pendente]** Criar projeto isolado no Rayyan (`Peracarida Multimodal Dataset — Related Work`), deduplicar e selecionar 8–12 referências-chave (3–4 por eixo) com labels `Eixo1_Extracao_PDF`, `Eixo2_Pranchas_Multimodais` e `Eixo3_Qualidade_Proveniência`.
- **[Pendente]** Auditar o `.bib` exportado do Rayyan contra o `.tex` (DOIs, chaves duplicadas, consistência) e preencher a tabela comparativa abaixo.

### Tabela Comparativa (esboço — 6 colunas, pendente de preenchimento)

| Referência | Eixo | Fonte / Entrada | Método / Pipeline | Dataset / Golden Set | Proveniência / Limitação |
| :--- | :--- | :--- | :--- | :--- | :--- |
| *(preencher após triagem no Rayyan — 3–4 refs por eixo)* | — | — | — | — | — |
| **Peracarida Multimodal Dataset (este trabalho)** | Eixos 1–3 | PDFs taxonômicos OA (5 ordens) | VLM/LLM + JSON auditável + GitHub Actions | Golden Set 3-shot / 7-shot zero-shot *(em validação)* | Trava `SAFE_SINGLE_TYPE` vs. `CHECK_SPECIMEN_MIX` |
