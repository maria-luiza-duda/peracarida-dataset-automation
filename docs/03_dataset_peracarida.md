# 03 — Dataset Multimodal Peracarida

A gestão de código de extração do dataset **não** é duplicada neste repositório. Toda a automação diária via GitHub Actions vive no repositório irmão:

- **Repositório de automação:** [maria-luiza-duda/peracarida-dataset-automation](https://github.com/maria-luiza-duda/peracarida-dataset-automation)

## Escopo Taxonômico (5 Ordens)

1. `Amphipoda`
2. `Cumacea`
3. `Isopoda`
4. `Mysida`
5. `Tanaidacea`

## Status do Processamento (523 PDFs Open Access)

- **Baseline documentado no plano inicial:** `166/523` PDFs concluídos (`357` restantes).
- **Última auditoria verificada no `checkpoint_vlm.json` do Drive (`2026-12-22`):** `189/523` PDFs concluídos (`334` pendentes, `36,1%`), `753` registros de espécies (`642` únicos por PDF) e `1101` recortes.
- **Legado isolado:** notebooks 06/07 e pastas `_dataset_descricoes`, `_dataset_imagens`, `_dataset_imagens_clean` e `_dataset_binding` foram isolados em `_baseline_heuristico_regex_legado`. Pipeline oficial em `_dataset_vlm/`.

## Protocolo Golden Set (3-shot / 7-shot zero-shot)

- 10 arquivos `rascunho_extracao.json` em `_golden_set/` para revisão humana (`approved_by_human: true`).
- **Regra contra vazamento de dados:** zero exemplos de *Mysida* e *Tanaidacea* no split `few_shot` (mantê-las como teste zero-shot).
- Saída para banca: `tabela_banca_vlm_3x7.tex`.

## Políticas de Licenciamento, Privacidade e Publicação

- **Código:** MIT / Apache 2.0 no GitHub.
- **Metadados e JSONL:** CC BY 4.0 no Zenodo (com DOI) e Hugging Face.
- **PDFs sob copyright / paywall (incluindo Portal CAPES / `worms_pendentes_pos_busca_web.csv`):**
  - **Nunca** publicar os PDFs — manter apenas DOIs/referências.
  - **Não** enviar PDFs fechados obtidos via CAPES para APIs Free Tier que usem dados para treino.
- **Recortes `.png`:** publicar apenas de artigos Open Access (CC BY); para o restante, manter coordenadas `box_2d_raw` + script reprodutível.
