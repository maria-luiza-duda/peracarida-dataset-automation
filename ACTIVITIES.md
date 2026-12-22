# Registro de Atividades — `peracarida-dataset-automation`

Acompanhamento consolidado das frentes de documentação, revisão de literatura e dataset do repositório. Para o histórico detalhado de decisões técnicas e riscos, consulte [`docs/04_research_log.md`](docs/04_research_log.md).

## Revisão Rápida (Related Work) — Dataset Multimodal de Peracarida

*Atualizado em: 2026-12-22*

### Concluído
- [x] **Definição dos 3 eixos temáticos:**
  1. Extração de literatura taxonômica (`PDF → Dados`);
  2. Segmentação de pranchas e datasets multimodais em biodiversidade;
  3. Qualidade, Golden Sets e proveniência em acervos históricos.
- [x] **Strings de busca booleanas adaptadas** na sintaxe exata de:
  - **Scopus** (`TITLE-ABS-KEY`);
  - **Web of Science** (`TS=`);
  - **IEEE Xplore** (`All Metadata`);
  - **ACM Digital Library** (`Abstract`).
- [x] **Esboço da tabela comparativa (6 colunas)** e **estrutura de 5 parágrafos** da seção de *Related Work*.

### Pendente
- [ ] **Executar as buscas nas 4 bases** e registrar data + contagem bruta por base/eixo.
- [ ] **Criar projeto isolado no Rayyan** (`Peracarida Multimodal Dataset — Related Work`), deduplicar e selecionar **8–12 referências-chave (3–4 por eixo)** com as labels:
  - `Eixo1_Extracao_PDF`
  - `Eixo2_Pranchas_Multimodais`
  - `Eixo3_Qualidade_Proveniência`
- [ ] **Auditar o `.bib` exportado do Rayyan contra o `.tex`** (DOIs, chaves duplicadas, consistência) e preencher a tabela comparativa + [`DATASET_CARD.md`](DATASET_CARD.md).

---

## Registro de Execução das Buscas (a preencher)

| Base | Sintaxe | Eixo | Data da Busca | Contagem Bruta | Arquivo Exportado (`.ris`/`.bib`) |
| :--- | :--- | :--- | :--- | ---: | :--- |
| Scopus | `TITLE-ABS-KEY` | Eixo 1 / 2 / 3 | *pendente* | *pendente* | *pendente* |
| Web of Science | `TS=` | Eixo 1 / 2 / 3 | *pendente* | *pendente* | *pendente* |
| IEEE Xplore | `All Metadata` | Eixo 1 / 2 / 3 | *pendente* | *pendente* | *pendente* |
| ACM Digital Library | `Abstract` | Eixo 1 / 2 / 3 | *pendente* | *pendente* | *pendente* |
