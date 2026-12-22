# 04 — Research Log (Decisões, Riscos e Histórico)

Registro cronológico curto de decisões técnicas, auditorias e riscos em aberto.

## Decisões Registradas

| Data | Decisão / Marco | Contexto |
| :--- | :--- | :--- |
| 2026-12 | Isolamento do baseline heurístico (regex) em `_baseline_heuristico_regex_legado` | Notebooks 06/07 substituídos pelo pipeline VLM oficial em `_dataset_vlm/` |
| 2026-12 | Contraevidência empírica com Baseline B4 (TripoSR) | `capsa_B4_triposr (2).obj` gerou largura de `11,6%` do comprimento sem alerta de incerteza |
| 2026-12 | Separação de repositórios | `peracarida-dataset-automation` mantém o código do pipeline VLM; este repositório gerencia a tese, documentos, experimentos e issues |
| 2026-12-22 | Criação deste repositório privado (`tese-observabilidade-3d-cin-ufpe`) | Estrutura de documentação, 21 labels, 5 milestones e 20 issues para acompanhamento Pré-Qualificação → Defesa |
| 2026-12-22 | Ajuste anti-timeout no workflow de `peracarida-dataset-automation` | `python -u`, `timeout-minutes: 150`, lote de `30` PDFs e retry curto `(5s, 15s)` após `checkpoint_vlm.json` atingir `189/523` PDFs |
| 2026-12-22 | Documentação da Revisão Rápida (*Related Work*) — Dataset Multimodal de Peracarida | Criados `ACTIVITIES.md` e `DATASET_CARD.md`: 3 eixos, strings booleanas (Scopus, WoS, IEEE, ACM), esboço de tabela (6 colunas) e estrutura de 5 parágrafos concluídos; execução das buscas, triagem Rayyan (8–12 refs) e auditoria `.bib`/`.tex` pendentes |

## Riscos e Mitigações

| Risco | Impacto | Mitigação |
| :--- | :--- | :--- |
| Divergências `.tex` ↔ `.bib` (`n=28` vs. `n=34`, `petrescu2018cumacea`, *Descriptron*, *Liu et al. 2019*) | Bloqueador para qualificação (P0) | Issue de reconciliação completa antes da submissão |
| Etapa 5A ainda em modo `--mock` no protótipo | Objeção de banca sobre evidência real | Executar `modulo_ia_vlm_restricoes.py` com dados reais (Issue M3) |
| Cota diária / timeout Free Tier na API Gemini | Atraso nos 523 PDFs | Workflow ajustado para `30` PDFs, logs ao vivo (`-u`), retry `(5s, 15s)` e parada limpa em `429` |
| Upload individual de PNGs para Drive (`403` da Service Account) | Pasta `Tanaidacea/` vazia no Drive | Baixar artifacts `recortes-vlm-<n>` do GitHub Actions e descompactar manualmente |
| Envio de PDFs fechados (CAPES) para APIs Free Tier | Violação de licença/privacidade | Processar apenas localmente ou sob termos sem retenção/treino |
