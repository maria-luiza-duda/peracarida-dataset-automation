# Experimentos — Restrições VLM/LLM e Camada Epistêmica (`vlm_constraints`)

Esta pasta documenta a **Etapa 5A** (conversão de descrições taxonômicas em restrições JSON auditáveis) e a **Etapa 5B** (integração visual 3D com mapa de incerteza e seta NBV).

## O que pertence a esta pasta

- **Scripts:** `modulo_ia_vlm_restricoes.py`
- **Notebooks de apresentação:** `MorphoLab_AI_Apresentacao_Orientador_CIn_UFPE_v4.ipynb`
- **Artefatos JSON (amostras leves):** saídas com campos `superellipse_exponent_n`, `epistemic_bound_mm`, `provenance_guard` e `recommended_next_best_view_deg`

## Status Atual

- Protótipo validado em modo `--mock` (`superellipse_exponent_n: 4.0`, `epistemic_bound_mm: 0.20`, `recommended_next_best_view_deg: 47.5`).
- **Próximo passo (M3):** executar com dados reais de *C. capsa*, *C. guerragarciai* e amostra estratificada de Peracarida, medindo acerto das restrições e funcionamento de `SAFE_SINGLE_TYPE` vs. `CHECK_SPECIMEN_MIX`.
