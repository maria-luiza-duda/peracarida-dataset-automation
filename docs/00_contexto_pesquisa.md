# 00 — Contexto da Pesquisa

## Identificação

- **Título:** Reconstrução 3D Multimodal Consciente de Observabilidade (IA Híbrida / Neuro-Simbólica)
- **Programa:** Doutorado em Ciência da Computação — CIn-UFPE
- **Template oficial:** `UFPEThesis.cls`
- **Fase atual:** Pré-Qualificação

## Problema Central: *Cegueira Epistêmica*

Na reconstrução 3D a partir de vistas ortográficas esparsas (como pranchas científicas em vista lateral e dorsal), diferentes famílias de métodos sofrem de **cegueira epistêmica**:

- **Métodos clássicos de reconstrução por silhueta (ex.: Visual Hull / E02):** mesmo atingindo $\text{RMSE}_{2\text{D}} \approx 0$, apresentam erro volumétrico relevante por regiões ocluídas/não observadas (`-15,5%` em *C. capsa* e `-6,0%` em *C. guerragarciai*).
- **IA generativa 3D pura (ex.: TripoSR / Baseline B4):** produz malhas visualmente plausíveis, mas colapsa dimensões não observadas sem sinalizar incerteza (em *C. capsa*, a largura foi achatada para **11,6%** do comprimento).

Em ambos os casos, o sistema não distingue o que foi **observado** na imagem, o que foi **inferido** a partir de texto e o que é **não observável**, gerando alucinações silenciosas.

## Hipóteses de Pesquisa (H1–H3)

> *Preencher/refinar a redação formal final de H1–H3 conforme versão consolidada no documento Overleaf (`UFPEThesis`).*

- **H1 (Observabilidade e Proveniência):** Explicitar a separação entre geometria observada, inferida por restrições textuais e não observável (com trava `provenance_guard`) reduz alucinações silenciosas em reconstrução 3D esparsa.
- **H2 (Restrições Neuro-Simbólicas):** Injetar restrições geométricas extraídas por VLM/LLM em formato JSON auditável melhora a reconstrução frente a baselines puramente geométricos e puramente generativos.
- **H3 (Aquisição Ativa / NBV):** A recomendação ativa de uma 3ª vista ótima ($\phi^*$) guiada por incerteza epistêmica reduz o erro geométrico 3D e o volume de ambiguidade em comparação com escolhas arbitrárias.

## Arquitetura Proposta (4 Estágios)

1. **Extração Multimodal (VLM/LLM — Etapa 5A):** lê texto taxonômico e pranchas científicas e gera JSON auditável (`superellipse_exponent_n`, `epistemic_bound_mm`, `provenance_guard`, `recommended_next_best_view_deg`).
2. **Guarda de Proveniência (`provenance_guard`):** valida consistência entre texto e recortes visuais (`SAFE_SINGLE_TYPE` vs. `CHECK_SPECIMEN_MIX`).
3. **Camada Epistêmica 3D (Etapa 5B):** gera malha calibrada, estima hipóteses plausíveis e projeta o mapa espacial de incerteza.
4. **Recomendação Ativa de Vista (NBV):** determina o ângulo ótimo $\phi^*$ maximizando `ig_total = 0.35 * var_sil_norm + 0.65 * sulcus_vis_norm`.

## Métricas-Chave Registradas

| Experimento / Evidência | Métrica | Resultado |
| :--- | :--- | :--- |
| Benchmark sintético (*C. capsa*) | Queda no Chamfer 3D (E01–E04) | `70,6%–80%` |
| Peça CAD sintética | Queda no Chamfer 3D | `83,7%` |
| Incerteza calibrada | PICP (15 hipóteses plausíveis) | `≈ 100%` |
| Próxima Melhor Vista (NBV) | Ângulo ótimo $\phi^*$ | `47,0°–47,5°` *(padronizar notação na qualificação)* |
| Visual Hull real (*C. capsa*, E02) | Erro volumétrico ($\text{RMSE}_{2\text{D}} \approx 0$) | `-15,5%` |
| Visual Hull real (*C. guerragarciai*, E02) | Erro volumétrico ($\text{RMSE}_{2\text{D}} \approx 0$) | `-6,0%` |
| Baseline B4 (TripoSR, *C. capsa*) | Largura relativa ao comprimento | `11,6%` (sem alerta de incerteza) |

## Referências de Escopo Mentionadas no Projeto

- Kendall & Gal (2017) — incerteza epistêmica/aleatória em visão computacional.
- Tochilkin et al. (2024) — TripoSR.
- Petrescu (2018) — prancha fonte de *C. guerragarciai* (Fig. 14).
