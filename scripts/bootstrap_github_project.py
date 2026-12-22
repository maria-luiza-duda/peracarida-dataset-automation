#!/usr/bin/env python3
"""Provisiona de forma idempotente labels, milestones e issues da tese no GitHub.

Usa exclusivamente a biblioteca padrão do Python e o CLI oficial ``gh``.
Pode ser executado múltiplas vezes sem duplicar labels, milestones ou issues.

Exemplos de uso:
    python3 scripts/bootstrap_github_project.py --dry-run
    python3 scripts/bootstrap_github_project.py
    python3 scripts/bootstrap_github_project.py --repo maria-luiza-duda/tese-observabilidade-3d-cin-ufpe
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from typing import Dict, List, Optional, Sequence, Tuple

DEFAULT_REPO = "maria-luiza-duda/peracarida-dataset-automation"

# ==============================================================================
# LABELS (21)
# ==============================================================================
LABELS: List[Tuple[str, str, str]] = [
    # Tipo
    ("type:research", "1D76DB", "Pesquisa, revisão de literatura e alinhamento metodológico"),
    ("type:experiment", "5319E7", "Experimentos computacionais, benchmarks e validação"),
    ("type:dataset", "0E8A16", "Construção, curadoria, auditoria e publicação de datasets"),
    ("type:writing", "006B75", "Redação, síntese executiva, artigos e capítulos LaTeX"),
    ("type:audit", "D93F0B", "Auditorias de consistência, proveniência e revisão crítica"),
    ("type:infra", "BFD4F2", "Automação, workflows GitHub Actions e infraestrutura"),
    # Status
    ("status:done", "0E8A16", "Tarefa concluída"),
    ("status:in-progress", "FBCA04", "Tarefa em andamento"),
    ("status:todo", "C2E0C6", "Tarefa pendente / pronta para iniciar"),
    ("status:blocked", "B60205", "Tarefa bloqueada por dependência externa"),
    ("status:deferred-thesis", "D4C5F9", "Adiada para a fase pós-qualificação / tese final"),
    # Eixo / Frente
    ("area:prisma-scr", "0052CC", "Revisão de escopo PRISMA-ScR"),
    ("area:qualificacao", "F9D0C4", "Documento, apresentação e banca de qualificação CIn-UFPE"),
    ("area:vlm-llm", "A2EEEF", "Extração multimodal com VLM/LLM e restrições JSON"),
    ("area:geometry-3d", "7057FF", "Reconstrução 3D, incerteza epistêmica e NBV"),
    ("area:peracarida", "2EA44F", "Acervo e dataset multimodal de Peracarida"),
    ("area:provenance", "E99695", "Proveniência de espécimes-tipo e anomalias editoriais"),
    # Prioridade
    ("prio:P0-blocker", "B60205", "Prioridade P0 — bloqueador imediato"),
    ("prio:P1-high", "D93F0B", "Prioridade P1 — alta"),
    ("prio:P2-medium", "FBCA04", "Prioridade P2 — média"),
    ("prio:P3-low", "0E8A16", "Prioridade P3 — baixa"),
]

# ==============================================================================
# MILESTONES (5)
# ==============================================================================
MILESTONES: List[Tuple[str, str]] = [
    (
        "M1 — Fechamento Pré-Qualificação & Alinhamento Orientador",
        "Auditoria de proveniência, consistência .tex/.bib, PDF executivo v3 e notebook de apresentação v4.",
    ),
    (
        "M2 — Revisão de Escopo PRISMA-ScR (Auditável)",
        "Reconciliação n=28 vs. n=34, busca real nas 4 bases, deduplicação e triagem no Rayyan.",
    ),
    (
        "M3 — Pipeline de IA Híbrida (Etapa 5A Real + Dataset Peracarida)",
        "Concluir 523 PDFs no GitHub Actions, validar Golden Set 3/7 e tirar Etapa 5A do modo --mock.",
    ),
    (
        "M4 — Escrita e Submissão da Qualificação (CIn-UFPE)",
        "Adaptar ao UFPEThesis.cls, compilar no Overleaf e revisar objeções de banca.",
    ),
    (
        "M5 — Tese Final (Pós-Qualificação / Defesa)",
        "Escala multi-ordem Peracarida, Data Paper / Related Work, release Zenodo com DOI e edição multimodal interativa.",
    ),
]

# ==============================================================================
# ISSUES (20: 7 concluídas + 13 abertas)
# ==============================================================================
ISSUES: List[Dict[str, object]] = [
    # --- Concluídas (status:done + fechar após criar) ---
    {
        "title": "[M1] Auditoria de proveniência dos espécimes piloto (C. capsa e C. guerragarciai)",
        "milestone": MILESTONES[0][0],
        "labels": ["type:audit", "area:provenance", "status:done"],
        "close": True,
        "body": """### Contexto
Separação explícita de proveniência entre espécimes-tipo e registro de anomalias editoriais nos casos piloto.

### O que foi concluído
- ***Campylaspis capsa*:** holótipo `MOUFPE 21052` (Fig. 5A/B) separado do parátipo SEM `MOUFPE 21051` (Fig. 7).
- ***Campylaspis guerragarciai*:** parátipo `AM P.88257` com registro da inversão editorial entre os rótulos B e C na Fig. 14 de Petrescu (2018).
- Documentação espelhada em `docs/01_auditoria_proveniencia.md`.

### Critérios de aceite
- [x] Proveniência do holótipo vs. parátipo registrada explicitamente para *C. capsa*.
- [x] Inversão editorial B/C da Fig. 14 registrada para *C. guerragarciai*.
""",
    },
    {
        "title": "[M1] Benchmark sintético, peça CAD e cálculo NBV (φ*)",
        "milestone": MILESTONES[0][0],
        "labels": ["type:experiment", "area:geometry-3d", "status:done"],
        "close": True,
        "body": """### Contexto
Execução dos experimentos sintéticos e CAD (`E01`–`E04`) para validar redução de erro 3D e seleção ativa de Próxima Melhor Vista (NBV).

### Resultados registrados
- Queda de **70,6%–80%** no Chamfer 3D em *C. capsa*.
- Queda de **83,7%** no Chamfer 3D na peça CAD.
- **PICP ≈ 100%** com 15 hipóteses plausíveis.
- Ângulo ótimo NBV: **$\\phi^* = 47{,}0^\\circ\\text{--}47{,}5^\\circ$** (maximização de `ig_total = 0.35 * var_sil_norm + 0.65 * sulcus_vis_norm`).

### Critérios de aceite
- [x] Benchmark E01–E04 executado em *C. capsa* e peça CAD.
- [x] Incerteza calibrada e curva de `ig_total` avaliadas.
""",
    },
    {
        "title": "[M1] Experimentos reais calibrados (C. capsa e C. guerragarciai)",
        "milestone": MILESTONES[0][0],
        "labels": ["type:experiment", "area:geometry-3d", "status:done"],
        "close": True,
        "body": """### Contexto
Avaliação empírica em espécimes reais calibrados evidenciando a *cegueira epistêmica* do Visual Hull (`E02`).

### Resultados registrados
- Erro volumétrico real no Visual Hull (`E02`) de **`-15,5%`** em *C. capsa* e **`-6,0%`** em *C. guerragarciai* mesmo sob $\\text{RMSE}_{2\\text{D}} \\approx 0$.
- Malhas geradas (mantidas no Google Drive): `capsa_real_E03_box.obj` ($n = 4{,}0$) e *C. guerragarciai* ($n = 2{,}4$).

### Critérios de aceite
- [x] Reconstrução calibrada executada nas duas espécies piloto.
- [x] Erro volumétrico sob $\\text{RMSE}_{2\\text{D}} \\approx 0$ quantificado.
""",
    },
    {
        "title": "[M1] Contraevidência empírica — Baseline B4 (TripoSR)",
        "milestone": MILESTONES[0][0],
        "labels": ["type:experiment", "area:geometry-3d", "status:done"],
        "close": True,
        "body": """### Contexto
Baseline generativo 3D puro (TripoSR — Tochilkin et al., 2024) executado como contraevidência empírica.

### Resultados registrados
- Malha real `capsa_B4_triposr (2).obj` gerada em GPU T4 no Google Colab.
- Colapso de profundidade: largura achatada para **11,6%** do comprimento, sem alerta de incerteza epistêmica.

### Critérios de aceite
- [x] Malha B4 gerada em GPU T4 e inspecionada.
- [x] Achatamento de largura quantificado em 11,6% do comprimento.
""",
    },
    {
        "title": "[M1] Protótipo do módulo VLM/LLM (Etapa 5A em modo mock) e integração visual (Etapa 5B)",
        "milestone": MILESTONES[0][0],
        "labels": ["type:experiment", "area:vlm-llm", "status:done"],
        "close": True,
        "body": """### Contexto
Validação ponta a ponta do fluxo neuro-simbólico em protótipo antes da execução com API/modelo real em M3.

### O que foi concluído
- `modulo_ia_vlm_restricoes.py` e Notebook v4 (`MorphoLab_AI_Apresentacao_Orientador_CIn_UFPE_v4.ipynb`).
- Conversão de descrição taxonômica em JSON (`superellipse_exponent_n: 4.0`, `epistemic_bound_mm: 0.20`, `provenance_guard`, `recommended_next_best_view_deg: 47.5`).
- Projeção do mapa de incerteza e seta NBV em 3D (Etapa 5B).

### Critérios de aceite
- [x] JSON auditável gerado no protótipo `--mock`.
- [x] Visualização 3D do mapa de incerteza + seta NBV integrada no Notebook v4.
""",
    },
    {
        "title": "[M1] Resumo executivo v2/v3 para orientador (PDF 3 páginas)",
        "milestone": MILESTONES[0][0],
        "labels": ["type:writing", "area:qualificacao", "status:done"],
        "close": True,
        "body": """### Contexto
Material sintético de alinhamento para a reunião de pré-qualificação com o orientador.

### O que foi concluído
- `resumo_orientador_qualificacao_v2.pdf` gerado com imagens embutidas em Base64 (PRISMA-ScR `n = 34`, Blocos 1–5, Figura 1 comparada e Figura 2 arquitetura neuro-simbólica).

### Critérios de aceite
- [x] PDF executivo de 3 páginas gerado com figuras embutidas.
""",
    },
    {
        "title": "[M3] Isolamento do baseline heurístico legado (regex) e migração para pipeline VLM",
        "milestone": MILESTONES[2][0],
        "labels": ["type:dataset", "area:peracarida", "status:done"],
        "close": True,
        "body": """### Contexto
Separação limpa entre os experimentos iniciais baseados em heurística/regex e o pipeline multimodal oficial baseado em VLM.

### O que foi concluído
- Notebooks 06/07 e pastas `_dataset_descricoes`, `_dataset_imagens`, `_dataset_imagens_clean` e `_dataset_binding` isolados em `_baseline_heuristico_regex_legado`.
- Pipeline oficial criado em `_dataset_vlm/` com automação via GitHub Actions em [maria-luiza-duda/peracarida-dataset-automation](https://github.com/maria-luiza-duda/peracarida-dataset-automation).

### Critérios de aceite
- [x] Artefatos legados isolados em `_baseline_heuristico_regex_legado`.
- [x] Pipeline oficial ativo em `_dataset_vlm/` via repositório irmão.
""",
    },
    # --- Abertas / Em andamento ---
    {
        "title": "[M1] Reconciliar divergências entre .tex, .bib, CSVs e Rayyan (n=28 vs. n=34 e referências contaminadas)",
        "milestone": MILESTONES[0][0],
        "labels": ["type:audit", "area:prisma-scr", "area:qualificacao", "status:todo", "prio:P0-blocker"],
        "close": False,
        "body": """### Objetivo
Eliminar todas as inconsistências numéricas e bibliográficas antes da reunião e submissão da qualificação.

### Critérios de aceite
- [ ] Unificar todas as menções antigas de `n = 28` vs. `n = 34` (incluindo `prisma_scr_fluxograma.png`, `capitulo_revisao_escopo_cin.tex`, `referencias_revisao_escopo.bib` e arquivos `.ris`).
- [ ] Corrigir `petrescu2018cumacea` (SR28 misturando *Petrescu 2018* com *Duda et al.* na mesma chave/DOI).
- [ ] Verificar e unificar ano/chave de *Descriptron* (`sun2019descriptron` vs. `vandam2025descriptron`) e *Liu et al. 2019* (`liu2019soft` vs. `liu2019learning`).
- [ ] Preencher DOIs ausentes e confirmar se há citações `\\cite{...}` sem entrada no `.bib`.
- [ ] Padronizar notação de $\\phi^*$ (`47,5°` vs. `47,0°–47,5°`).
""",
    },
    {
        "title": "[M1] Reunião de validação de escopo com o orientador",
        "milestone": MILESTONES[0][0],
        "labels": ["type:research", "area:qualificacao", "status:todo", "prio:P0-blocker"],
        "close": False,
        "body": """### Objetivo
Validar formalmente o recorte da qualificação e alinhar próximos passos com o orientador.

### Pauta
- Apresentar `resumo_orientador_qualificacao_v2.pdf` + Colab v4 (**sem** rodar TripoSR ao vivo).
- Confirmar formalmente o recorte **Qualificação vs. Tese Final**.
- Confirmar regras do CIn-UFPE sobre declaração de uso de IA generativa.

### Critérios de aceite
- [ ] Escopo Qualificação vs. Tese Final formalizado.
- [ ] Diretriz de declaração de uso de IA generativa registrada em `docs/04_research_log.md`.
""",
    },
    {
        "title": "[M2] Executar as 4 strings de busca PRISMA-ScR nas bases e deduplicar no Rayyan",
        "milestone": MILESTONES[1][0],
        "labels": ["type:research", "area:prisma-scr", "status:todo", "prio:P1-high"],
        "close": False,
        "body": """### Objetivo
Tornar a revisão de escopo PRISMA-ScR totalmente reproduzível e auditável nas 4 bases científicas.

### Escopo
- Executar `E1`–`E4` em **Scopus**, **Web of Science**, **IEEE Xplore** e **ACM Digital Library**.
- Criar projeto **novo e separado** no Rayyan (não misturar com a triagem 2D OACBM de 500 registros).
- Importar `.ris` + sementes, rodar *Detect Duplicates*, registrar contagem bruta por base e atualizar o fluxograma PRISMA-ScR.

### Critérios de aceite
- [ ] Exportações `.ris` e contagens brutas das 4 bases registradas.
- [ ] Deduplicação concluída no projeto dedicado do Rayyan.
- [ ] Fluxograma PRISMA-ScR atualizado e consistente com `docs/02_revisao_escopo_prisma_scr.md`.
""",
    },
    {
        "title": "[M3] Concluir processamento dos 523 PDFs no peracarida-dataset-automation (357 restantes)",
        "milestone": MILESTONES[2][0],
        "labels": ["type:dataset", "area:peracarida", "type:infra", "status:in-progress", "prio:P1-high"],
        "close": False,
        "body": """### Objetivo
Acompanhar e concluir o processamento dos 523 PDFs Open Access no repositório irmão [maria-luiza-duda/peracarida-dataset-automation](https://github.com/maria-luiza-duda/peracarida-dataset-automation).

### Estado atual
- Baseline do plano inicial: **166/523** PDFs concluídos (**357** restantes).
- Última auditoria verificada no `checkpoint_vlm.json` do Drive (`2026-12-22`): **189/523** PDFs concluídos (**334** pendentes, `36,1%`).
- Ajustes anti-timeout já aplicados no workflow (`python -u`, `timeout-minutes: 150`, lote de `30` PDFs, retry `503` curto `5s/15s`, parada limpa em `429`).

### Critérios de aceite
- [ ] 523/523 PDFs concluídos em `checkpoint_vlm.json`.
- [ ] Cota diária Free Tier (reset 08:00 UTC) acompanhada ou ativação do Paid Tier avaliada.
""",
    },
    {
        "title": "[M3] Corrigir estrutura de colunas do peracarida_descricoes_vlm.csv e organizar imagens de Tanaidacea",
        "milestone": MILESTONES[2][0],
        "labels": ["type:dataset", "area:peracarida", "status:todo", "prio:P1-high"],
        "close": False,
        "body": """### Objetivo
Garantir legibilidade tabular no Excel em português e completar a pasta de recortes de *Tanaidacea* no Google Drive.

### Critérios de aceite
- [ ] Garantir que cada campo de `peracarida_descricoes_vlm.csv` seja uma coluna separada (sem JSON aninhado em célula única) e adicionar exportação `utf-8-sig` com delimitador `;` *(nota: `pd.json_normalize` e `export_csv_excel.py` já foram enviados ao repositório irmão — falta validar na próxima execução real e no Excel)*.
- [ ] Baixar os Artifacts `recortes-vlm-<n>` do GitHub Actions e descompactar em `_dataset_vlm/imagens/Tanaidacea/` (vazia no Drive devido ao desativamento de upload individual por erro `403` da Service Account).
""",
    },
    {
        "title": "[M3] Consolidar auditoria dos PDFs prontos e validação do Golden Set (3-shot / 7-shot zero-shot)",
        "milestone": MILESTONES[2][0],
        "labels": ["type:audit", "area:peracarida", "area:vlm-llm", "status:todo", "prio:P1-high"],
        "close": False,
        "body": """### Objetivo
Auditar completude das descrições por ordem e validar manualmente o Golden Set sem vazamento de dados.

### Critérios de aceite
- [ ] Executar `audit_dataset_vlm.py` (no repositório irmão) para checar completude dos 4 blocos macroscópicos (`diagnosis_habitus`, `carapace_cephalon`, `thorax_pereon`, `abdomen_pleon_telson`) e `body_length_mm` por ordem.
- [ ] Revisar manualmente os 10 `rascunho_extracao.json` do `_golden_set/` (`approved_by_human: true`).
- [ ] Garantir zero vazamento de *Mysida* e *Tanaidacea* no split `few_shot`.
- [ ] Gerar `tabela_banca_vlm_3x7.tex`.
""",
    },
    {
        "title": "[M3] Tirar a Etapa 5A (módulo VLM/LLM) do modo --mock com dados reais",
        "milestone": MILESTONES[2][0],
        "labels": ["type:experiment", "area:vlm-llm", "status:todo", "prio:P1-high"],
        "close": False,
        "body": """### Objetivo
Substituir os resultados simulados (`--mock`) da Etapa 5A por inferência real com API ou modelo open-source local.

### Critérios de aceite
- [ ] Executar `modulo_ia_vlm_restricoes.py` com Gemini API (ou modelo open-source local após chegada do hardware) em dados reais de *C. capsa*, *C. guerragarciai* e amostra estratificada de Peracarida.
- [ ] Medir acerto das restrições JSON geradas.
- [ ] Validar funcionamento da trava `SAFE_SINGLE_TYPE` vs. `CHECK_SPECIMEN_MIX`.
""",
    },
    {
        "title": "[M4] Adaptar main.tex e capítulos ao template oficial UFPEThesis.cls no Overleaf",
        "milestone": MILESTONES[3][0],
        "labels": ["type:writing", "area:qualificacao", "status:todo", "prio:P1-high"],
        "close": False,
        "body": """### Objetivo
Consolidar e compilar o documento oficial de qualificação no padrão do CIn-UFPE.

### Critérios de aceite
- [ ] Subir `qualificacao_cin_ufpe_pacote_overleaf.zip` no Overleaf.
- [ ] Integrar macros oficiais de `UFPEThesis.cls` (capa, folha de rosto, ficha catalográfica).
- [ ] Remover qualquer menção a `--mock` ou pendência `TODO`.
- [ ] Gerar PDF final compilado sem erros ou citações indefinidas.
""",
    },
    {
        "title": "[M4] Simular revisão crítica de banca CIn-UFPE (MVP de 2 agentes / checklist)",
        "milestone": MILESTONES[3][0],
        "labels": ["type:audit", "area:qualificacao", "status:todo", "prio:P2-medium"],
        "close": False,
        "body": """### Objetivo
Revisar os 4 capítulos e o notebook v4 sob ótica de avaliador de IA / Visão Computacional antes do depósito.

### Pontos obrigatórios
- Justificativa clara de **PCC vs. PICO** na revisão de escopo.
- Enquadramento da contribuição em **Ciência da Computação** (não apenas ferramenta de biologia).
- Escopo teórico bem delimitado em **Kendall & Gal (2017)** e **Tochilkin et al. (2024)**.

### Critérios de aceite
- [ ] Checklist crítico revisado nos 4 capítulos e no notebook v4.
- [ ] Principais objeções potenciais respondidas no texto/apresentação.
""",
    },
    {
        "title": "[M5] Redigir revisão narrativa curta (Related Work / Data Paper) do dataset Peracarida",
        "milestone": MILESTONES[4][0],
        "labels": ["type:writing", "area:peracarida", "status:deferred-thesis", "prio:P2-medium"],
        "close": False,
        "body": """### Objetivo
Elaborar revisão narrativa curta dedicada à contextualização do dataset multimodal Peracarida para a tese final / Data Paper.

### Critérios de aceite
- [ ] Criar projeto separado no Rayyan: `Peracarida Multimodal Dataset — Related Work`.
- [ ] Estruturar os 3 eixos: (1) Extração PDF→Dados, (2) Pranchas/Datasets Multimodais, (3) Qualidade/Golden Sets/Proveniência.
- [ ] Selecionar 8–12 artigos-chave e montar tabela comparativa.
""",
    },
    {
        "title": "[M5] Publicação científica do dataset (GitHub + Zenodo DOI + Hugging Face) e DATASET_CARD.md",
        "milestone": MILESTONES[4][0],
        "labels": ["type:dataset", "area:peracarida", "status:deferred-thesis", "prio:P2-medium"],
        "close": False,
        "body": """### Objetivo
Realizar release público, citável e legalmente seguro do dataset e código pós-qualificação.

### Regras de licenciamento e privacidade
- Publicar código sob **MIT / Apache 2.0** no GitHub.
- Publicar metadados e JSONL sob **CC BY 4.0** no Zenodo (com DOI) e Hugging Face.
- **Nunca** publicar PDFs sob copyright/paywall (apenas DOIs/referências).
- Publicar recortes `.png` apenas de artigos Open Access (CC BY) e manter coordenadas `box_2d_raw` + script reprodutível para o restante.

### Critérios de aceite
- [ ] `DATASET_CARD.md` redigido.
- [ ] Release versionado no GitHub + depósito Zenodo (DOI) + Hugging Face publicados.
""",
    },
    {
        "title": "[M5] Testar 3ª espécie real (Campylaspis bicurvata ou outra) e edição interativa multimodal",
        "milestone": MILESTONES[4][0],
        "labels": ["type:experiment", "area:geometry-3d", "status:deferred-thesis", "prio:P3-low"],
        "close": False,
        "body": """### Objetivo
Expandir a validação experimental pós-qualificação para novas espécies e evoluir a plataforma *MorphoLab AI*.

### Critérios de aceite
- [ ] Testar reconstrução calibrada em uma 3ª espécie real (*Campylaspis bicurvata* ou outra selecionada).
- [ ] Avaliar evolução para edição interativa multimodal e eventual migração de inferência VLM local quando o MacBook Pro M5 Pro estiver disponível.
""",
    },
    {
        "title": "[M5] Baixar artigos fechados pendentes via Portal CAPES (worms_pendentes_pos_busca_web.csv)",
        "milestone": MILESTONES[4][0],
        "labels": ["type:dataset", "area:peracarida", "status:deferred-thesis", "prio:P3-low"],
        "close": False,
        "body": """### Objetivo
Completar o levantamento dos artigos fechados listados em `worms_pendentes_pos_busca_web.csv` via acesso institucional CAPES.

### Atenção à privacidade e licença
- **Não enviar PDFs fechados obtidos via CAPES para APIs de Free Tier** que utilizem dados para treinamento.
- Nunca publicar esses PDFs em repositórios abertos.

### Critérios de aceite
- [ ] Pendências viáveis de `worms_pendentes_pos_busca_web.csv` baixadas localmente.
- [ ] Política de privacidade/não-envio a Free Tier respeitada.
""",
    },
]


def run_gh(args: Sequence[str], *, check: bool = True, input_text: Optional[str] = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["gh", *args],
        input=input_text,
        text=True,
        capture_output=True,
        check=check,
    )


def ensure_labels(repo: str, dry_run: bool) -> None:
    print(f"\n[1/3] Garantindo {len(LABELS)} labels em {repo}...")
    existing = set()
    if not dry_run:
        res = run_gh(["label", "list", "--repo", repo, "--limit", "200", "--json", "name"])
        existing = {item["name"] for item in json.loads(res.stdout or "[]")}

    for name, color, description in LABELS:
        action = "ATUALIZAR" if name in existing else "CRIAR"
        if dry_run:
            print(f"  [DRY-RUN] {action} label: {name} (#{color})")
            continue
        run_gh(
            [
                "label",
                "create",
                name,
                "--repo",
                repo,
                "--color",
                color,
                "--description",
                description,
                "--force",
            ]
        )
        print(f"  [OK] {action}: {name}")


def ensure_milestones(repo: str, dry_run: bool) -> Dict[str, int]:
    print(f"\n[2/3] Garantindo {len(MILESTONES)} milestones em {repo}...")
    existing: Dict[str, int] = {}
    if not dry_run:
        res = run_gh(["api", f"repos/{repo}/milestones?state=all&per_page=100"])
        for item in json.loads(res.stdout or "[]"):
            existing[item["title"]] = item["number"]

    for title, description in MILESTONES:
        if title in existing:
            print(f"  [SKIP] Milestone já existe: {title} (#{existing[title]})")
            continue
        if dry_run:
            print(f"  [DRY-RUN] CRIAR milestone: {title}")
            existing[title] = -1
            continue
        res = run_gh(
            [
                "api",
                "--method",
                "POST",
                f"repos/{repo}/milestones",
                "-f",
                f"title={title}",
                "-f",
                f"description={description}",
                "-f",
                "state=open",
            ]
        )
        created = json.loads(res.stdout)
        existing[title] = created["number"]
        print(f"  [OK] CRIADA: {title} (#{created['number']})")

    return existing


def ensure_issues(repo: str, dry_run: bool) -> None:
    print(f"\n[3/3] Garantindo {len(ISSUES)} issues em {repo}...")
    existing: Dict[str, Dict[str, object]] = {}
    if not dry_run:
        res = run_gh(
            [
                "issue",
                "list",
                "--repo",
                repo,
                "--state",
                "all",
                "--limit",
                "500",
                "--json",
                "number,title,state",
            ]
        )
        for item in json.loads(res.stdout or "[]"):
            existing[item["title"]] = item

    for spec in ISSUES:
        title = str(spec["title"])
        milestone = str(spec["milestone"])
        labels = list(spec["labels"])  # type: ignore[arg-type]
        body = str(spec["body"])
        should_close = bool(spec["close"])

        if title in existing:
            info = existing[title]
            num = info["number"]
            state = str(info["state"]).upper()
            if should_close and state == "OPEN" and not dry_run:
                run_gh(["issue", "close", str(num), "--repo", repo])
                print(f"  [OK] FECHADA (já existia): #{num} {title}")
            else:
                print(f"  [SKIP] Issue já existe ({state}): #{num} {title}")
            continue

        if dry_run:
            state_lbl = "CLOSED" if should_close else "OPEN"
            print(f"  [DRY-RUN] CRIAR issue ({state_lbl}): {title} | milestone={milestone} | labels={labels}")
            continue

        cmd = [
            "issue",
            "create",
            "--repo",
            repo,
            "--title",
            title,
            "--body",
            body,
            "--milestone",
            milestone,
        ]
        for label in labels:
            cmd.extend(["--label", label])

        res = run_gh(cmd)
        url = res.stdout.strip()
        issue_num = url.rstrip("/").split("/")[-1]
        print(f"  [OK] CRIADA: #{issue_num} {title}")

        if should_close:
            run_gh(["issue", "close", issue_num, "--repo", repo])
            print(f"       └─ FECHADA automaticamente (status:done)")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Provisiona de forma idempotente labels, milestones e issues da tese no GitHub."
    )
    parser.add_argument(
        "--repo",
        default=DEFAULT_REPO,
        help=f"Repositório no formato owner/repo (padrão: {DEFAULT_REPO}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Apenas exibe o que seria criado, sem modificar o GitHub.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if not args.dry_run:
        try:
            run_gh(["auth", "status"])
        except subprocess.CalledProcessError as exc:
            print("Erro: CLI 'gh' não autenticado. Execute 'gh auth login' primeiro.", file=sys.stderr)
            print(exc.stderr, file=sys.stderr)
            return 1

    ensure_labels(args.repo, args.dry_run)
    ensure_milestones(args.repo, args.dry_run)
    ensure_issues(args.repo, args.dry_run)
    print("\nConcluído!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
