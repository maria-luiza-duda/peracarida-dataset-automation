# Scripts do Projeto

Documentação dos scripts conhecidos utilizados na pesquisa (parte vive no repositório irmão `peracarida-dataset-automation` e não deve ser duplicada aqui).

| Script | Onde vive / Status | Papel |
| :--- | :--- | :--- |
| `reconstruct_capsa_carapace.py` | Experimentos reais (`real_calibrated/`) | Reconstrução 3D calibrada da carapaça de *C. capsa* |
| `morpholab_benchmark_completo.py` | Experimentos sintéticos (`synthetic_cad_nbv/`) | Execução do benchmark sintético/CAD E01–E04 e cálculo NBV ($\phi^*$) |
| `modulo_ia_vlm_restricoes.py` | Etapa 5A (`vlm_constraints/`) | Converte descrição taxonômica em JSON auditável com trava `provenance_guard` (protótipo `--mock`; pendente rodada real em M3) |
| `audit_dataset_vlm.py` | [`peracarida-dataset-automation`](https://github.com/maria-luiza-duda/peracarida-dataset-automation/blob/main/audit_dataset_vlm.py) | Audita `checkpoint_vlm.json` ou CSVs locais, exibindo progresso, completude dos 4 blocos + `body_length_mm` e gerando `audit_report.md` |
| `dataloader_vlm.py` | [`peracarida-dataset-automation`](https://github.com/maria-luiza-duda/peracarida-dataset-automation/blob/main/dataloader_vlm.py) | Lê e filtra `peracarida_vlm_3d_ready.jsonl` por ordem, presença de `lateral_body`/`dorsal_body` e flag `SAFE_SINGLE_TYPE` |
| `bootstrap_github_project.py` | Este repositório (`scripts/`) | Cria de forma idempotente todas as 21 labels, 5 milestones e 20 issues (fechando as 7 concluídas) via `gh` CLI |
