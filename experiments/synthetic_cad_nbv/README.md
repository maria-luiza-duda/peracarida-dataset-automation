# Experimentos — Sintético, Peça CAD e NBV (`synthetic_cad_nbv`)

Esta pasta documenta os artefatos dos experimentos **E01–E04** em geometria sintética, peça CAD e cálculo de Próxima Melhor Vista (NBV).

> Arquivos binários pesados (`.obj`, `.png`, `.tif`, `.zip`) são armazenados no Google Drive e **não** devem ser versionados aqui.

## O que pertence a esta pasta

- **Scripts:** `morpholab_benchmark_completo.py`
- **CSVs / métricas:** resultados quantitativos de E01–E04 (Chamfer 3D, PICP, curvas de `ig_total`)
- **Malhas / saídas (no Drive):** peças CAD sintéticas e visualizações de 15 hipóteses plausíveis

## Resultados de Referência Registrados

- Queda de **70,6%–80%** no Chamfer 3D em *C. capsa*.
- Queda de **83,7%** no Chamfer 3D na peça CAD.
- **PICP ≈ 100%** com 15 hipóteses plausíveis.
- Ângulo ótimo NBV: **$\phi^* = 47{,}0^\circ\text{--}47{,}5^\circ$**, maximizando `ig_total = 0.35 * var_sil_norm + 0.65 * sulcus_vis_norm`.
