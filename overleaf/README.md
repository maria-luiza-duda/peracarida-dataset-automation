# Overleaf — Sincronização `UFPEThesis.cls`

Esta pasta é o espelho lógico dos arquivos `.tex` e `.bib` do projeto Overleaf da Qualificação (template oficial `UFPEThesis.cls` do CIn-UFPE).

> **Observação:** mantenha o pacote `.zip` (`qualificacao_cin_ufpe_pacote_overleaf.zip`) e os PDFs compilados fora do Git (ignorados no `.gitignore`).

## Checklist de Arquivos `.tex` / `.bib` para Sincronizar

- [ ] `main.tex` (adaptado às macros oficiais de `UFPEThesis.cls`: capa, folha de rosto, ficha catalográfica)
- [ ] `capitulo_revisao_escopo_cin.tex` (unificado para `n = 34`, PCC, RQ1–RQ4, IC01–IC06 / EC01–EC06)
- [ ] `referencias_revisao_escopo.bib` (corrigir `petrescu2018cumacea`, *Descriptron* e *Liu et al. 2019*; completar DOIs ausentes)
- [ ] `tabela_banca_vlm_3x7.tex` (gerada após validação humana do Golden Set 3-shot / 7-shot zero-shot)
- [ ] Demais capítulos (Introdução, Fundamentação/Metodologia, Resultados Piloto, Conclusões/Cronograma)
- [ ] Verificar zero referências a `--mock` ou pendências `TODO`
- [ ] Confirmar regras do CIn-UFPE sobre declaração de uso de IA generativa
