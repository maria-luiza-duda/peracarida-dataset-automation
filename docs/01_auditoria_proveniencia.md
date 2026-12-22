# 01 — Auditoria de Proveniência dos Espécimes Piloto

Este documento registra a separação explícita de proveniência entre espécimes-tipo e anomalias editoriais identificadas nos artigos-fonte dos casos piloto.

## *Campylaspis capsa*

| Fonte / Figura | Espécime | Registro de Coleção | Uso / Observação |
| :--- | :--- | :--- | :--- |
| Fig. 5A/B | **Holótipo** | `MOUFPE 21052` | Referência principal para vistas ortográficas (não misturar silenciosamente com o parátipo) |
| Fig. 7 (SEM) | **Parátipo** | `MOUFPE 21051` | Micrografia eletrônica de varredura de indivíduo distinto do holótipo |

- **Regra de segurança (`provenance_guard`):** qualquer par multimodal que combine texto ou vistas de `MOUFPE 21052` com `MOUFPE 21051` deve ser sinalizado como `CHECK_SPECIMEN_MIX`.

## *Campylaspis guerragarciai*

| Fonte / Figura | Espécime | Registro de Coleção | Anomalia Editorial |
| :--- | :--- | :--- | :--- |
| Fig. 14 (Petrescu, 2018) | **Parátipo** | `AM P.88257` | **Inversão editorial entre os rótulos B e C** na prancha original |

- **Regra de segurança:** registrar a inversão editorial B/C em `notes_multimodal_or_editorial` / `editorial_anomaly_note` e validar a correspondência visual antes de usar as vistas para reconstrução 3D calibrada.

## Status na Trava de Proveniência do Pipeline VLM

- `SAFE_SINGLE_TYPE`: texto e todas as vistas corporais do par pertencem de forma consistente a um único espécime-tipo (`holotype`, `lectotype`, `neotype` ou `allotype`).
- `CHECK_SPECIMEN_MIX`: há mistura de proveniência (ex.: `holotype` + `paratype`), conflito entre texto e imagem, ou proveniência `unspecified`/`paratype`.
