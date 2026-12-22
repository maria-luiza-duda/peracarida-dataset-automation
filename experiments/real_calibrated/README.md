# Experimentos — Casos Reais Calibrados (`real_calibrated`)

Esta pasta documenta os experimentos de reconstrução 3D calibrada com espécimes reais (*Campylaspis capsa* e *Campylaspis guerragarciai*).

> Malhas `.obj` grandes e imagens de prancha em alta resolução ficam no Google Drive (ignorados no `.gitignore`).

## O que pertence a esta pasta

- **Scripts:** `reconstruct_capsa_carapace.py`
- **Malhas (no Drive):**
  - `capsa_real_E03_box.obj` ($n = 4{,}0$)
  - malha calibrada de *C. guerragarciai* ($n = 2{,}4$)
- **CSVs / logs:** erros volumétricos do Visual Hull (E02) e validação de $\text{RMSE}_{2\text{D}}$

## Resultados de Referência Registrados

- **Visual Hull (E02) em *C. capsa*:** erro volumétrico de **`-15,5%`** mesmo com $\text{RMSE}_{2\text{D}} \approx 0$.
- **Visual Hull (E02) em *C. guerragarciai*:** erro volumétrico de **`-6,0%`** mesmo com $\text{RMSE}_{2\text{D}} \approx 0$.
- **Proveniência:** consultar [`docs/01_auditoria_proveniencia.md`](../../docs/01_auditoria_proveniencia.md) (`MOUFPE 21052` vs. `21051` e inversão B/C na Fig. 14 de `AM P.88257`).
