# Contribuindo para o Peracarida Multimodal Dataset (*Living Dataset*)

Este guia documenta o fluxo colaborativo **open source** em **3 camadas** para expandir e curar o **Peracarida Multimodal Taxonomic Dataset** (ordens *Amphipoda, Cumacea, Isopoda, Mysida* e *Tanaidacea*) preservando rigorosamente a rastreabilidade científica e os direitos autorais.

> **Regra fundamental de direitos autorais:** PDFs originais sob copyright **nunca** são versionados neste repositório GitHub nem redistribuídos no Hugging Face (`malududafran/peracarida-multimodal`). Todos os envios locais ficam isolados na pasta ignorada pelo Git `submissions_staging/<sha256>/`.

---

## Arquitetura de Contribuição em 3 Camadas

```mermaid
flowchart TD
    A["Camada 1: Identidade Acadêmica (ORCID iD)"] --> B["Camada 2: Checagem Automática Open Access (OpenAlex / Unpaywall / Crossref)"]
    B -->|"Open Access (CC-BY / CC0 / Gold / Green / Hybrid)"| D["Staging Isolado: submissions_staging/&lt;sha256&gt;/ + metadata.json"]
    B -->|"Closed Access / Não verificado"| C["Camada 3: Gate de Autoria & Licenciamento"]
    C -->|"ORCID na lista de autores OU cessão formal / metadados apenas"| D
    C -->|"Sem autorização"| X["Submissão bloqueada (sem redistribuição)"]
    D --> E["Pipeline Existente: run_daily_batch.py → clean_quarantine_images.py → review_quarantine.html → publish_to_hf.py"]
```

### Camada 1 — Login / Identificação Acadêmica (ORCID iD)
- Todo contribuidor informa um **ORCID iD** válido no formato `0000-000X-XXXX-XXXX` (verificado pelo dígito verificador **ISO 7064 Mod 11-2**).
- No MVP local (`app_contributor.py`), o login ORCID é simulado localmente com validação estrutural e de checksum; na futura versão hospedada, o mesmo campo é substituído por autenticação **ORCID OAuth 2.0**.
- O `orcid_id` fica vinculado permanentemente à submissão para atribuição de crédito acadêmico (Data Paper / Zenodo / CRediT) e auditoria de proveniência.

### Camada 2 — Checagem Automática de Licença Open Access (Sem Chave Paga)
- Antes de aceitar qualquer PDF ou recorte PNG, o sistema consulta gratuitamente o DOI informado nas APIs públicas:
  1. **OpenAlex** (`https://api.openalex.org/works/https://doi.org/<doi>`) — status OA (`gold`, `green`, `hybrid`, `bronze`, `closed`), licença detectada e lista de autores/ORCIDs;
  2. **Unpaywall** (`https://api.unpaywall.org/v2/<doi>?email=<email>`) — verificação complementar de versão OA (requer apenas um e-mail institucional/pessoal no parâmetro `email`, sem chave paga);
  3. **Crossref** (`https://api.crossref.org/works/<doi>`) — fallback de metadados bibliográficos e licenças.
- Artigos confirmados como **Open Access** com licença permissiva (`CC-BY`, `CC0`, etc.) seguem diretamente para o staging de processamento.

### Camada 3 — Gate de Autoria para Closed Access & Registro Imutável
Quando um DOI é identificado como **`closed`** (ou sem licença Open Access confirmada):
1. **Verificação de autoria:** o sistema verifica automaticamente se o `orcid_id` do contribuidor aparece na lista de autores do DOI (OpenAlex/Crossref).
2. **Gate de permissão:**
   - **Autor correspondente/coautor (ORCID confirmado) ou cessão formal pelos autores:** pode submeter o PDF (ou recortes PNG) selecionando `AUTHOR_GRANTED_OPEN_CROPS` (autorizando o uso dos recortes no dataset aberto) ou `METADATA_ONLY_NO_IMAGE_REDISTRIBUTION` (apenas metadados/coordenadas `box_2d_raw`, sem redistribuir PNGs/PDF).
   - **Terceiro sem cessão formal em artigo Closed Access:** não pode redistribuir imagens/PDF; apenas contribuição de metadados/coordenadas (`METADATA_ONLY_NO_IMAGE_REDISTRIBUTION`) ou indicação do DOI na fila de monitoramento Open Access.
3. **Registro imutável (`metadata.json`):** cada envio gera obrigatoriamente `submissions_staging/<sha256>/metadata.json` contendo:
   - `orcid_id` (identificador validado do contribuidor)
   - `doi` (DOI normalizado do artigo)
   - `timestamp` (UTC ISO-8601)
   - `license_choice` (licença/política explicitamente aceita pelo contribuidor)
   - `sha256` (hash criptográfico do PDF ou do conjunto ordenado de PNGs enviados)
   - `oa_verification` (snapshot completo da consulta OpenAlex/Unpaywall/Crossref)
   - `authorship_gate` (resultado da checagem de autoria e declarações marcadas)
   - `record_sha256` (hash SHA-256 canônico do próprio objeto de auditoria)

---

## Como Rodar o MVP Local (`app_contributor.py`)

### 1. Instalar a dependência do MVP
```bash
pip install streamlit
```
*(O módulo usa apenas `streamlit` e a biblioteca padrão do Python — `urllib`, `hashlib`, `json`, `csv` — sem exigir chave paga de API e com **0 chamadas à API do Gemini**.)*

### 2. Executar a interface local
Na raiz do repositório:
```bash
streamlit run app_contributor.py
```

### 3. Fluxo de uso no navegador
1. Informe seu **ORCID iD** (Camada 1).
2. Escolha uma **espécie pendente** carregada de `species_completeness_audit.csv` (ex.: `TIER_3_BRONZE_INCOMPLETE`, `CANDIDATE_EXTRACTION_LOSS` ou `TRUE_LITERATURE_ABSENCE`) **ou** digite um **novo DOI** (Camada 2).
3. Clique em **Verificar Open Access** para consultar OpenAlex/Unpaywall/Crossref gratuitamente.
4. Preencha o **Gate de Autoria / Licença** (Camada 3), faça upload do PDF ou dos recortes PNG (`lateral_body` / `dorsal_body`) e clique em **Salvar no Staging**.

---

## Integração com o Pipeline Existente

Os envios salvos em `submissions_staging/<sha256>/` ficam prontos para entrar no fluxo oficial do repositório (sem sobrescrever imagens já travadas no Hugging Face):

1. **Extração multimodal (PDF → descrições + recortes 300 DPI):** `run_daily_batch.py`
2. **Re-recorte / limpeza não-generativa:** `clean_quarantine_images.py`
3. **Revisão visual humana (1 clique + pincel):** `build_quarantine_reviewer.py` (`review_quarantine.html`)
4. **Publicação incremental com trava anti-sobrescrita:** `publish_to_hf.py --rescue-list visual_gate_out/rescue_list.json`
5. **Auditoria de completude por espécie e dashboard:** `build_species_audit_table.py` e `build_project_dashboard.py`
