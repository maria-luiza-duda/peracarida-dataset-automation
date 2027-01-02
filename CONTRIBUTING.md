# Contribuindo para o Peracarida Multimodal Dataset (*Living Dataset*)

Este guia documenta o fluxo colaborativo **open source** em **3 camadas** para expandir e curar o **Peracarida Multimodal Taxonomic Dataset** (ordens *Amphipoda, Cumacea, Isopoda, Mysida* e *Tanaidacea*), combinando **fila pública de artigos faltantes**, **verificação automática Open Access** e **Legacy Stewardship** para obras históricas.

> **Regra fundamental de direitos autorais:** PDFs originais sob copyright **nunca** são versionados neste repositório GitHub nem redistribuídos no Hugging Face (`malududafran/peracarida-multimodal`). Todos os envios locais ficam isolados na pasta ignorada pelo Git `submissions_staging/<sha256>/`.

---

## Fila de Artigos Faltantes (*Contribua Aqui*)

A primeira aba do aplicativo (`app_contributor.py`) consolida automaticamente as lacunas reais do dataset para orientar novos contribuidores:
- **Espécies em `TRUE_LITERATURE_ABSENCE` e `CANDIDATE_EXTRACTION_LOSS`** lidas de `species_completeness_audit.csv`;
- **Referências pendentes / fechadas dos crawlers WoRMS** (ex.: `00_acquisition_crawlers/worms_pendentes_pos_busca_web.csv` e `acquisition_catalog.csv`).

Cada linha exibe espécie/ordem, título/DOI, ano de publicação e flag visual de acesso:
- **🟢 Open Access** — elegível para extração e recortes abertos;
- **🔒 Closed Access** — requer passagem pelo Gate de Autoria ou Legacy Stewardship;
- **❓ Não verificado** — checagem gratuita em tempo real disponível com 1 clique via OpenAlex/Unpaywall/Crossref.

Ao selecionar qualquer item na tabela, o formulário de contribuição é pré-preenchido automaticamente com **DOI, espécie e ano**.

---

## Arquitetura de Contribuição em 3 Camadas

```mermaid
flowchart TD
    Q["Aba 1: Artigos Faltantes (TRUE_LITERATURE_ABSENCE + CANDIDATE_EXTRACTION_LOSS + Crawler WoRMS)"] --> A["Camada 1: Identidade Acadêmica (ORCID iD)"]
    A --> B["Camada 2: Checagem Automática Open Access (OpenAlex / Unpaywall / Crossref)"]
    B -->|"🟢 Open Access (CC-BY / CC0 / Gold / Green / Hybrid)"| D["Staging Isolado: submissions_staging/&lt;sha256&gt;/ + metadata.json"]
    B -->|"🔒 Closed Access / ❓ Não verificado"| C["Camada 3: Gate de Autoria & Legacy Stewardship"]
    C -->|"Autor / Autor Correspondente / Coautor"| D
    C -->|"Membro do laboratório / Curador institucional (Declaração de Stewardship)"| D
    C -->|"Terceiro (apenas metadados/coordenadas)"| D
    D --> E["Pipeline Existente: run_daily_batch.py → clean_quarantine_images.py → review_quarantine.html → publish_to_hf.py"]
```

### Camada 1 — Login / Identificação Acadêmica (ORCID iD)
- Todo contribuidor informa um **ORCID iD** válido no formato `0000-000X-XXXX-XXXX` (verificado pelo dígito verificador **ISO 7064 Mod 11-2**).
- No MVP local (`app_contributor.py`), o login ORCID é simulado localmente com validação estrutural e de checksum; na versão web definitiva, o mesmo campo conecta-se ao **ORCID OAuth 2.0**.

### Camada 2 — Checagem Automática de Licença Open Access (Sem Chave Paga)
- Consulta gratuita por DOI nas APIs públicas:
  1. **OpenAlex** (`https://api.openalex.org/works/https://doi.org/<doi>`);
  2. **Unpaywall** (`https://api.unpaywall.org/v2/<doi>?email=<email>`);
  3. **Crossref** (`https://api.crossref.org/works/<doi>`).
- Retorna `is_oa`, `oa_status`, licença detectada, ano de publicação, lista de autores/ORCIDs e a flag visual (`🟢 Open Access`, `🔒 Closed Access` ou `❓ Não verificado`).

### Camada 3 — Gate de Autoria & *Legacy Stewardship* (Artigos Históricos / Autor Falecido)
O Gate de Autoria diferencia cinco papéis explícitos:
1. **Autor**
2. **Autor Correspondente**
3. **Coautor**
4. **Membro do laboratório / Curador institucional (artigo histórico ou autor falecido/inacessível)** — fluxo de ***Legacy Stewardship***:
   - Exibe aviso explícito sobre responsabilidade legal e editorial (domínio público, obras órfãs/históricas ou autorização curatorial institucional);
   - Exige o preenchimento obrigatório do **nome da instituição/laboratório/coleção científica** e de uma **justificativa breve**, além do aceite expresso de responsabilidade editorial/legal;
   - Mantém a proibição absoluta de redistribuir PDFs sob copyright.
5. **Terceiro sem vínculo autoral** — restrito a `METADATA_ONLY_NO_IMAGE_REDISTRIBUTION` (metadados e coordenadas `box_2d_raw`, sem redistribuição de imagens/PDF).

### Registro Imutável de Auditoria (`metadata.json`)
Cada submissão cria `submissions_staging/<sha256>/metadata.json` com:
- `orcid_id`, `contributor_name`, `doi`, `publication_year`, `access_status_flag`, `timestamp` (UTC ISO-8601), `license_choice`, `sha256`;
- `oa_verification` (snapshot completo da consulta OpenAlex/Unpaywall/Crossref);
- `authorship_gate`, incluindo `contributor_role` e `stewardship_declaration` (`is_legacy_stewardship`, `institution_or_lab`, `justification`, `legal_responsibility_accepted`);
- `record_sha256` (hash SHA-256 canônico do próprio registro).

---

## Como Rodar Localmente ou Testar no Celular/Tablet

### Opção 1 — Localmente (Python + Streamlit)
```bash
git checkout feat/living-dataset-orcid
pip install streamlit
streamlit run app_contributor.py
```

### Opção 2 — Prévia Web Gratuita para Testar no Celular/Tablet (Streamlit Community Cloud)
1. Acesse [share.streamlit.io](https://share.streamlit.io) e conecte sua conta GitHub.
2. Clique em **New app** e selecione:
   - **Repository:** `maria-luiza-duda/peracarida-dataset-automation`
   - **Branch:** `feat/living-dataset-orcid`
   - **Main file path:** `app_contributor.py`
3. Clique em **Deploy** — em ~1 minuto você recebe uma URL HTTPS pública (gratuita) para abrir e testar diretamente no navegador do celular ou tablet, já com a aba **Artigos Faltantes** populada com `species_audit_out/species_completeness_audit.csv` e `00_acquisition_crawlers/worms_pendentes_pos_busca_web.csv`.

*(Alternativamente, o mesmo `app_contributor.py` roda em um **Hugging Face Space** com SDK `Streamlit`.)*

---

## Integração com o Pipeline Existente

1. **Extração multimodal:** `run_daily_batch.py` (sobre `submissions_staging/<sha256>/`)
2. **Recorte generoso / limpeza:** `clean_quarantine_images.py --generous-raw-only`
3. **Revisão visual + pincel:** `build_quarantine_reviewer.py` (`review_quarantine.html`)
4. **Publicação incremental (0 sobrescritas):** `publish_to_hf.py --rescue-list visual_gate_out/rescue_list.json`
5. **Auditoria e dashboard:** `build_species_audit_table.py` e `build_project_dashboard.py`
