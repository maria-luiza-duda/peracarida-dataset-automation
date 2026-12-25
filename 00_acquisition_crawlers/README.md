# 00 — Acquisition Crawlers & Catálogo de Atrito (Peracarida)

Esta pasta reúne a documentação, o catálogo de disponibilidade e os notebooks originais de aquisição de literatura taxonômica (WoRMS / APIs científicas) que originaram o corpus atual de **523 PDFs** do projeto `peracarida-dataset-automation`.

## 1. Justificativa das 5 Ordens de Peracarida

O dataset foca nas cinco ordens com maior representatividade taxonômica e diversidade morfológica macroscópica de interesse para reconstrução 3D e avaliação *zero-shot* inter-ordem:

1. **`Amphipoda`** — grande diversidade corporal, compressão lateral pronunciada e ampla literatura ilustrada em vista lateral/dorsal (incluída no split *few-shot* aprovado do Golden Set).
2. **`Cumacea`** — carapaça altamente diagnóstica e casos piloto calibrados da tese (*Campylaspis capsa*, *C. guerragarciai*), com forte relevância para reconstrução 3D (incluída no split *few-shot* aprovado).
3. **`Isopoda`** — morfologia dorsoventralmente achatada, contrastando geometricamente com *Amphipoda* e *Cumacea* (incluída no split *few-shot* aprovado).
4. **`Mysida`** — corpo alongado/camarãoide com carapaça parcial; mantida **fora** do split *few-shot* para teste de generalização *zero-shot*.
5. **`Tanaidacea`** — morfologia tubular compacta e quelípodes conspícuos; mantida **fora** do split *few-shot* para teste de generalização *zero-shot*.

## 2. Escopo e Licenciamento do Corpus Atual (523 PDFs)

- O corpus atualmente processado pelo `run_daily_batch.py` (**523 PDFs**) contém **apenas**:
  - artigos **Open Access** (ou disponíveis publicamente sob licenças abertas / repositórios legítimos como BHL, Zenodo, Plazi, periódicos OA), **ou**
  - cópias **cedidas diretamente pelos autores**.
- **PDFs sob paywall / copyright** (incluindo artigos obtidos via acesso institucional CAPES) **não** são incluídos em repositórios públicos e **não** devem ser enviados para APIs Free Tier que utilizem dados para treinamento.
- Artigos não obtidos (paywall ou indisponibilidade online/legado) permanecem registrados apenas por metadados/DOI no `acquisition_catalog.csv` para cálculo transparente de atrito (**Table 1**) e re-checagem periódica de transição para Open Access.

## 3. Como Arquivar os Notebooks Originais (WoRMS / APIs)

Coloque nesta pasta cópias limpas (com saídas sensíveis/tokens removidos) dos notebooks Jupyter/Colab originais de busca e resgate, por exemplo:

- `01_Peracarida_Crawler_e_Inventario_*.ipynb`
- `02_Peracarida_Crawler_Completo_e_WoRMS_*.ipynb`
- `03_Peracarida_Resgate_Profundo_BHL_*.ipynb`
- `04_Peracarida_Resgate_Paralelo_BHL_*.ipynb`
- `05_Peracarida_Busca_Web_Titulo_*.ipynb`
- `05B_Peracarida_Ultima_Passada_Restantes_*.ipynb`

**Checklist antes de versionar qualquer notebook aqui:**
- [ ] Remover chaves de API, tokens, IDs privados ou caminhos pessoais desnecessários.
- [ ] Limpar *cell outputs* pesados (principalmente imagens/logs longos) para manter o Git leve.
- [ ] Garantir que nenhum PDF seja adicionado à pasta (bloqueado pelo `.gitignore`).

## 4. Tabela de Atrito para o Artigo (Table 1)

Use o template [`acquisition_catalog.template.csv`](acquisition_catalog.template.csv) como referência de colunas para gerar `acquisition_catalog.csv` e execute:

```bash
python 00_acquisition_crawlers/export_attrition_table.py \
  --catalog acquisition_catalog.csv \
  --output-dir tables_out
```

Saídas geradas:
- `table1_attrition_by_order.csv` (UTF-8-SIG)
- `table1_attrition_by_order.md` (resumo em Markdown)
- `table1_attrition_by_order.tex` (tabela LaTeX `booktabs` pronta para colar no artigo)
