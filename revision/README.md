# MDT-LLM and LungMDT-Bench-100

MDT-LLM provides single-agent and multi-agent evaluation code for research on lung cancer decision support. LungMDT-Bench-100 contains 100 English-language vignettes, questions, reference answers and guideline citations. The project supports benchmark evaluation. It does not establish clinical safety or readiness for deployment.

## Version and provenance

The public [MDT-LLM repository](https://github.com/sjl213/MDT-LLM) preserves the original CSV, configuration and v1 scripts used for the analyses at historical commit 5d5c55d. The [revision-2026-12 tag](https://github.com/sjl213/MDT-LLM/tree/revision-2026-12) identifies the public release at 82fc38b. The root benchmark and the v1 implementation in that release are byte-for-byte copies of the original files. The revision directory includes the repaired CSV, the page-level retriever, code for generating page descriptions and selected aggregate results.

The 13 December 2026 documentation update distinguishes the printed screening guideline edition from the source label used by the v2 code. It preserves the archived inputs, query settings, model outputs and scores. The original and structurally repaired benchmark files have different purposes. The analyses use the original file.

## Benchmark files

- all_100_questions.csv is the original public CSV. It has 100 item records and contains each vignette, question, reference answer and guideline citation. Q100 has an unquoted comma in the question that shifts columns for a standard CSV parser. Historical files may label the April DeepSeek runs 'deepseek-r1', an internal model key. The methods identify the served version as DeepSeek-V3.2 in thinking mode.
- benchmark_structural_repair_NOT_RESCORED.csv joins the two question fragments in Q100 and preserves its original full reference. The other 99 records are unchanged at the field level. Use this file for future parsing or retrieval queries. Existing responses and ratings used the original study inputs. The repair is structural and does not constitute a clinical review of any reference answer.

## Rebuild prerequisites

Extract the archive and run the commands below from the directory containing config.py. In a Python 3.13 environment, install the retrieval dependencies.

    python -m pip install -r requirements-retrieval.txt

NCCN granted written permission for the AI processing and third-party API use in this study. That permission does not confer access rights on other users. Before processing any guideline content, obtain the editions listed below and permission that covers your planned use, including any transmission to service providers. The v1 embedding step sends chunks to OpenAI. The v2 description step sends extracted text to DeepSeek. Downstream calls may include retrieved text.

Use a separate working directory for each rebuild. Place the four source PDFs in data/guidelines/ with the following names.

| PDF filename | Guideline | Edition | Pages |
| --- | --- | --- | ---: |
| nscl.pdf | Non-Small Cell Lung Cancer | v5.2026 | 302 |
| sclc.pdf | Small Cell Lung Cancer | v2.2026 | 87 |
| lung_screening.pdf | Lung Cancer Screening | v1.2026 | 90 |
| ici_tox.pdf | Management of Immune Checkpoint Inhibitor-Related Toxicities | v1.2026 | 139 |

### Source editions and historical labels

The printed edition of lung_screening.pdf is Version 1.2026, dated 16 September 2025. In the original v2 run the screening label contained v2.2026. It appeared in contexts for 16 questions and 128 completed retrieval generations. The executable label mapping retains this value to reproduce the historical inputs. Use the printed edition in the table to identify the source document. The shortened toxicity guideline title is likewise a historical label. The file src/rag_pipeline_v2.py separates the source titles from the labels used for indexing and generation. Replacing labels would define a different retrieval run.

The archive excludes licensed guideline PDFs, document text caches, prebuilt indexes and model credentials. Set OPENAI_API_KEY in your environment for the v1 embeddings. Set DEEPSEEK_API_KEY for the v2 page-description generation step. The local v2 encoder and reranker also need their model weights.

## v1 dense chunk index

    python -X utf8 -c "from src.rag_pipeline import build_index; build_index(force_rebuild=True)"

This creates a local FAISS index from 512-character chunks with a target overlap of 128 characters. The released code uses text-embedding-3-large and exact flat squared-Euclidean retrieval. The ranking agrees with inner-product ranking for unit-normalized embeddings. The default retrieval depth is five. Use the newly built local index for retrieval.

## v2 page-level hybrid index

First parse the licensed documents into a local cache. Then regenerate contextual page descriptions using the stated provider endpoint and rebuild the contextual index.

    python -X utf8 -c "import json; from src.rag_pipeline_v2 import CACHE_DIR, parse_pages; CACHE_DIR.mkdir(parents=True, exist_ok=True); (CACHE_DIR / 'pages.json').write_text(json.dumps(parse_pages()), encoding='utf-8')"
    python -X utf8 -m src.contextualize_pages --model deepseek-v4-pro-nothink
    python -X utf8 -m src.rag_pipeline_v2 --build --force

For retrieval, construct the query from the full vignette and question. With an initialized RAGv2 object, use search(query, k=5, mode="hybrid_rerank") and format_context to obtain the source-tagged context. The benchmark reference answer is kept out of the query. Before querying, verify that page_summaries.json has one nonempty description per key in pages.json. A missing description file selects the non-contextual variant. The contextual index uses overlapping child windows with page descriptions, BM25, BGE embeddings, reciprocal-rank fusion and cross-encoder reranking. The reranker receives the query and up to 4,000 characters of description and page text, with a maximum combined length of 1,024 tokens. The generator receives the selected page text with source labels. Table 2 gives the configurations. Supplementary Sections S22–S24 present the prompt templates.

These steps rebuild the indexes using independently obtained inputs. Service version, regenerated descriptions and environment differences may alter the retrieved context or generated responses. The historically served responses depend on provider versions and run conditions.

See LICENSE for the original project's software terms and NCCN notice.

## Study archive identifiers

The article uses A1–A14 for the research archive and S for supplementary PDF sections, tables and figures. Older directory names preserve their original labels. The reproducibility ZIP includes the released benchmark and code and selected aggregate tables. Requests for other materials can be directed to the corresponding author, subject to applicable access constraints.

| Identifier | Contents |
| --- | --- |
| A1 | Original two-judge scores |
| A2 | Third-judge scores for the main study and ablations |
| A3 | Binary safety-checklist scores |
| A4 | Revision generation records |
| A5 | Judge scores of revision generations |
| A6 | Revision retrieval contexts |
| A7 | Aggregate analysis tables |
| A8 | Clinician rating workbooks and original comparison records |
| A9 | Original benchmark CSV |
| A10 | Structural audit, adjusted models and revised clinician analyses |
| A11 | Output-ending, empty-answer and heterogeneous-comparison follow-up |
| A12 | Specialist endpoint, rationale and stop-reason audits |
| A13 | Alternative judge-ensemble sensitivity and flag-aggregation audit |
| A14 | Clinician completeness comparisons |

The submission ZIP includes the A7 tables below in analysis/A7/. These tables summarize the previously recorded outputs.

- table_revision_testretest_t0.csv, which supports Supplementary Section S2.
- table_retrieval_eval.csv, which supports the citation-based metrics in Supplementary Table S1.
- table_self_preference.csv, which supports the main-text tier-matched and supplementary all-other-model comparisons.
- table_bootstrap_ci.csv, which supports Supplementary Table S24.
