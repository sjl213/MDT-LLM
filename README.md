# MDT-LLM and LungMDT-Bench-100

MDT-LLM provides benchmark and evaluation code for research on lung cancer decision support. LungMDT-Bench-100 contains 100 English-language case vignettes, questions, reference answers and citations to the NCCN guideline editions used in the study.

## Reproduce the revised experiments

Start with the [rebuild instructions](revision/README.md) in `revision/`. They list the four printed NCCN editions, filenames, dependencies and commands for rebuilding the two retrieval indexes. This release contains the original and structurally repaired benchmark CSVs, the v1 and v2 retrieval implementations, the v2 page-description code and selected aggregate result tables. Obtain licensed copies and permission for any AI processing and third-party API use before rebuilding. The repository excludes the NCCN PDFs, text caches and prebuilt indexes.

- **v1 retrieval.** The original pipeline splits extracted page text into 512-character chunks with a target overlap of 128 characters. LangChain's FAISS wrapper uses the exact flat squared-Euclidean index `IndexFlatL2` with unit-normalized embeddings. Its ranking agrees with inner-product ranking under that normalization.
- **v2 retrieval.** The revised pipeline retrieves complete parent pages using overlapping child windows, contextual page descriptions, BM25 and dense retrieval. See the rebuild instructions for indexing, fusion and reranking.
- **Benchmark repair.** The repaired CSV fixes a field-alignment problem in Q100 and preserves the original reference answer. Existing responses and ratings used the original study inputs.

## Findings and scope

In paired single-agent comparisons, retrieval was associated with lower automated scores for selected models under the tested pipelines. Estimates varied by evaluator. The clinician comparison used separate ratings from two coauthor clinicians who helped construct the reference answers. Checklist flag rates describe the disagreement-enriched sample.

The archived MDT code calls the four specialists sequentially and sends their visible final answers to a moderator. In the original DeepSeek runs, the served model was DeepSeek-V3.2 in thinking mode. Some archived configuration keys retain earlier names. Output truncation limits interpretation of the archived MDT comparisons. Those comparisons require a full-pipeline rerun before drawing performance or cost conclusions. Historical keyword screens serve as exploratory audits.


## Versions and provenance

The [revision-2026-12 tag](https://github.com/sjl213/MDT-LLM/tree/revision-2026-12) identifies commit 82fc38b. It preserves the [original benchmark](https://github.com/sjl213/MDT-LLM/blob/82fc38bf48f7c641c48ae64f5566d64d1a36d14b/all_100_questions.csv), [v1 retrieval](https://github.com/sjl213/MDT-LLM/blob/82fc38bf48f7c641c48ae64f5566d64d1a36d14b/src/rag_pipeline.py) and [specialist handoff](https://github.com/sjl213/MDT-LLM/blob/82fc38bf48f7c641c48ae64f5566d64d1a36d14b/src/multi_agent_mdt.py#L58-L69) from historical commit 5d5c55d. The original source files match byte for byte.

The printed Lung Cancer Screening guideline was v1.2026. The v2 index used the historical source label v2.2026 for that document. The [current rebuild instructions](revision/README.md) distinguish the printed editions from the archived labels and explain the handling of Q100. The study results use the original inputs and scores.

Archived result files retain model keys to preserve joins. In the April experiments the DeepSeek alias served DeepSeek-V3.2 in thinking mode. The charts illustrate the stored runs. Incomplete outputs preclude performance and cost claims about an unconstrained MDT system. See [LICENSE](LICENSE) for the software terms.
