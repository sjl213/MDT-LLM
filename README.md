# MDT-LLM and LungMDT-Bench-100

MDT-LLM provides benchmark and evaluation code for research on lung cancer decision support. LungMDT-Bench-100 contains 100 English-language case vignettes, questions, reference answers and citations to the NCCN guideline editions used in the study.

## Reproduce the revised experiments

Start with the [rebuild instructions](revision/README.md) in `revision/`. They list the four NCCN editions, filenames, dependencies and commands for rebuilding the two retrieval indexes. This release contains the original and structurally repaired benchmark CSVs, the v1 and v2 retrieval implementations, the v2 page-description code and selected aggregate result tables. Obtain your own licensed copies of the guidelines. The repository excludes the NCCN PDFs, text caches and prebuilt indexes.

- **v1 retrieval.** The original pipeline splits extracted page text into 512-character chunks with a target overlap of 128 characters. LangChain's FAISS wrapper uses the exact flat squared-Euclidean index `IndexFlatL2` with unit-normalized embeddings. Its ranking agrees with inner-product ranking under that normalization.
- **v2 retrieval.** The revised pipeline retrieves complete parent pages using overlapping child windows, contextual page descriptions, BM25 and dense retrieval. See the rebuild instructions for indexing, fusion and reranking.
- **Benchmark repair.** The repaired CSV fixes a field-alignment problem in Q100 and preserves the original reference answer. Existing responses and ratings used the original study inputs.

## Findings and scope

In paired single-agent comparisons, retrieval was associated with lower automated scores for selected models under the tested pipelines. Estimates varied by evaluator. The clinician comparison used separate ratings from two coauthor clinicians who helped construct the reference answers. Checklist flag rates describe the disagreement-enriched sample.

The archived MDT code calls the four specialists sequentially and sends their visible final answers to a moderator. In the original DeepSeek runs, the served model was DeepSeek-V3.2 in thinking mode. Some archived configuration keys retain earlier names. Output truncation limits interpretation of the archived MDT comparisons. Those comparisons require a full-pipeline rerun before drawing performance or cost conclusions. Historical keyword screens serve as exploratory audits.

## Historical snapshot

[Commit 5d5c55d](https://github.com/linsj932/MDT-LLM/tree/5d5c55da28b74ec762a2118fca1c30b829f84cb2) preserves the original implementation and benchmark. The corresponding code links and analysis inputs are fixed to that commit. The files under `revision/` accompany the revised analysis. See [LICENSE](LICENSE) for the software terms.
