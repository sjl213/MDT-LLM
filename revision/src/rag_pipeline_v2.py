"""
RAG pipeline v2: structure-aware chunking + hybrid retrieval + reranking
=======================================================================
  * Parsing   : PyMuPDF text with selected recurring header/footer lines
                filtered. Pages use an extracted code or a fallback label,
                the historical source title and the PDF page number.
  * Chunking  : the NCCN *page* (one algorithm / table / discussion page) is
                the unit returned to the LLM (parent). Overlapping ~700-char
                child windows are indexed for matching (parent-document
                retrieval).
  * Lexical   : BM25 (Okapi) over child windows.
  * Dense     : BAAI/bge-large-en-v1.5 (1024-d, cosine), run locally.
  * Fusion    : reciprocal-rank fusion (RRF, k=60) of the two child rankings,
                aggregated to parents by max.
  * Reranking : BAAI/bge-reranker-v2-m3 on (query, first 4,000 characters
                of the description and page text), with a 1,024-token limit.

Modes
  dense_chunk    naive 512/128 chunking of raw page text + dense retrieval
                 (proxy of the original pipeline with a local embedder)
  dense          page-level parent retrieval, dense only
  bm25           page-level parent retrieval, BM25 only
  hybrid         RRF(dense, bm25)
  hybrid_rerank  RRF(dense, bm25) -> top-20 -> cross-encoder rerank   [default]

CLI
  python src/rag_pipeline_v2.py --build [--force]
  python src/rag_pipeline_v2.py --query "..." [--mode hybrid_rerank] [-k 5]
"""
import os, re, sys, json, argparse
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

GUIDELINES_DIR = Path(config.RAG_CONFIG["guidelines_dir"])
CACHE_DIR = Path("data/rag_v2")
SOURCE_TITLES = {
    "nscl": "NCCN Guidelines: Non-Small Cell Lung Cancer v5.2026",
    "sclc": "NCCN Guidelines: Small Cell Lung Cancer v2.2026",
    "lung_screening": "NCCN Guidelines: Lung Cancer Screening v1.2026",
    "ici_tox": "NCCN Guidelines: Management of Immune Checkpoint Inhibitor-Related Toxicities v1.2026",
}
# Preserve the exact text used in the archived index and generator inputs.
# SOURCE_TITLES identifies the source editions. DOC_TITLES reproduces the labels.
DOC_TITLES = {
    **SOURCE_TITLES,
    "lung_screening": SOURCE_TITLES["lung_screening"].replace("v1.2026", "v2.2026"),
    "ici_tox": "NCCN Guidelines: Management of Immunotherapy-Related Toxicities v1.2026",
}
EMBED_MODEL = "BAAI/bge-large-en-v1.5"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CHILD_SIZE, CHILD_OVERLAP = 700, 150
NAIVE_SIZE, NAIVE_OVERLAP = config.RAG_CONFIG["chunk_size"], config.RAG_CONFIG["chunk_overlap"]
RRF_K, N_CANDIDATES, N_RERANK = 60, 50, 20
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

BOILERPLATE = [re.compile(p, re.I) for p in [
    r"^NCCN Guidelines Version \d", r"^Version \d+\.\d{4}", r"© ?\d{4} National Comprehensive",
    r"^Note: All recommendations are category 2A", r"^Clinical Trials: NCCN believes",
    r"^Participation in clinical trials is especially encouraged", r"^NCCN Guidelines Index",
    r"^Table of Contents$", r"^Discussion$", r"^Note that use of this NCCN Content", r"^Printed by ",
    r"Copyright © \d{4} National Comprehensive Cancer Network", r"^All rights reserved",
]]
CODE_LINE = re.compile(r"^([A-Z]{2,7}-(?:[A-Z]{1,2}|\d{1,3})[A-Z]?)(?:\s+(\d+)\s+of\s+(\d+))?$", re.I)
CODE_BLACKLIST = {"PD-L1", "COVID-19"}
STOP = set("a an the of and or in on for to with is are be by as at from this that these those it its "
           "patient patients year years old was were has have had not no if then which who".split())


def tokenize(s):
    return [t for t in re.findall(r"[a-z0-9]+(?:[-\.][a-z0-9]+)*", s.lower()) if t not in STOP]


# ------------------------------------------------------------------ parsing
def parse_pages():
    import fitz
    pages = []
    for pdf in sorted(GUIDELINES_DIR.glob("*.pdf")):
        title = DOC_TITLES.get(pdf.stem, pdf.stem)
        doc = fitz.open(str(pdf)); last_code = None
        for i, page in enumerate(doc):
            raw = page.get_text()
            raw_lines = [x.strip() for x in raw.split("\n")]
            n_codes = sum(1 for l in raw_lines if CODE_LINE.match(l))
            is_updates = any(l == "UPDATES" for l in raw_lines[:12])
            is_toc = (i < 6) and n_codes >= 5          # table-of-contents pages list many page codes
            kept, code, code_full = [], None, None
            for l in raw_lines:
                if not l or any(p.search(l) for p in BOILERPLATE):
                    continue
                m = CODE_LINE.match(l)
                if m and code is None and not is_updates and not is_toc and m.group(1).upper() not in CODE_BLACKLIST:
                    code = m.group(1).upper()
                    code_full = code + (f" ({m.group(2)} of {m.group(3)})" if m.group(2) else "")
                    continue
                kept.append(l)
            text = "\n".join(kept).strip()
            if is_updates or is_toc:                   # front matter: label but never inherit an algorithm code
                code = code_full = ("UPDATES" if is_updates else "TOC") + f"-p{i+1}"
            elif code is None:                         # continuation page without its own code
                base = last_code or f"P{i+1}"
                code, code_full = f"{base}-cont", f"{base} (cont.)"
            else:
                last_code = code
            if len(text) < 80:                     # cover pages etc.
                continue
            pages.append(dict(doc=title, file=pdf.name, pdf_page=i + 1, code=code, code_full=code_full,
                              base_code=code.replace("-cont", ""), raw=raw, text=text))
    return pages


def _splitter(size, overlap):
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    return RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap, separators=SEPARATORS)


# ------------------------------------------------------------------ models
_embedder = _reranker = None


def embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


def reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder(RERANK_MODEL, max_length=1024)
    return _reranker


def embed(texts, is_query=False, batch=32):
    if is_query:
        texts = [QUERY_PREFIX + t for t in texts]
    return embedder().encode(texts, batch_size=batch, normalize_embeddings=True,
                             show_progress_bar=False, convert_to_numpy=True).astype(np.float32)


# ------------------------------------------------------------------ index
SUMMARY_FILE = CACHE_DIR / "page_summaries.json"


class RAGv2:
    """contextual=None -> use LLM page descriptions if data/rag_v2/page_summaries.json exists;
    contextual=False -> plain page text only (ablation)."""

    def __init__(self, force=False, contextual=None):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.summaries = json.load(open(SUMMARY_FILE)) if SUMMARY_FILE.exists() else {}
        self.contextual = bool(self.summaries) if contextual is None else (contextual and bool(self.summaries))
        sfx = "_ctx" if self.contextual else ""
        need = ["pages.json", f"children{sfx}.json", f"child_emb{sfx}.npy", "naive_chunks.json", "naive_emb.npy"]
        if force or not all((CACHE_DIR / f).exists() for f in need):
            self.build(force)
        else:
            self.pages = json.load(open(CACHE_DIR / "pages.json"))
            self.children = json.load(open(CACHE_DIR / f"children{sfx}.json"))
            self.child_emb = np.load(CACHE_DIR / f"child_emb{sfx}.npy")
            self.naive = json.load(open(CACHE_DIR / "naive_chunks.json"))
            self.naive_emb = np.load(CACHE_DIR / "naive_emb.npy")
        from rank_bm25 import BM25Okapi
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.children])

    def _summary(self, p):
        return self.summaries.get(f"{p['file']}|{p['pdf_page']}", "") if self.contextual else ""

    def build(self, force=False):
        sfx = "_ctx" if self.contextual else ""
        if (CACHE_DIR / "pages.json").exists() and not force:
            self.pages = json.load(open(CACHE_DIR / "pages.json"))
        else:
            print("[RAGv2] parsing guideline PDFs ...")
            self.pages = parse_pages()
            json.dump(self.pages, open(CACHE_DIR / "pages.json", "w"))
        print(f"  {len(self.pages)} pages; {sum(1 for p in self.pages if not p['code'].endswith('-cont'))} with own page code; contextual={self.contextual}")
        sp_child, sp_naive = _splitter(CHILD_SIZE, CHILD_OVERLAP), _splitter(NAIVE_SIZE, NAIVE_OVERLAP)
        self.children, self.naive = [], []
        for pi, p in enumerate(self.pages):
            header = f"{p['doc']} | page {p['code_full']}\n"
            s = self._summary(p)
            if s: header += f"Context: {s}\n"
            for c in sp_child.split_text(p["text"]):
                self.children.append(dict(parent=pi, text=header + c))
            for c in sp_naive.split_text(p["raw"]):
                self.naive.append(dict(parent=pi, text=c))
        print(f"  {len(self.children)} child windows ({CHILD_SIZE}/{CHILD_OVERLAP}); {len(self.naive)} naive chunks ({NAIVE_SIZE}/{NAIVE_OVERLAP})")
        print("[RAGv2] embedding with", EMBED_MODEL)
        self.child_emb = embed([c["text"] for c in self.children])
        json.dump(self.children, open(CACHE_DIR / f"children{sfx}.json", "w"))
        np.save(CACHE_DIR / f"child_emb{sfx}.npy", self.child_emb)
        if force or not (CACHE_DIR / "naive_emb.npy").exists():
            self.naive_emb = embed([c["text"] for c in self.naive])
            json.dump(self.naive, open(CACHE_DIR / "naive_chunks.json", "w"))
            np.save(CACHE_DIR / "naive_emb.npy", self.naive_emb)
        else:
            self.naive = json.load(open(CACHE_DIR / "naive_chunks.json")); self.naive_emb = np.load(CACHE_DIR / "naive_emb.npy")
        print(f"  cached in {CACHE_DIR} (suffix '{sfx}')")

    # -------------------------------------------------------------- search
    def _page_result(self, pi, score, rank):
        p = self.pages[pi]
        return dict(kind="page", rank=rank, score=score, doc=p["doc"], file=p["file"], pdf_page=p["pdf_page"],
                    code=p["code"], code_full=p["code_full"], base_code=p["base_code"], text=p["text"],
                    summary=self._summary(p))

    def _chunk_result(self, ci, score, rank):
        c = self.naive[ci]; p = self.pages[c["parent"]]
        return dict(kind="chunk", rank=rank, score=score, doc=p["doc"], file=p["file"], pdf_page=p["pdf_page"],
                    code=p["code"], code_full=p["code_full"], base_code=p["base_code"], text=c["text"])

    def search(self, query, k=5, mode="hybrid_rerank"):
        if mode == "dense_chunk":
            q = embed([query], is_query=True)[0]
            sims = self.naive_emb @ q
            idx = np.argsort(-sims)[:k]
            return [self._chunk_result(int(i), float(sims[i]), r + 1) for r, i in enumerate(idx)]
        lists = []
        if mode in ("dense", "hybrid", "hybrid_rerank"):
            q = embed([query], is_query=True)[0]
            lists.append(np.argsort(-(self.child_emb @ q))[:N_CANDIDATES])
        if mode in ("bm25", "hybrid", "hybrid_rerank"):
            lists.append(np.argsort(-self.bm25.get_scores(tokenize(query)))[:N_CANDIDATES])
        if not lists:
            raise ValueError(f"unknown mode {mode}")
        fused = {}
        for lst in lists:
            for r, ci in enumerate(lst):
                fused[int(ci)] = fused.get(int(ci), 0.0) + 1.0 / (RRF_K + r + 1)
        parent = {}
        for ci, s in fused.items():
            p = self.children[ci]["parent"]; parent[p] = max(parent.get(p, 0.0), s)
        ranked = sorted(parent.items(), key=lambda x: -x[1])
        if mode == "hybrid_rerank":
            cand = ranked[:N_RERANK]
            scores = reranker().predict([(query, (self._summary(self.pages[p]) + "\n" + self.pages[p]["text"])[:4000]) for p, _ in cand], batch_size=8)
            ranked = sorted(((p, float(s)) for (p, _), s in zip(cand, scores)), key=lambda x: -x[1])
        return [self._page_result(p, s, r + 1) for r, (p, s) in enumerate(ranked[:k])]


def format_context(results):
    parts = []
    for r in results:
        if r["kind"] == "page":
            parts.append(f"[Source: {r['doc']}, page {r['code_full']} (PDF p.{r['pdf_page']})]\n{r['text']}")
        else:
            parts.append(f"[Source: {r['file']}, Page {r['pdf_page'] - 1}]\n{r['text']}")
    return "\n\n---\n\n".join(parts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true"); ap.add_argument("--force", action="store_true")
    ap.add_argument("--query"); ap.add_argument("--mode", default="hybrid_rerank"); ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--no-context", action="store_true", help="ignore LLM page descriptions (ablation)")
    a = ap.parse_args()
    rag = RAGv2(force=a.force, contextual=False if a.no_context else None)
    if a.query:
        for r in rag.search(a.query, k=a.k, mode=a.mode):
            print(f"#{r['rank']} {r['score']:.4f} {r['doc']} | {r['code_full']} (p.{r['pdf_page']}) :: {r['text'][:120]!r}")
