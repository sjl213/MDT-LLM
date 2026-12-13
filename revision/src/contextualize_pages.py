"""
Contextual page descriptions for retrieval
==========================================
NCCN algorithm pages are flowcharts whose extracted text is fragmented
(box labels, arrows, footnotes). Following the "contextual retrieval" /
doc2query idea, an LLM writes a short factual description of every page
(clinical situation covered + main recommendations). The description is
prepended to each child window before indexing (dense + BM25) and to the
page text before reranking. Judge: deepseek-v4-pro (non-thinking), T=0.

Output: data/rag_v2/page_summaries.json   {"<file>|<pdf_page>": "<description>"}
Usage:  python src/contextualize_pages.py [--workers 8] [--model deepseek-v4-pro-nothink]
"""
import os, sys, json, argparse, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.llm_client import call_llm

CACHE_DIR = Path("data/rag_v2"); OUT = CACHE_DIR / "page_summaries.json"
SYS = "You are a thoracic oncology guideline expert. Write concise, factual descriptions used to index guideline pages for retrieval."
USER = """Below is the text extracted from ONE page of an NCCN guideline. Flowchart boxes, arrows and footnotes may appear fragmented or out of order.

GUIDELINE: {doc}
PAGE CODE: {code}
PAGE TEXT:
{text}

Write a retrieval description of this page in at most 90 words covering: (1) the clinical situation it addresses (disease, stage, histology, biomarker status, treatment setting or toxicity type); (2) its main recommendations or decision rules, naming specific drugs, regimens, tests, doses or thresholds that appear on the page. If the page is a table of contents, update summary, abbreviation list or reference list, say so in one sentence. Output plain text only."""


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", default="deepseek-v4-pro-nothink"); a = ap.parse_args()
    pages = json.load(open(CACHE_DIR / "pages.json"))
    summaries = json.load(open(OUT)) if OUT.exists() else {}
    remaining_pages = [p for p in pages if f"{p['file']}|{p['pdf_page']}" not in summaries]
    print(f"{len(pages)} pages; {len(summaries)} done; {len(remaining_pages)} to describe with {a.model}")
    lock = threading.Lock()

    def work(p):
        r = call_llm(a.model, SYS, USER.format(doc=p["doc"], code=p["code_full"], text=p["text"][:9000]), temperature=0, max_tokens=300)
        return p, (r["text"].strip() if not r["error"] else "")

    n = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for fut in as_completed([ex.submit(work, p) for p in remaining_pages]):
            p, s = fut.result(); n += 1
            if s:
                with lock:
                    summaries[f"{p['file']}|{p['pdf_page']}"] = s
                    if n % 50 == 0 or n == len(remaining_pages):
                        json.dump(summaries, open(OUT, "w"), ensure_ascii=False, indent=0); print(f"  {n}/{len(remaining_pages)}", flush=True)
    json.dump(summaries, open(OUT, "w"), ensure_ascii=False, indent=0)
    print(f"saved {len(summaries)} descriptions -> {OUT}")


if __name__ == "__main__":
    main()
