"""
Evaluate the Traffic Rules Assistant.

Part 1 (search, no API key needed):
    python eval/evaluate.py
  Compares 4 search setups on the questions in eval/test_set.json and reports
  Hit Rate@k and MRR (see the bottom of this file for what they mean).

Part 2 (answers, needs your Gemini key):
    python eval/evaluate.py --answers                          (hybrid only)
  python eval/evaluate.py --answers --modes all --no-rewrite (compare FAISS, BM25, hybrid answers)
  Runs the full app pipeline (AI rewrite + hybrid search + Gemini) and checks
  each answer for the expected fine, and "I don't know" on out-of-scope questions.
  Uses GOOGLE_API_KEY from the environment or .streamlit/secrets.toml.

Results are written to eval/results/.
"""

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import rag  # noqa: E402

TEST_SET = ROOT / "eval" / "test_set.json"
OUT = ROOT / "eval" / "results"

# The 4 setups we compare. Only the search part changes.
CONFIGS = {
    "v1: FAISS only, plain (first version)": dict(mode="faiss", expand=False, neighbours=False, k=4),
    "FAISS only (meaning)":                  dict(mode="faiss", expand=True, neighbours=True, k=6),
    "BM25 only (keywords)":                  dict(mode="bm25", expand=True, neighbours=True, k=6),
    "Hybrid: FAISS + BM25 (current app)":    dict(mode="hybrid", expand=True, neighbours=True, k=6),
}


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower())


def is_right_chunk(text: str, evidence: list[list[str]]) -> bool:
    t = norm(text)
    return any(all(norm(w) in t for w in group) for group in evidence)


def first_hit_rank(hits, evidence):
    """1-based position of the first right chunk, or None if none was found."""
    for pos, (doc, _) in enumerate(hits, 1):
        if is_right_chunk(doc.page_content, evidence):
            return pos
    return None


def load_questions():
    return json.loads(TEST_SET.read_text(encoding="utf-8"))["questions"]


def evaluate_search(index, questions, which: str):
    # out-of-scope questions have no right chunk, so they are left out here
    scored = [q for q in questions if q["evidence"] and (which == "all" or q.get("set") == which)]
    summary, rows = [], []
    for name, cfg in CONFIGS.items():
        k = cfg["k"]
        ranks = []
        for q in scored:
            hits = index.search(q["question"], k=k, mode=cfg["mode"], expand=cfg["expand"], neighbours=cfg["neighbours"])
            r = first_hit_rank(hits, q["evidence"])
            ranks.append(r)
            rows.append({"setup": name, "id": q["id"], "type": q["type"], "question": q["question"],
                         "found": r is not None, "rank": r or ""})
        hit_rate = sum(r is not None for r in ranks) / len(ranks)
        mrr = sum(1 / r for r in ranks if r) / len(ranks)
        missed = [q["id"] for q, r in zip(scored, ranks) if r is None]
        summary.append({"questions_set": which, "setup": name, "k": k, "questions": len(ranks), "found": sum(r is not None for r in ranks),
                        "hit_rate": round(hit_rate, 3), "mrr": round(mrr, 3), "missed_ids": missed})
    return summary, rows


def get_api_key():
    key = os.getenv("GOOGLE_API_KEY")
    if key:
        return key
    secrets = ROOT / ".streamlit" / "secrets.toml"
    if secrets.exists():
        m = re.search(r'^\s*GOOGLE_API_KEY\s*=\s*"([^"]+)"', secrets.read_text(), re.M)
        if m:
            return m.group(1)
    sys.exit("No GOOGLE_API_KEY found (env var or .streamlit/secrets.toml).")


def evaluate_answers(index, questions, pause: float, modes: list[str], use_rewrite: bool):
    key = get_api_key()
    models = ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash"]
    llms = [(m, rag.make_llm(m, key, 0.1, "low")) for m in models]
    rewrite_llms = [(m, rag.make_llm(m, key, 0.0, "low")) for m in ["gemini-3.5-flash-lite", "gemini-3.8-flash"]]
    rows = []
    for mode, q in [(m, q) for m in modes for q in questions]:
        rewritten = rag.rewrite_query(rewrite_llms, q["question"]) if use_rewrite else None
        hits = index.search(q["question"], k=6, rewritten=rewritten, mode=mode)
        try:
            answer = "".join(rag.stream_with_fallback(llms, q["question"], [d for d, _ in hits]))
        except Exception as e:
            answer = f"ERROR: {e}"
        a = norm(answer)
        refused = "don't know" in a or "do not know" in a
        if q["evidence"]:
            correct = (not refused) and any(norm(w) in a for w in q["answer_any"])
        else:
            correct = refused  # out of scope: the right answer is "I don't know"
        rows.append({"search": mode, "id": q["id"], "type": q["type"], "question": q["question"], "expected": q["answer"],
                     "searched_as": rewritten, "answer": answer.strip(), "auto_check": "PASS" if correct else "CHECK",
                     "your_verdict (correct/partial/wrong)": ""})
        print(f"[{rows[-1]['auto_check']}] {mode:6} {q['id']:>2}. {q['question']}")
        time.sleep(pause)  # stay under the free-tier rate limit
    return rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", action="store_true", help="also test the full answers with Gemini (needs API key)")
    ap.add_argument("--pause", type=float, default=4.0, help="seconds to wait between Gemini calls")
    ap.add_argument("--modes", default="hybrid", help='search(es) for --answers: hybrid, faiss, bm25 or all')
    ap.add_argument("--no-rewrite", action="store_true", help="skip the AI spelling fix (fairer search comparison)")
    args = ap.parse_args()

    questions = load_questions()
    print("Building the index (same settings as the app)...")
    chunks = rag.split_docs(rag.load_pdfs(ROOT / "data"))
    index = rag.build_index(chunks, rag.get_embeddings())

    all_summary, all_rows = [], []
    for which, title in [("dev", "Questions 1-30 (used while improving the search, so optimistic)"),
                         ("new", "Questions 33-40 (written afterwards, never used for tuning)")]:
        summary, rows = evaluate_search(index, questions, which)
        all_summary += summary; all_rows += rows
        print(f"\nSEARCH RESULTS: {title}")
        print(f"{'Setup':42} {'k':>2} {'Found':>7} {'Hit rate':>9} {'MRR':>6}")
        for s in summary:
            print(f"{s['setup']:42} {s['k']:>2} {s['found']:>3}/{s['questions']:<3} {s['hit_rate']:>9.0%} {s['mrr']:>6.2f}   missed: {s['missed_ids']}")
    write_csv(OUT / "search_per_question.csv", all_rows)
    (OUT / "search_summary.json").write_text(json.dumps(all_summary, indent=2))

    if args.answers:
        print("\nANSWER CHECK (full pipeline with Gemini)")
        modes = ["faiss", "bm25", "hybrid"] if args.modes == "all" else [m.strip() for m in args.modes.split(",")]
        arows = evaluate_answers(index, questions, args.pause, modes, use_rewrite=not args.no_rewrite)
        write_csv(OUT / "answers.csv", arows)
        for m in modes:
            mine = [r for r in arows if r["search"] == m]
            print(f"Auto-check {m:6}: {sum(r['auto_check'] == 'PASS' for r in mine)}/{len(mine)} passed")
        print("\nOpen eval/results/answers.csv and fill in your own verdict:")
        print("the auto-check only looks for the expected number or 'I don't know', so read every answer yourself.")


if __name__ == "__main__":
    main()

# What the numbers mean
# - Hit rate@k: share of questions where at least one of the k chunks sent to Gemini
#   contains the right rule. 27 of 30 = 90%.
# - MRR (Mean Reciprocal Rank): how HIGH the first right chunk is. 1st place = 1,
#   2nd = 0.5, 3rd = 0.33 ... not found = 0. Then the average over all questions.
