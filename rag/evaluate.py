"""Evaluate retrieval: Precision@3 / @5 on labelled queries, and abstention on empty-label ones.

    python -m rag.evaluate                 # all query sets below
    python -m rag.evaluate FILE.jsonl      # one file

Expected ids are read here only, as ground truth. The retriever never sees them.
"""
import json
import sys

from .retriever import Retriever

LOGS = "data/01b_failure_logs.jsonl"
QUERY_SETS = [
    ("data/01c_retrieval_queries.jsonl", "supplied (24 queries)"),
    ("data/extra_queries.jsonl", "my paraphrases, used while tuning"),
    ("data/holdout_queries.jsonl", "holdout 1, later used for fixes (no longer unseen)"),
    ("data/holdout2_queries.jsonl", "holdout 2, run once, never tuned on"),
]


def precision_at(k, returned_ids, expected):
    """Share of the top-k slots holding a relevant id. Missing slots (fewer than k results) count as misses."""
    return sum(1 for i in returned_ids[:k] if i in expected) / k


def evaluate(retriever, queries, verbose=True):
    p3, p5, abstain_ok, empty = [], [], 0, 0
    for q in queries:
        res = retriever.search(q["query"], k=5)
        ids = [m["id"] for m in res["matches"]]
        expected = set(q["expected_ids"])
        if expected:
            p3.append(precision_at(3, ids, expected))
            p5.append(precision_at(5, ids, expected))
            if verbose and (p3[-1] < 1 or p5[-1] < 1):
                print(f"    miss {q['qid']} {q['query']!r}: P@3={p3[-1]:.2f} P@5={p5[-1]:.2f} got {ids or 'nothing (abstained)'}")
        else:
            empty += 1
            abstain_ok += res["abstained"]
            if verbose and not res["abstained"]:
                print(f"    should abstain {q['qid']} {q['query']!r}: returned {res['matches'][0]['id']} score {res['matches'][0]['score']}")
    return {"labelled": len(p3), "P@3": sum(p3) / len(p3) if p3 else None, "P@5": sum(p5) / len(p5) if p5 else None,
            "abstained_correctly": f"{abstain_ok}/{empty}"}


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv):
    retriever = Retriever.from_file(LOGS)
    sets = [(p, p) for p in argv] if argv else QUERY_SETS
    print(f"{'query set':56} {'n':>3} {'P@3':>6} {'P@5':>6}  abstain")
    for path, label in sets:
        r = evaluate(retriever, load(path), verbose=False)
        print(f"{label:56} {r['labelled']:>3} {r['P@3']:>6.3f} {r['P@5']:>6.3f}  {r['abstained_correctly']}")
        evaluate(retriever, load(path), verbose=True)


if __name__ == "__main__":
    main(sys.argv[1:])
