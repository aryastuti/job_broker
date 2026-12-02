"""Hybrid retriever over historical failures: BM25 + char n-gram TF-IDF + concept overlap.

No external services or model downloads. Ground-truth ids from the evaluation files are never
used here; they only appear in evaluate.py.
"""
import json
import math
from collections import Counter

from .concepts import concept_support, concepts_of
from .preprocess import prepare, redact, tokens

NO_RESOLUTION = "No resolution was recorded for this historical failure."


def _ngrams(text: str, sizes=(3, 4, 5)) -> Counter:
    grams = Counter()
    for word in text.lower().split():
        padded = f" {word} "
        for n in sizes:
            for i in range(len(padded) - n + 1):
                grams[padded[i:i + n]] += 1
    return grams


class Retriever:
    # Weights are a starting point chosen by reasoning, then checked on the labelled queries and
    # on data/extra_queries.jsonl (see rag/evaluate.py). Not a per-query fit.
    W_BM25, W_CHAR, W_CONCEPT = 0.5, 0.3, 0.2
    MIN_SCORE = 0.20            # if even the BEST match scores below this, abstain (return nothing)
    K1, B = 1.5, 0.75

    def __init__(self, records, index_resolutions=True):
        self.docs = []
        for r in records:
            log = prepare(r["log"])
            resolution = (r.get("resolution") or "").strip()
            text = f"{log}\n{resolution}" if index_resolutions else log
            self.docs.append({"id": r["id"], "team": r.get("team"), "resolution": resolution or None,
                              "excerpt": " | ".join(log.split("\n"))[:300], "text": text,
                              "tokens": tokens(text), "grams": _ngrams(text),
                              # concepts describe the *symptom*, so they come from the log only;
                              # resolutions are advice ("retry with backoff", "gradient checkpointing")
                              "concepts": concepts_of(log)})
        self._build()

    @classmethod
    def from_file(cls, path, **kw):
        with open(path) as f:
            return cls([json.loads(line) for line in f if line.strip()], **kw)

    def _build(self):
        n = len(self.docs)
        self.avg_len = sum(len(d["tokens"]) for d in self.docs) / n
        df = Counter(t for d in self.docs for t in set(d["tokens"]))
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.unknown_idf = math.log(1 + (n + 0.5) / 0.5)          # a word no document has: rarest possible
        gdf = Counter(g for d in self.docs for g in d["grams"])
        self.gidf = {g: math.log((1 + n) / (1 + c)) + 1 for g, c in gdf.items()}
        for d in self.docs:
            d["tf_listing"] = Counter(d["tokens"])
            d["vec"] = self._tfidf(d["grams"])

    def _tfidf(self, grams):
        vec = {g: (1 + math.log(c)) * self.gidf.get(g, 1.0) for g, c in grams.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {g: v / norm for g, v in vec.items()}

    # ---- signals, each in [0, 1] ---------------------------------------------------------------
    def _bm25(self, q_tokens, d):
        """BM25 divided by the best possible score for this query, i.e. the weighted share of the
        query's words that the document covers. Words found in no document count in the
        denominator, so a query about something the knowledge base never mentions scores low."""
        score = best = 0.0
        length = len(d["tokens"])
        for t in set(q_tokens):
            idf = self.idf.get(t, self.unknown_idf)
            best += idf * (self.K1 + 1)
            tf = d["tf_listing"].get(t, 0)
            if tf:
                score += idf * tf * (self.K1 + 1) / (tf + self.K1 * (1 - self.B + self.B * length / self.avg_len))
        return score / best if best else 0.0

    @staticmethod
    def _concept(q_support, d):
        """Share of the query's concept evidence that this document also has."""
        total = sum(q_support.values())
        return sum(n for c, n in q_support.items() if c in d["concepts"]) / total if total else 0.0

    def search(self, query: str, k: int = 5):
        text = prepare(query)
        echoed = redact(query)      # the response repeats the query: never repeat a secret
        q_tokens, q_grams, q_support = tokens(text), self._tfidf(_ngrams(text)), concept_support(text)
        q_concepts = frozenset(q_support)
        scored = []
        for d in self.docs:
            bm25 = self._bm25(q_tokens, d)
            char = sum(w * d["vec"].get(g, 0.0) for g, w in q_grams.items())
            concept = self._concept(q_support, d)
            final = self.W_BM25 * bm25 + self.W_CHAR * char + self.W_CONCEPT * concept
            scored.append((final, d["id"], d, bm25, char, concept))
        scored.sort(key=lambda s: (-s[0], s[1]))
        best = scored[0][0] if scored else 0.0
        if best < self.MIN_SCORE:
            return {"query": echoed, "abstained": True, "concepts": sorted(q_concepts), "matches": [],
                    "message": "No similar historical failure found; the knowledge base does not seem to cover this."}
        matches = []
        for final, _id, d, bm25, char, concept in scored[:k]:
            m = {"id": d["id"], "score": round(final, 4), "team": d["team"], "resolution": d["resolution"],
                 "log_excerpt": d["excerpt"],
                 "signals": {"bm25": round(bm25, 3), "char_tfidf": round(char, 3), "concept": round(concept, 3)}}
            if d["resolution"] is None:
                m["message"] = NO_RESOLUTION
            matches.append(m)
        return {"query": echoed, "abstained": False, "concepts": sorted(q_concepts), "matches": matches}
