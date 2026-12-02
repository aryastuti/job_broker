import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from broker.api import create_app
from broker.config import Settings
from rag.evaluate import LOGS, evaluate, load, precision_at
from rag.preprocess import clean_log, prepare, redact, split_identifiers, tokens
from rag.retriever import NO_RESOLUTION, Retriever


@pytest.fixture(scope="module")
def retriever():
    return Retriever.from_file(LOGS)


# ---- preprocessing ---------------------------------------------------------------------------
def test_secrets_are_redacted():
    text = "DEBUG request headers: Authorization: Bearer EXAMPLE-NOT-A-REAL-TOKEN-aefb\nDEBUG env SERVICE_PASSWORD=example-password-not-real"
    out = redact(text)
    assert "EXAMPLE-NOT-A-REAL-TOKEN" not in out and "example-password" not in out
    assert "[REDACTED]" in out
    assert "bearer token expired" in redact("AuthError: bearer token expired, rejected by auth service")   # prose is untouched


def test_nothing_secret_is_indexed_or_returned(retriever):
    for d in retriever.docs:
        assert "NOT-A-REAL-TOKEN" not in d["text"] and "example-password" not in d["text"]
    res = retriever.search("Authorization: Bearer abc123SECRETxyz789\nNCCL error: unhandled system error")
    assert "abc123SECRETxyz789" not in json.dumps(res)


def test_chatter_lines_are_dropped_but_errors_kept():
    log = "INFO epoch 3 started\nDEBUG heartbeat ok\nRuntimeError: CUDA error: out of memory\nWARN slow dataloader: 3000 ms per batch"
    assert clean_log(log) == "RuntimeError: CUDA error: out of memory"
    assert clean_log("INFO only chatter here") == "INFO only chatter here"      # never return an empty document


def test_identifiers_are_split_but_nan_survives():
    assert split_identifiers("ImagePullBackOff") == "Image Pull Back Off"
    assert split_identifiers("OOMKilled") == "OOM Killed"
    assert split_identifiers("FileNotFoundError") == "File Not Found Error"
    assert split_identifiers("NaN cuDNN GiB") == "NaN cuDNN GiB"
    assert "nan" in tokens(prepare("loss is NaN"))


# ---- behaviour ---------------------------------------------------------------------------------
def test_exit_code_137_finds_oom_failures_including_ones_without_a_resolution(retriever):
    res = retriever.search("container killed with exit code 137", k=9)
    ids = [m["id"] for m in res["matches"]]
    assert set(ids[:2]) == {"F911", "F912"}                                  # the logs that literally say 137
    no_fix = [m for m in res["matches"] if m["resolution"] is None]
    assert no_fix and all(m["message"] == NO_RESOLUTION for m in no_fix)       # null + explicit message, never ""


def test_results_carry_team_resolution_and_excerpt(retriever):
    m = retriever.search("disk is full", k=3)["matches"][0]
    assert m["team"] and m["resolution"] and m["log_excerpt"] and 0 < m["score"] <= 1


@pytest.mark.parametrize("query", ["how do I reset my account password", "where can I find the quarterly report",
                                   "what is the maintenance window for the cluster", "can I run two jobs on one GPU"])
def test_out_of_scope_questions_abstain(retriever, query):
    res = retriever.search(query)
    assert res["abstained"] and res["matches"] == []


def test_identical_logs_with_different_fixes_are_both_returned(retriever):
    ids = [m["id"] for m in retriever.search("Timed out waiting for response (30000 ms)", k=3)["matches"]]
    assert {"F900", "F901"} <= set(ids)       # same log, different resolutions: the log alone cannot decide


def test_k_limits_results(retriever):
    assert len(retriever.search("token expired", k=2)["matches"]) == 2


# ---- quality gate on the supplied labelled queries --------------------------------------------
def test_supplied_queries_precision(retriever):
    r = evaluate(retriever, load("data/01c_retrieval_queries.jsonl"), verbose=False)
    assert r["labelled"] == 18 and r["abstained_correctly"] == "6/6"
    assert r["P@3"] >= 0.95 and r["P@5"] >= 0.95


def test_precision_definition():
    assert precision_at(3, ["a", "b", "x"], {"a", "b", "c"}) == pytest.approx(2 / 3)
    assert precision_at(5, ["a"], {"a"}) == pytest.approx(1 / 5)      # missing slots count as misses


def test_retriever_never_reads_expected_ids():
    src = (Path(__file__).parent.parent / "rag" / "retriever.py").read_text()
    assert "expected" not in src


# ---- HTTP endpoint ------------------------------------------------------------------------------
def test_search_endpoint(tmp_path):
    client = TestClient(create_app(str(tmp_path / "x.db"), Settings()))
    r = client.post("/retrieval/search", json={"query": "image pull keeps backing off with 401", "k": 3})
    assert r.status_code == 200 and len(r.json()["matches"]) == 3
    assert client.post("/retrieval/search", json={"query": ""}).status_code == 422
    assert client.post("/retrieval/search", json={"query": "who is the CEO"}).json()["abstained"] is True
