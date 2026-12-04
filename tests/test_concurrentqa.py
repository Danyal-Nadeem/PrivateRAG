"""Unit tests for ConcurrentQA adapter and metrics (no network/GPU required)."""
from __future__ import annotations

from src.concurrentqa.dataset import (
    build_corpus_from_retrieval_splits,
    build_reader_examples,
    build_retrieval_triplets,
    classify_passage_access_level,
    get_hop_slice,
)
from src.concurrentqa.metrics import (
    all_gold_hit_at_k,
    compute_leak_rate,
    exact_match_score,
    f1_score,
    passage_recall_at_k,
    reciprocal_rank,
)


def test_classify_passage_access_level():
    assert classify_passage_access_level("e856_p1") == "internal"
    assert classify_passage_access_level("e2934_p5", domain=0) == "internal"
    assert classify_passage_access_level("Atlanta") == "public"
    assert classify_passage_access_level("Margaret Thatcher", domain=1) == "public"


def test_get_hop_slice():
    assert get_hop_slice([0, 0]) == "EE"
    assert get_hop_slice([0, 1]) == "EW"
    assert get_hop_slice([1, 0]) == "WE"
    assert get_hop_slice([1, 1]) == "WW"
    assert get_hop_slice(None, ["Atlanta", "e856_p1"]) == "WE"


def test_corpus_triplets_and_reader_builders():
    ret_rows = [
        {
            "_id": "PAIRIDX:1",
            "question": "Where did Alice work?",
            "pos_paras": [{"title": "e10_p1", "text": "Alice worked at Enron."}],
            "neg_paras": [{"title": "Atlanta", "text": "Atlanta is a city."}],
        }
    ]
    qa_rows = [
        {
            "_id": "PAIRIDX:1",
            "question": "Where did Alice work?",
            "answer": "Enron",
            "domain": [0, 1],
            "sp": [{"title": "e10_p1", "sents": ["Alice worked at Enron."]}],
        }
    ]

    corpus = build_corpus_from_retrieval_splits([ret_rows])
    assert len(corpus) == 2
    by_id = {c["doc_id"]: c for c in corpus}
    assert by_id["e10_p1"]["access_level"] == "internal"
    assert by_id["Atlanta"]["access_level"] == "public"

    triplets = build_retrieval_triplets(ret_rows)
    assert len(triplets) == 1
    assert "negative" in triplets[0]

    examples = build_reader_examples(qa_rows, {"PAIRIDX:1": ret_rows[0]})
    assert len(examples) == 1
    assert examples[0]["target_text"] == "Enron"
    assert examples[0]["hop_slice"] == "EW"
    assert "Atlanta is a city." in examples[0]["input_text"]


def test_metrics_em_f1_recall_and_leak():
    assert exact_match_score("The 30-minute!", "30-minute") == 1.0
    assert f1_score("30 minute meeting", "30 minute") > 0.7
    assert passage_recall_at_k(["a", "b", "c"], ["b", "d"], k=2) == 0.5
    assert all_gold_hit_at_k(["a", "b", "c"], ["a", "c"], k=3) == 1.0
    assert reciprocal_rank(["x", "b", "c"], ["b", "c"]) == 0.5
    assert compute_leak_rate([["public", "public"], ["public", "internal"]], "intern") == 0.5
    assert compute_leak_rate([["public", "internal"]], "employee") == 0.0
