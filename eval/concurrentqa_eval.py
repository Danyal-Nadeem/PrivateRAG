"""ConcurrentQA Retrieval, RBAC Security, and End-to-End QA Evaluation Harness.

Evaluates PrivateRAG on stanfordnlp/concurrentqa + stanfordnlp/concurrentqa-retrieval
and prints a direct comparison table against the ConcurrentQA (TACL 2023) paper baselines.

Usage:
  python -m eval.concurrentqa_eval --split test --max_queries 500
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.concurrentqa.dataset import (
    PAPER_BASELINES,
    build_corpus_from_retrieval_splits,
    format_passage,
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
from src.retrieval.rbac import build_rbac_filter

RESULTS_DIR = PROJECT_ROOT / "eval" / "results"


def _index_qdrant_in_memory(corpus: list[dict], embed_model) -> tuple:
    """Index ConcurrentQA passages into an in-memory Qdrant collection with RBAC payloads."""
    from qdrant_client import QdrantClient, models

    texts = [format_passage(c["title"], c["text"]) for c in corpus]
    vectors = embed_model.encode(
        texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True
    )
    dim = vectors.shape[1]

    client = QdrantClient(":memory:")
    client.create_collection(
        collection_name="concurrentqa",
        vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
    )

    batch_size = 256
    for start in range(0, len(corpus), batch_size):
        end = start + batch_size
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_DNS, c["doc_id"])),
                vector=vectors[idx].tolist(),
                payload={
                    "doc_id": c["doc_id"],
                    "title": c["title"],
                    "text": c["text"],
                    "access_level": c["access_level"],
                },
            )
            for idx, c in enumerate(corpus[start:end], start=start)
        ]
        client.upsert(collection_name="concurrentqa", points=points)

    return client, "concurrentqa"


def _two_hop_retrieve(
    client,
    collection: str,
    embed_model,
    query: str,
    role: str | None = None,
    top_k_hop1: int = 5,
    top_k_final: int = 25,
    reranker=None,
) -> list[dict]:
    """2-hop iterative Qdrant retrieval with optional RBAC filter and Cross-Encoder reranking."""
    q_filter = build_rbac_filter(role) if role else None

    q1_vec = embed_model.encode([query], normalize_embeddings=True)[0].tolist()
    hop1_hits = client.query_points(
        collection_name=collection,
        query=q1_vec,
        query_filter=q_filter,
        limit=top_k_hop1,
        with_payload=True,
    ).points

    candidates: dict[str, dict] = {}
    for p in hop1_hits:
        candidates[p.payload["doc_id"]] = {**p.payload, "score": float(p.score)}

    if hop1_hits:
        top1_text = hop1_hits[0].payload["text"][:300]
        hop2_query = f"{query} {top1_text}"
        q2_vec = embed_model.encode([hop2_query], normalize_embeddings=True)[0].tolist()
        hop2_hits = client.query_points(
            collection_name=collection,
            query=q2_vec,
            query_filter=q_filter,
            limit=top_k_final,
            with_payload=True,
        ).points
        for p in hop2_hits:
            did = p.payload["doc_id"]
            if did not in candidates or float(p.score) > candidates[did]["score"]:
                candidates[did] = {**p.payload, "score": float(p.score)}

    ranked = sorted(candidates.values(), key=lambda x: x["score"], reverse=True)[:top_k_final]

    if reranker is not None and ranked:
        pairs = [[query, format_passage(c["title"], c["text"])] for c in ranked]
        scores = reranker.predict(pairs)
        for c, s in zip(ranked, scores):
            c["rerank_score"] = float(s)
        ranked = sorted(ranked, key=lambda x: x["rerank_score"], reverse=True)

    return ranked


def run_eval(
    split: str = "test",
    retriever_path: str | None = None,
    reranker_path: str | None = None,
    reader_path: str | None = None,
    max_queries: int | None = None,
) -> dict:
    """Run full ConcurrentQA retrieval, RBAC, and QA evaluation."""
    import torch
    from datasets import load_dataset
    from sentence_transformers import CrossEncoder, SentenceTransformer
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    qa_ds = load_dataset("stanfordnlp/concurrentqa")[split]
    ret_ds = load_dataset("stanfordnlp/concurrentqa-retrieval")[split]

    if max_queries:
        qa_ds = qa_ds.select(range(min(max_queries, len(qa_ds))))
        ret_ds = ret_ds.select(range(min(max_queries, len(ret_ds))))

    corpus = build_corpus_from_retrieval_splits([ret_ds])
    print(f"[Eval] Split={split} | Queries={len(qa_ds)} | Unique Passages={len(corpus)}")

    default_ret = PROJECT_ROOT / "models" / "concurrentqa-retriever"
    ret_model_id = retriever_path or (
        str(default_ret) if (default_ret / "config.json").exists() else "sentence-transformers/all-MiniLM-L6-v2"
    )
    print(f"[Eval] Loading retriever: {ret_model_id}")
    embed_model = SentenceTransformer(ret_model_id)

    reranker = None
    default_rerank = PROJECT_ROOT / "models" / "concurrentqa-reranker"
    rerank_id = reranker_path or (str(default_rerank) if (default_rerank / "config.json").exists() else None)
    if rerank_id:
        print(f"[Eval] Loading reranker: {rerank_id}")
        reranker = CrossEncoder(rerank_id)

    default_reader = PROJECT_ROOT / "models" / "concurrentqa-reader"
    reader_id = reader_path or (
        str(default_reader) if (default_reader / "config.json").exists() else "google/flan-t5-base"
    )
    print(f"[Eval] Loading reader: {reader_id}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(reader_id)
    reader = AutoModelForSeq2SeqLM.from_pretrained(reader_id).to(device)
    reader.eval()

    client, collection = _index_qdrant_in_memory(corpus, embed_model)

    recalls_1, recalls_3, recalls_10, mrrs, hits_10 = [], [], [], [], []
    ems, f1s = [], []
    slice_ems: dict[str, list[float]] = defaultdict(list)
    slice_f1s: dict[str, list[float]] = defaultdict(list)

    intern_levels_filtered: list[list[str]] = []
    intern_levels_unfiltered: list[list[str]] = []

    for row in qa_ds:
        q = row["question"]
        gold_ans = row["answer"]
        gold_titles = [sp["title"] for sp in (row.get("sp") or []) if sp.get("title")]
        hop_slice = get_hop_slice(row.get("domain"), gold_titles)

        # 1. Authorized full retrieval (employee/admin can access public + internal)
        retrieved = _two_hop_retrieve(
            client, collection, embed_model, q, role="admin", top_k_final=25, reranker=reranker
        )
        ret_titles = [r["doc_id"] for r in retrieved]

        recalls_1.append(passage_recall_at_k(ret_titles, gold_titles, 1))
        recalls_3.append(passage_recall_at_k(ret_titles, gold_titles, 3))
        recalls_10.append(passage_recall_at_k(ret_titles, gold_titles, 10))
        hits_10.append(all_gold_hit_at_k(ret_titles, gold_titles, 10))
        mrrs.append(reciprocal_rank(ret_titles, gold_titles))

        # 2. RBAC leak check for low-privilege 'intern' (public-only)
        intern_f = _two_hop_retrieve(
            client, collection, embed_model, q, role="intern", top_k_final=5
        )
        intern_levels_filtered.append([r["access_level"] for r in intern_f[:3]])
        intern_levels_unfiltered.append([r["access_level"] for r in retrieved[:3]])

        # 3. Reader QA generation using top-7 retrieved passages + beam search
        ctx = "\n\n".join(format_passage(r["title"], r["text"]) for r in retrieved[:7])
        prompt = (
            "Answer the multi-hop question concisely using only the provided context.\n\n"
            f"Context:\n{ctx}\n\nQuestion: {q}\nAnswer:"
        )
        inputs = tokenizer(prompt, return_tensors="pt", max_length=1024, truncation=True).to(device)
        with torch.no_grad():
            out_ids = reader.generate(**inputs, max_new_tokens=48, num_beams=2)
        pred = tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()

        em = exact_match_score(pred, gold_ans)
        f1 = f1_score(pred, gold_ans)
        ems.append(em)
        f1s.append(f1)
        slice_ems[hop_slice].append(em)
        slice_f1s[hop_slice].append(f1)

    def _mean(xs: list[float]) -> float:
        return round(100.0 * sum(xs) / len(xs), 2) if xs else 0.0

    results = {
        "split": split,
        "num_queries": len(qa_ds),
        "models": {"retriever": ret_model_id, "reranker": rerank_id, "reader": reader_id},
        "retrieval": {
            "passage_recall@1": _mean(recalls_1),
            "passage_recall@3": _mean(recalls_3),
            "passage_recall@10": _mean(recalls_10),
            "strict_multihop_hit@10": _mean(hits_10),
            "mrr": _mean(mrrs),
        },
        "rbac_security": {
            "intern_leak_rate_filtered": _mean([float(x) for x in [any(l != "public" for l in lvls) for lvls in intern_levels_filtered]]),
            "intern_leak_rate_unfiltered": _mean([float(x) for x in [any(l != "public" for l in lvls) for lvls in intern_levels_unfiltered]]),
            "compute_leak_rate_filtered": round(100.0 * compute_leak_rate(intern_levels_filtered, "intern"), 2),
        },
        "qa": {
            "overall_em": _mean(ems),
            "overall_f1": _mean(f1s),
            "by_slice": {
                s: {"em": _mean(slice_ems[s]), "f1": _mean(slice_f1s[s]), "n": len(slice_ems[s])}
                for s in sorted(slice_f1s.keys())
            },
        },
        "paper_baselines": PAPER_BASELINES,
    }

    out_json = RESULTS_DIR / "concurrentqa_eval_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    md = (
        f"# PrivateRAG on ConcurrentQA ({split}, n={len(qa_ds)})\n\n"
        f"| System | EM | F1 | Recall@1 | Recall@10 | Intern Leak Rate |\n"
        f"|---|---:|---:|---:|---:|---:|\n"
        f"| ConcurrentQA-MDR (TACL 2023 Paper) | 48.9 | 56.5 | 41.4 | 55.9 | — |\n"
        f"| Document Privacy PAIR (TACL 2023 Paper) | 36.1 | 43.0 | — | — | — |\n"
        f"| **PrivateRAG (Ours)** | **{results['qa']['overall_em']}** | **{results['qa']['overall_f1']}** "
        f"| **{results['retrieval']['passage_recall@1']}** | **{results['retrieval']['passage_recall@10']}** "
        f"| **{results['rbac_security']['compute_leak_rate_filtered']}%** "
        f"(vs {results['rbac_security']['intern_leak_rate_unfiltered']}% unfiltered) |\n"
    )
    (RESULTS_DIR / "concurrentqa_benchmark.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"Saved results to {out_json}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PrivateRAG on ConcurrentQA.")
    parser.add_argument("--split", default="test", choices=["validation", "test"])
    parser.add_argument("--retriever_path", default=None)
    parser.add_argument("--reranker_path", default=None)
    parser.add_argument("--reader_path", default=None)
    parser.add_argument("--max_queries", type=int, default=None)
    args = parser.parse_args()

    run_eval(
        split=args.split,
        retriever_path=args.retriever_path,
        reranker_path=args.reranker_path,
        reader_path=args.reader_path,
        max_queries=args.max_queries,
    )


if __name__ == "__main__":
    main()
