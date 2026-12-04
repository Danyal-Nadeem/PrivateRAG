"""ConcurrentQA dataset adapter for PrivateRAG.

Maps stanfordnlp/concurrentqa and stanfordnlp/concurrentqa-retrieval into:
  1. Deduplicated passages tagged with PrivateRAG access levels:
       - 'public'   : Wikipedia articles (domain == 1)
       - 'internal' : Private Enron emails (title matches ^e\\d+_p\\d+$, domain == 0)
  2. Training triplets (query, positive_passage, hard_negative_passages)
     for bi-encoder / cross-encoder fine-tuning.
  3. Seq2Seq QA examples (question + context -> answer) for reader fine-tuning.
"""
from __future__ import annotations

import re
from typing import Iterable

ENRON_TITLE_RE = re.compile(r"^e\d+_p\d+$")

# Paper baselines from Arora et al., TACL 2023 (Table 2 & Table 6)
PAPER_BASELINES = {
    "ConcurrentQA-MDR (Overall)": {"em": 48.9, "f1": 56.5, "ee_f1": 49.5, "ew_f1": 66.4, "we_f1": 41.8, "ww_f1": 68.3},
    "HotpotQA-MDR (No Privacy)": {"em": 45.0, "f1": 53.0, "ee_f1": 28.7, "ew_f1": 61.7, "we_f1": 41.1, "ww_f1": 81.3},
    "Document Privacy (PAIR)": {"em": 36.1, "f1": 43.0},
    "Query Privacy (PAIR)": {"em": 19.1, "f1": 23.8},
    "BM25 Sparse Baseline": {"em": 33.2, "f1": 40.8, "ee_f1": 44.2, "ew_f1": 30.7, "we_f1": 50.2, "ww_f1": 30.5},
    "Oracle (Gold Passages)": {"em": 74.1, "f1": 83.4, "ee_f1": 66.5, "ew_f1": 87.5, "we_f1": 89.4, "ww_f1": 90.4},
    "Avg-PR@1 (OOD)": {"recall_at_1": 41.4},
    "Avg-PR@10 (OOD)": {"recall_at_10": 55.9},
    "Avg-PR@25 (OOD)": {"recall_at_25": 63.3},
}


def classify_passage_access_level(title: str, domain: int | None = None) -> str:
    """Return PrivateRAG access_level ('internal' for Enron email, 'public' for Wikipedia)."""
    if domain is not None:
        return "internal" if domain == 0 else "public"
    return "internal" if ENRON_TITLE_RE.match(title.strip()) else "public"


def get_hop_slice(domains: list[int] | None, titles: list[str] | None = None) -> str:
    """Return the ConcurrentQA 2-hop domain slice: EE, EW, WE, or WW."""
    tags: list[str] = []
    if domains and len(domains) >= 2:
        tags = ["E" if d == 0 else "W" for d in domains[:2]]
    elif titles and len(titles) >= 2:
        tags = ["E" if ENRON_TITLE_RE.match(t.strip()) else "W" for t in titles[:2]]
    if len(tags) == 2:
        return "".join(tags)
    return "OTHER"


def format_passage(title: str, text: str) -> str:
    """Format a passage with its title for embedding and reader input."""
    return f"Title: {title.strip()}\n{text.strip()}"


def build_corpus_from_retrieval_splits(splits: Iterable[Iterable[dict]]) -> list[dict]:
    """Extract deduplicated passages from concurrentqa-retrieval pos_paras and neg_paras.

    Returns a list of dicts with keys:
      doc_id, title, text, access_level, chunk_index
    """
    seen: dict[str, dict] = {}
    for split in splits:
        for row in split:
            for key in ("pos_paras", "neg_paras"):
                for para in row.get(key, []) or []:
                    title = (para.get("title") or "").strip()
                    text = (para.get("text") or "").strip()
                    if not title or not text:
                        continue
                    if title not in seen:
                        seen[title] = {
                            "doc_id": title,
                            "title": title,
                            "text": text,
                            "access_level": classify_passage_access_level(title),
                            "chunk_index": 0,
                        }
    return list(seen.values())


def build_retrieval_triplets(
    retrieval_split: Iterable[dict],
    max_negatives_per_pos: int = 3,
) -> list[dict]:
    """Build (query, pos, neg) triplets from stanfordnlp/concurrentqa-retrieval."""
    triplets: list[dict] = []
    for row in retrieval_split:
        question = (row.get("question") or "").strip()
        pos_paras = row.get("pos_paras") or []
        neg_paras = row.get("neg_paras") or []
        if not question or not pos_paras:
            continue

        negs = [format_passage(p["title"], p["text"]) for p in neg_paras[:max_negatives_per_pos] if p.get("text")]
        for pos in pos_paras:
            if not pos.get("text"):
                continue
            pos_str = format_passage(pos["title"], pos["text"])
            if negs:
                for neg_str in negs:
                    triplets.append({"query": question, "positive": pos_str, "negative": neg_str})
            else:
                triplets.append({"query": question, "positive": pos_str})
    return triplets


def build_reader_examples(
    qa_split: Iterable[dict],
    retrieval_by_id: dict[str, dict] | None = None,
    max_distractors: int = 3,
) -> list[dict]:
    """Build Seq2Seq QA training examples (input_text -> target_text) from concurrentqa.

    Combines gold supporting paragraphs with hard-negative distractor paragraphs
    (when retrieval_by_id is provided) so the reader learns to ignore distractors.
    """
    examples: list[dict] = []
    for row in qa_split:
        qid = row.get("_id", "")
        question = (row.get("question") or "").strip()
        answer = (row.get("answer") or "").strip()
        if not question or not answer:
            continue

        passages: list[str] = []
        seen_titles: set[str] = set()

        for sp in row.get("sp") or []:
            title = (sp.get("title") or "").strip()
            sents = sp.get("sents") or []
            if title and sents and title not in seen_titles:
                seen_titles.add(title)
                passages.append(format_passage(title, " ".join(sents)))

        if retrieval_by_id and qid in retrieval_by_id:
            ret_row = retrieval_by_id[qid]
            for neg in (ret_row.get("neg_paras") or [])[:max_distractors]:
                title = (neg.get("title") or "").strip()
                text = (neg.get("text") or "").strip()
                if title and text and title not in seen_titles:
                    seen_titles.add(title)
                    passages.append(format_passage(title, text))

        if not passages:
            continue

        context_block = "\n\n".join(passages)
        input_text = (
            "Answer the multi-hop question concisely using only the provided context.\n\n"
            f"Context:\n{context_block}\n\n"
            f"Question: {question}\nAnswer:"
        )
        examples.append({
            "id": qid,
            "input_text": input_text,
            "target_text": answer,
            "hop_slice": get_hop_slice(row.get("domain")),
        })
    return examples
