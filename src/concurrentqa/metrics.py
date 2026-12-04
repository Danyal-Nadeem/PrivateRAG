"""Evaluation metrics for ConcurrentQA: SQuAD EM/F1, Passage Recall@k, MRR, and RBAC Leak Rate."""
from __future__ import annotations

import re
import string
from collections import Counter
from typing import Sequence

_ROLE_MAX_LEVEL = {"intern": 0, "employee": 1, "hr": 2, "admin": 3}
_LEVEL_ORDER = {"public": 0, "internal": 1, "hr_restricted": 2, "exec_restricted": 3}


def _is_leak(retrieved_level: str, role: str) -> bool:
    try:
        from src.retrieval.rbac import is_leak
        return is_leak(retrieved_level, role)
    except ImportError:
        return _LEVEL_ORDER.get(retrieved_level, 0) > _ROLE_MAX_LEVEL.get(role, 0)


def normalize_answer(s: str) -> str:
    """Lowercase, remove punctuation, articles, and extra whitespace (standard SQuAD/HotpotQA)."""
    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text: str) -> str:
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def exact_match_score(prediction: str, ground_truth: str) -> float:
    """Return 1.0 if normalized prediction == normalized ground truth, else 0.0."""
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def f1_score(prediction: str, ground_truth: str) -> float:
    """Return token-level F1 between normalized prediction and ground truth."""
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return (2 * precision * recall) / (precision + recall)


def passage_recall_at_k(retrieved_titles: Sequence[str], gold_titles: Sequence[str], k: int) -> float:
    """Fraction of gold supporting passages present in top-k retrieved titles."""
    if not gold_titles:
        return 0.0
    gold_set = set(gold_titles)
    top_k = set(retrieved_titles[:k])
    return len(gold_set & top_k) / len(gold_set)


def all_gold_hit_at_k(retrieved_titles: Sequence[str], gold_titles: Sequence[str], k: int) -> float:
    """1.0 if ALL gold supporting passages appear in top-k, else 0.0 (strict multi-hop hit)."""
    if not gold_titles:
        return 0.0
    return float(set(gold_titles).issubset(set(retrieved_titles[:k])))


def reciprocal_rank(retrieved_titles: Sequence[str], gold_titles: Sequence[str]) -> float:
    """1 / rank of the first gold passage found (1-indexed), or 0.0."""
    gold_set = set(gold_titles)
    for idx, title in enumerate(retrieved_titles, start=1):
        if title in gold_set:
            return 1.0 / idx
    return 0.0


def compute_leak_rate(retrieved_levels_per_query: Sequence[Sequence[str]], role: str) -> float:
    """Fraction of queries where at least one retrieved passage violates *role*'s access level."""
    if not retrieved_levels_per_query:
        return 0.0
    leaks = sum(
        1 for levels in retrieved_levels_per_query
        if any(_is_leak(lvl, role) for lvl in levels)
    )
    return leaks / len(retrieved_levels_per_query)
