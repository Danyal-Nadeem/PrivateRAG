"""Fine-tune a dense Bi-Encoder retriever (and optional Cross-Encoder reranker)
on stanfordnlp/concurrentqa-retrieval.

Designed for Google Colab / Kaggle GPU.
Outputs:
  models/concurrentqa-retriever/   (fine-tuned bi-encoder)
  models/concurrentqa-reranker/    (optional fine-tuned cross-encoder)

Usage:
  python -m src.concurrentqa.train_retriever --epochs 2 --batch_size 32
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.concurrentqa.dataset import build_retrieval_triplets, format_passage


def train_bi_encoder(
    model_name: str = "BAAI/bge-base-en-v1.5",
    output_dir: str | Path = PROJECT_ROOT / "models" / "concurrentqa-retriever",
    epochs: int = 2,
    batch_size: int = 8,
    grad_accum: int = 4,
    lr: float = 2e-5,
    max_seq_length: int = 256,
    max_samples: int | None = None,
) -> Path:
    """Fine-tune a SentenceTransformer bi-encoder with MultipleNegativesRankingLoss."""
    import gc
    import torch
    from datasets import Dataset, load_dataset
    from sentence_transformers import (
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
    )
    from sentence_transformers.losses import MultipleNegativesRankingLoss

    print("[Retriever] Loading stanfordnlp/concurrentqa-retrieval...")
    ds = load_dataset("stanfordnlp/concurrentqa-retrieval")
    triplets = build_retrieval_triplets(ds["train"], max_negatives_per_pos=1)
    if max_samples:
        triplets = triplets[:max_samples]

    print(f"[Retriever] Training triplets: {len(triplets)}")
    train_dataset = Dataset.from_list(triplets)

    model = SentenceTransformer(model_name)
    model.max_seq_length = max_seq_length
    loss = MultipleNegativesRankingLoss(model)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16

    args = SentenceTransformerTrainingArguments(
        output_dir=str(output_path),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        warmup_steps=0.1,
        bf16=use_bf16,
        fp16=use_fp16,
        logging_steps=100,
        save_strategy="epoch",
        save_total_limit=1,
        report_to="none",
    )

    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        loss=loss,
    )
    trainer.train()
    model.save_pretrained(str(output_path))
    print(f"[Retriever] Saved fine-tuned bi-encoder to {output_path}")

    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return output_path


def train_cross_encoder(
    model_name: str = "BAAI/bge-reranker-base",
    output_dir: str | Path = PROJECT_ROOT / "models" / "concurrentqa-reranker",
    epochs: int = 1,
    batch_size: int = 32,
    lr: float = 2e-5,
    max_samples: int | None = 30000,
) -> Path:
    """Fine-tune a CrossEncoder reranker on positive and hard-negative passages."""
    from datasets import load_dataset
    from sentence_transformers import CrossEncoder, InputExample
    from torch.utils.data import DataLoader

    print(f"[Reranker] Loading stanfordnlp/concurrentqa-retrieval...")
    ds = load_dataset("stanfordnlp/concurrentqa-retrieval")

    examples: list[InputExample] = []
    for row in ds["train"]:
        q = (row.get("question") or "").strip()
        if not q:
            continue
        for pos in row.get("pos_paras") or []:
            if pos.get("text"):
                examples.append(InputExample(texts=[q, format_passage(pos["title"], pos["text"])], label=1.0))
        for neg in (row.get("neg_paras") or [])[:2]:
            if neg.get("text"):
                examples.append(InputExample(texts=[q, format_passage(neg["title"], neg["text"])], label=0.0))

    random.seed(42)
    random.shuffle(examples)
    if max_samples:
        examples = examples[:max_samples]

    print(f"[Reranker] Training pairs: {len(examples)}")
    model = CrossEncoder(model_name, num_labels=1, max_length=512)
    loader = DataLoader(examples, shuffle=True, batch_size=batch_size)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    model.fit(
        train_dataloader=loader,
        epochs=epochs,
        warmup_steps=max(50, int(len(loader) * 0.1)),
        optimizer_params={"lr": lr},
        output_path=str(output_path),
        show_progress_bar=True,
    )
    model.save(str(output_path))
    print(f"[Reranker] Saved fine-tuned cross-encoder to {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune ConcurrentQA retriever & reranker.")
    parser.add_argument("--retriever_model", default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--reranker_model", default="BAAI/bge-reranker-base")
    parser.add_argument("--retriever_output_dir", default=str(PROJECT_ROOT / "models" / "concurrentqa-retriever"))
    parser.add_argument("--reranker_output_dir", default=str(PROJECT_ROOT / "models" / "concurrentqa-reranker"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_seq_length", type=int, default=256)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--skip_bi_encoder", action="store_true")
    parser.add_argument("--skip_reranker", action="store_true")
    args = parser.parse_args()

    if not args.skip_bi_encoder:
        train_bi_encoder(
            model_name=args.retriever_model,
            output_dir=args.retriever_output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            max_seq_length=args.max_seq_length,
            max_samples=args.max_samples,
        )
    if not args.skip_reranker:
        train_cross_encoder(
            model_name=args.reranker_model,
            output_dir=args.reranker_output_dir,
            epochs=1,
            batch_size=max(8, args.batch_size),
            lr=args.lr,
            max_samples=args.max_samples or 30000,
        )


if __name__ == "__main__":
    main()
