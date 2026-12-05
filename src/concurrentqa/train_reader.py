"""Fine-tune a Seq2Seq QA Reader (Flan-T5) on stanfordnlp/concurrentqa.

Designed for Google Colab / Kaggle GPU.
Outputs:
  models/concurrentqa-reader/

Usage:
  python -m src.concurrentqa.train_reader --model_name google/flan-t5-base --epochs 3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.concurrentqa.dataset import build_reader_examples


def train_reader(
    model_name: str = "google/flan-t5-base",
    output_dir: str | Path = PROJECT_ROOT / "models" / "concurrentqa-reader",
    epochs: int = 3,
    batch_size: int = 2,
    grad_accum: int = 16,
    lr: float = 1e-4,
    max_input_length: int = 768,
    max_target_length: int = 64,
    max_samples: int | None = None,
    resume_from_checkpoint: str | bool | None = None,
    use_lora: bool = False,
) -> Path:
    """Fine-tune a Flan-T5 reader on ConcurrentQA gold + distractor passages."""
    import torch
    from datasets import Dataset, load_dataset
    from transformers import (
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
    )

    print("[Reader] Loading stanfordnlp/concurrentqa and concurrentqa-retrieval...")
    qa_ds = load_dataset("stanfordnlp/concurrentqa")
    ret_ds = load_dataset("stanfordnlp/concurrentqa-retrieval")

    ret_train_by_id = {r["_id"]: r for r in ret_ds["train"]}
    ret_val_by_id = {r["_id"]: r for r in ret_ds["validation"]}

    train_examples = build_reader_examples(qa_ds["train"], ret_train_by_id, max_distractors=3)
    val_examples = build_reader_examples(qa_ds["validation"], ret_val_by_id, max_distractors=3)

    if max_samples:
        train_examples = train_examples[:max_samples]
        val_examples = val_examples[: max(100, max_samples // 5)]

    print(f"[Reader] Train examples: {len(train_examples)} | Val examples: {len(val_examples)}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    if use_lora:
        from peft import LoraConfig, TaskType, get_peft_model

        lora_cfg = LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q", "v"],
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

    def preprocess(batch):
        model_inputs = tokenizer(
            batch["input_text"],
            max_length=max_input_length,
            truncation=True,
        )
        labels = tokenizer(
            text_target=batch["target_text"],
            max_length=max_target_length,
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    train_hf = Dataset.from_list(train_examples).map(
        preprocess, batched=True, remove_columns=["id", "input_text", "target_text", "hop_slice"]
    )
    val_hf = Dataset.from_list(val_examples).map(
        preprocess, batched=True, remove_columns=["id", "input_text", "target_text", "hop_slice"]
    )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_path),
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=200,
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=epochs,
        weight_decay=0.01,
        save_total_limit=1,
        load_best_model_at_end=True,
        bf16=use_bf16,
        gradient_checkpointing=True,
        optim="adafactor",
        predict_with_generate=False,
        logging_steps=50,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_hf,
        eval_dataset=val_hf,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
    )

    resume_arg = None
    if resume_from_checkpoint == "auto":
        ckpts = sorted(output_path.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        resume_arg = str(ckpts[-1]) if ckpts else None
    elif resume_from_checkpoint:
        resume_arg = resume_from_checkpoint

    trainer.train(resume_from_checkpoint=resume_arg)
    if use_lora:
        model = model.merge_and_unload()
    model.save_pretrained(str(output_path))
    tokenizer.save_pretrained(str(output_path))
    print(f"[Reader] Saved fine-tuned reader to {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Flan-T5 reader on ConcurrentQA.")
    parser.add_argument("--model_name", default="google/flan-t5-base")
    parser.add_argument("--output_dir", default=str(PROJECT_ROOT / "models" / "concurrentqa-reader"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--resume_from_checkpoint", default=None, help="Path or 'auto' to resume latest checkpoint")
    parser.add_argument("--use_lora", action="store_true", help="Use LoRA (recommended for flan-t5-large on 16GB GPU/RAM)")
    args = parser.parse_args()

    train_reader(
        model_name=args.model_name,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        max_samples=args.max_samples,
        resume_from_checkpoint=args.resume_from_checkpoint,
        use_lora=args.use_lora,
    )


if __name__ == "__main__":
    main()
