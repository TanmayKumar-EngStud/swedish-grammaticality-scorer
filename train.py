"""Stage 1: fine-tune ModernBERT-large to detect which kinds of grammatical error a text contains.

    python train.py                                   # one GPU (or CPU / Apple silicon for smoke tests)
    torchrun --nproc_per_node 2 train.py              # two GPUs, same effective batch size

The model is a standard multi-label sequence classifier with one sigmoid output per error type
(spelling, capitalization, morphology, lexical, syntax, punctuation, other) and one more output,
"score", trained on the graded score of each text (0.95 correct, 0.39 / 0.23 / 0.09 with one /
two / three errors, see data.py). Binary cross-entropy accepts such soft targets, so all outputs
share one loss. predict.py uses the score output directly; the error-type outputs explain it, and
fit_weights.py fits the product rule on them for comparison.

Two details make the new classification head train quickly:
  * its output layer starts with zero weights and a bias equal to the log-odds of each error
    type's frequency in the training split, so the model starts by predicting those base rates
    instead of large random scores;
  * the head trains with a higher learning rate (--head-lr) than the pre-trained encoder (--lr).

The defaults are the settings used for the published model. All random seeds are fixed, so a
rerun on the same hardware and library versions reproduces it.
"""

import argparse
import json
import os

# Must be set before torch starts CUDA: lets the allocator grow segments instead of fragmenting,
# which avoids out-of-memory errors on batches of unusually long texts.
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from datasets import DatasetDict, load_dataset, load_from_disk  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from corrupt import SCORE_BY_ERRORS  # noqa: E402
from data import ERROR_TYPES  # noqa: E402

SCORE_OUTPUT = "score"  # the last output: the graded score itself
OUTPUTS = [*ERROR_TYPES, SCORE_OUTPUT]
HEAD_PREFIXES = ("head.", "classifier.")  # the newly initialised layers on top of the encoder
BASE_MODEL = "AI-Sweden-Models/ModernBERT-large"
BASE_REVISION = "0a09cfa4497b5bd27de448bdfee168f300dea96d"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="data/processed", help="local dir from data.py, or a Hub dataset ID")
    p.add_argument("--output-dir", default="outputs/stage1")
    p.add_argument("--batch-size", type=int, default=32, help="effective batch size")
    p.add_argument("--per-device-batch-size", type=int, default=8,
                   help="texts per GPU per step; gradients are accumulated up to --batch-size")
    p.add_argument("--lr", type=float, default=3e-5, help="learning rate of the pre-trained encoder")
    p.add_argument("--head-lr", type=float, default=1e-3, help="learning rate of the new classification head")
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--warmup-ratio", type=float, default=0.06)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--eval-steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-train-samples", type=int, help="shrink every split, for quick smoke tests")
    p.add_argument("--max-steps", type=int, default=-1, help="stop early, for quick smoke tests")
    return p.parse_args()


def load_data(name: str, max_samples: int | None = None, seed: int = 42) -> DatasetDict:
    data = load_from_disk(name) if os.path.isdir(name) else load_dataset(name)
    if max_samples:
        data = DatasetDict({split: part.shuffle(seed=seed).select(range(min(len(part), max_samples)))
                            for split, part in data.items()})
    return data


def targets(row: dict) -> dict:
    """One 0/1 target per error type, then the graded score."""
    return {"labels": [float(i in row["error_types"]) for i in range(len(ERROR_TYPES))] + [row["score"]]}


def auc(has_error: np.ndarray, error_score: np.ndarray) -> float:
    """ROC-AUC, or NaN for a subset with one class only (e.g. synthetic rows, which all have errors)."""
    return roc_auc_score(has_error, error_score) if len(set(has_error)) == 2 else float("nan")


def compute_metrics(eval_pred) -> dict:
    probs = 1 / (1 + np.exp(-eval_pred.predictions))
    type_probs, score = probs[:, :-1], probs[:, -1]
    type_labels, target = eval_pred.label_ids[:, :-1], eval_pred.label_ids[:, -1]
    has_error = target < (SCORE_BY_ERRORS[0] + SCORE_BY_ERRORS[1]) / 2  # correct texts score 0.95, others at most 0.39
    per_type = f1_score(type_labels, type_probs > 0.5, average=None, zero_division=0)
    return {
        "spearman": spearmanr(target, score).correlation,  # does the score rank texts like the graded targets?
        "error_auc": auc(has_error, 1 - score),  # does a low score mean *some* error is present?
        "type_auc": auc(has_error, type_probs.max(1)),  # the same, from the error-type outputs
        "macro_f1": per_type.mean(),
        **{f"f1_{name}": f1 for name, f1 in zip(ERROR_TYPES, per_type)},
    }


def prior_logits(labels: np.ndarray) -> np.ndarray:
    """Log-odds of each error type's frequency: the bias that predicts the base rate for every text."""
    rate = np.clip(labels.mean(axis=0), 1e-4, 1 - 1e-4)
    return np.log(rate / (1 - rate))


def build_optimizer(model: torch.nn.Module, lr: float, head_lr: float, weight_decay: float) -> torch.optim.AdamW:
    """AdamW with a higher learning rate for the new head; no weight decay on biases and norm weights."""
    groups = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            key = (name.startswith(HEAD_PREFIXES), param.ndim > 1)
            groups.setdefault(key, []).append(param)
    return torch.optim.AdamW([
        {"params": params, "lr": head_lr if is_head else lr, "weight_decay": weight_decay if decays else 0.0}
        for (is_head, decays), params in groups.items()
    ])


def precision_flags() -> dict:
    if not torch.cuda.is_available():
        return {}
    return {"bf16": True} if torch.cuda.is_bf16_supported() else {"fp16": True}


def n_devices() -> int:
    if "WORLD_SIZE" in os.environ:  # launched with torchrun
        return int(os.environ["WORLD_SIZE"])
    return max(1, torch.cuda.device_count())  # one process; Trainer splits batches over all GPUs


def main():
    args = parse_args()
    set_seed(args.seed)  # python, numpy and torch

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    data = load_data(args.dataset, args.max_train_samples, args.seed)
    # keep_in_memory: with torchrun, every process maps the data; this stops them writing the same cache files.
    data = data.map(targets, keep_in_memory=True).map(
        lambda b: tokenizer(b["text"], truncation=True, max_length=args.max_length), batched=True, keep_in_memory=True)
    data = data.select_columns(["input_ids", "attention_mask", "labels", "source"])

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        revision=BASE_REVISION,
        problem_type="multi_label_classification",  # sigmoid + binary cross-entropy per output
        num_labels=len(OUTPUTS),
        id2label=dict(enumerate(OUTPUTS)),
        label2id={name: i for i, name in enumerate(OUTPUTS)},
    )
    # The default initialisation gives large random logits (std ~4) that the encoder's small learning
    # rate takes thousands of steps to undo. Start from "predict each output's mean" instead.
    with torch.no_grad():
        model.classifier.weight.zero_()
        model.classifier.bias.copy_(torch.from_numpy(prior_logits(np.array(data["train"]["labels"]))))
    optimizer = build_optimizer(model, args.lr, args.head_lr, args.weight_decay)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_batch_size,
        per_device_eval_batch_size=args.per_device_batch_size * 4,
        gradient_accumulation_steps=max(1, args.batch_size // (args.per_device_batch_size * n_devices())),
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_ratio,  # a float below 1 is read as a fraction of all steps
        lr_scheduler_type="linear",  # scales both learning rates of build_optimizer alike
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=2,
        save_only_model=True,  # no optimizer state: 1.6 GB per checkpoint instead of ~5 GB (Kaggle has 20 GB)
        load_best_model_at_end=True,
        metric_for_best_model="spearman",
        logging_steps=50,
        seed=args.seed,
        data_seed=args.seed,
        report_to="none",
        **precision_flags(),
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=data["train"],
        eval_dataset=data["validation"],
        data_collator=DataCollatorWithPadding(tokenizer),
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
        optimizers=(optimizer, None),  # None: Trainer builds the warmup + linear-decay schedule
    )
    trainer.train()

    # Test-set metrics from the best checkpoint, overall and per source.
    test = data["test"]
    results = {"all": trainer.evaluate(test, metric_key_prefix="test")}
    for source in sorted(set(test["source"])):
        subset = test.filter(lambda r: r["source"] == source, keep_in_memory=True)
        results[source] = trainer.evaluate(subset, metric_key_prefix="test")

    if trainer.is_world_process_zero():
        print(json.dumps(results, indent=2))
        final_dir = os.path.join(args.output_dir, "final")
        trainer.save_model(final_dir)
        with open(os.path.join(final_dir, "stage1_metrics.json"), "w") as f:
            # log_history: training loss every 50 steps and every validation result, for the loss curves.
            json.dump({"args": vars(args), "results": results, "log_history": trainer.state.log_history}, f, indent=2)
        print(f"Saved model to {final_dir}")


if __name__ == "__main__":
    main()
