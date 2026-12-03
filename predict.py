"""Score Swedish texts for grammatical correctness (0 = poor, 1 = good).

    python predict.py --input test.jsonl --output scores.jsonl

Each input line is {"id": ..., "text": "..."}; each output line is {"id": ..., "score": float}.
With --error-types, each output line also gets the probability of every error type.

How the score is made: the fine-tuned model has one output per error type, p_i, the probability
that the text contains an error of type i, and one "score" output trained on graded scores. The
score output is the score. Models without it (the first version) combine the error types
instead: each type has a weight w_i in [0, 1] (in error_weights.json next to the model), and the
score is the product of (1 - w_i * p_i) over all types. Either way the score lies in [0, 1].
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Set GRAMMAR_MODEL to use a local checkpoint, e.g. when running the starter evaluate.py.
DEFAULT_MODEL = os.environ.get("GRAMMAR_MODEL", "TanmayKr/swedish-grammaticality-modernbert-large")
WEIGHTS_FILE = "error_weights.json"
SCORE_OUTPUT = "score"


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(model_id: str = DEFAULT_MODEL, device: torch.device | None = None):
    device = device or pick_device()
    dtype = torch.float16 if device.type == "cuda" else torch.float32  # half precision only where it is fast
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, dtype=dtype).to(device).eval()
    return tokenizer, model


def output_names(model) -> list[str]:
    return [model.config.id2label[i] for i in range(model.config.num_labels)]


def error_types(model) -> list[str]:
    """The model's error-type outputs, in output order (every output except the score)."""
    return [name for name in output_names(model) if name != SCORE_OUTPUT]


def load_weights(model_id: str, model) -> np.ndarray:
    """Read the per-error-type weights, ordered like the model's error-type outputs."""
    local = Path(model_id) / WEIGHTS_FILE
    path = local if local.exists() else hf_hub_download(model_id, WEIGHTS_FILE)
    weights = json.loads(Path(path).read_text())
    return np.array([weights[name] for name in error_types(model)])


@torch.inference_mode()
def output_probabilities(texts: list[str], tokenizer, model, batch_size: int = 64, max_length: int = 512) -> np.ndarray:
    """Return an array (n_texts, n_outputs) of the sigmoid of every output, in input order."""
    # Batch texts of similar length together so padding (and wasted compute) stays small.
    order = np.argsort([-len(t) for t in texts], kind="stable")
    probs = np.empty((len(texts), model.config.num_labels), dtype=np.float32)
    for start in range(0, len(texts), batch_size):
        idx = order[start:start + batch_size]
        enc = tokenizer([texts[i] for i in idx], padding=True, truncation=True,
                        max_length=max_length, return_tensors="pt").to(model.device)
        probs[idx] = model(**enc).logits.float().sigmoid().cpu().numpy()
    return probs


def split_outputs(probs: np.ndarray, model) -> tuple[np.ndarray, np.ndarray | None]:
    """(error-type probabilities, score output or None for a model without one)."""
    names = output_names(model)
    if SCORE_OUTPUT not in names:
        return probs, None
    i = names.index(SCORE_OUTPUT)
    return np.delete(probs, i, axis=1), probs[:, i]


def combine(error_probs: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """score = prod_i (1 - w_i * p_i). Every factor is in [0, 1], so the score is too."""
    return np.prod(1 - error_probs * weights, axis=-1)


def score_texts(texts: list[str], model_id: str, tokenizer, model, batch_size: int = 64):
    """Return (scores, error-type probabilities) for the texts."""
    error_probs, scores = split_outputs(output_probabilities(texts, tokenizer, model, batch_size=batch_size), model)
    if scores is None:
        scores = combine(error_probs, load_weights(model_id, model))
    return scores, error_probs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="JSONL with one {'id', 'text'} per line")
    parser.add_argument("--output", required=True, help="JSONL to write one {'id', 'score'} per line")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hub model ID or local directory")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--error-types", action="store_true", help="also write per-error-type probabilities")
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    tokenizer, model = load_model(args.model)
    scores, probs = score_texts([r["text"] for r in rows], args.model, tokenizer, model, args.batch_size)

    names = error_types(model)
    with open(args.output, "w", encoding="utf-8") as f:
        for row, score, p in zip(rows, scores, probs):
            result = {"id": row["id"], "score": float(score)}
            if args.error_types:
                result["error_types"] = {name: round(float(x), 4) for name, x in zip(names, p)}
            f.write(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
