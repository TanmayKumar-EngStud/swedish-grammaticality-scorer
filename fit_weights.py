"""Stage 2: tune the weight of each error type in the final score.

    python fit_weights.py                                   # uses outputs/stage1/final
    python fit_weights.py --push-to-hub USER/swedish-grammaticality-modernbert-large

The stage-1 model stays frozen. It scores the held-out "stage2" split (sentences it never saw in
training), and we pick the weights w_i in [0, 1] that make

    score = prod_i (1 - w_i * p_i)

best match the grammatical / ungrammatical labels (lowest binary cross-entropy). There are only as
many numbers as error types, so this takes seconds. The weights are written to
error_weights.json in the model folder, which predict.py reads.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from huggingface_hub import upload_folder
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, roc_auc_score

from predict import WEIGHTS_FILE, combine, error_probabilities, load_model
from train import load_data

EPS = 1e-6


def log_loss(weights: np.ndarray, probs: np.ndarray, labels: np.ndarray) -> float:
    scores = np.clip(combine(probs, weights), EPS, 1 - EPS)
    return -np.mean(labels * np.log(scores) + (1 - labels) * np.log(1 - scores))


def fit(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    start = np.full(probs.shape[1], 0.5)
    result = minimize(log_loss, start, args=(probs, labels), method="L-BFGS-B", bounds=[(0, 1)] * probs.shape[1])
    return result.x


def metrics(scores: np.ndarray, labels: np.ndarray) -> dict:
    return {
        "roc_auc": roc_auc_score(labels, scores),
        "spearman": spearmanr(labels, scores).correlation,
        "accuracy": accuracy_score(labels, scores > 0.5),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="outputs/stage1/final", help="stage-1 model folder")
    parser.add_argument("--dataset", default="data/processed", help="local dir from data.py, or a Hub dataset ID")
    parser.add_argument("--push-to-hub", metavar="REPO_ID", help="publish the model folder, with its weights, to the Hub")
    parser.add_argument("--max-samples", type=int, help="shrink every split, for quick smoke tests")
    args = parser.parse_args()

    data = load_data(args.dataset, args.max_samples)
    tokenizer, model = load_model(args.model)
    names = [model.config.id2label[i] for i in range(model.config.num_labels)]

    def probs_and_labels(split):
        return error_probabilities(data[split]["text"], tokenizer, model), np.array(data[split]["label"])

    probs, labels = probs_and_labels("stage2")
    weights = fit(probs, labels)
    print("Weights:", ", ".join(f"{n}={w:.3f}" for n, w in zip(names, weights)))

    # Compare the tuned weights with the untuned rule (every w_i = 1) on unseen splits.
    report = {"weights": dict(zip(names, weights.round(4).tolist()))}
    for split in ("validation", "test"):
        p, y = probs_and_labels(split)
        report[split] = {"tuned": metrics(combine(p, weights), y), "all_ones": metrics(combine(p, np.ones_like(weights)), y)}
        for source in sorted(set(data[split]["source"])):
            mask = np.array(data[split]["source"]) == source
            report[split][f"tuned_{source}"] = metrics(combine(p[mask], weights), y[mask])
    print(json.dumps(report, indent=2))

    folder = Path(args.model)
    (folder / WEIGHTS_FILE).write_text(json.dumps(report["weights"], indent=2) + "\n")
    (folder / "stage2_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {folder / WEIGHTS_FILE}")

    if args.push_to_hub:
        upload_folder(repo_id=args.push_to_hub, folder_path=folder, ignore_patterns=["training_args.bin"],
                      commit_message="Upload ModernBERT error-type model and tuned error weights")
        print(f"Pushed to https://huggingface.co/{args.push_to_hub}")


if __name__ == "__main__":
    main()
