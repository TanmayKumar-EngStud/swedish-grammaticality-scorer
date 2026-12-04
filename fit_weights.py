"""Stage 2: tune the weight of each error type in the product rule.

    python fit_weights.py                                   # uses outputs/stage1/final
    python fit_weights.py --push-to-hub USER/swedish-grammaticality-modernbert-large

The stage-1 model stays frozen. We pick the weights w_i in [0, 1] that make

    score = prod_i (1 - w_i * p_i)

as close as possible (lowest mean squared error) to the target scores of a split the network
never trained on. By default that is "starter": the assignment's 478 examples with graded scores
(about 0.95 for good text, 0.39 with one error, 0.23 with two, 0.09 with three), the only data
in the style of the hidden test set. For comparison, a second set of weights is fitted on
"stage2" (5,000 held-out DaLAJ/ScaLA sentences, scored 0.95 or 0.39). There are only as many
numbers as error types, so fitting takes seconds. The chosen weights are written to
error_weights.json in the model folder, which predict.py reads for models without a score
output (the first version). For models with one, the weights only serve as a comparison: the
report puts the score output next to every set of weights.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from huggingface_hub import create_repo, upload_folder
from transformers.utils import logging as hf_logging
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, roc_auc_score

from predict import WEIGHTS_FILE, combine, error_types, load_model, output_probabilities, split_outputs
from train import load_data


def squared_error(weights: np.ndarray, probs: np.ndarray, targets: np.ndarray) -> float:
    return float(np.mean((combine(probs, weights) - targets) ** 2))


def fit(probs: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Weights in [0, 1] that minimise the squared error between the scores and the targets."""
    start = np.full(probs.shape[1], 0.5)
    result = minimize(squared_error, start, args=(probs, targets), method="L-BFGS-B", bounds=[(0, 1)] * probs.shape[1])
    return result.x


def metrics(scores: np.ndarray, labels: np.ndarray, targets: np.ndarray) -> dict:
    """Binary metrics against the good/poor label, and the rank correlation with the graded score."""
    return {
        "roc_auc": roc_auc_score(labels, scores) if len(set(labels)) == 2 else float("nan"),
        "spearman": spearmanr(targets, scores).correlation,
        "accuracy": accuracy_score(labels, scores > 0.5),
    }


RULE_NAMES = {"starter": "weights fitted on starter", "stage2": "weights fitted on stage2",
              "all_ones": "all weights 1", "score_output": "score output"}


def print_report(report: dict, names: list[str]) -> None:
    """The weights, then Spearman / ROC-AUC of every scoring rule on each split (details: stage2_metrics.json)."""
    fits = list(report["weights"])
    print(f"{'error type':<16}" + "".join(f"{f:>10}" for f in fits))
    for name in names:
        print(f"{name:<16}" + "".join(f"{report['weights'][f][name]:>10.2f}" for f in fits))
    splits = ("starter", "validation", "test")
    rules = [r for r in RULE_NAMES if r in report["test"]]
    print(f"\n{'Spearman / ROC-AUC':<26}" + "".join(f"{s:>16}" for s in splits))
    for rule in rules:
        cells = [f"{report[s][rule]['spearman']:.3f} / {report[s][rule]['roc_auc']:.3f}" for s in splits]
        print(f"{RULE_NAMES[rule]:<26}" + "".join(f"{c:>16}" for c in cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="outputs/stage1/final", help="stage-1 model folder")
    parser.add_argument("--dataset", default="data/processed", help="local dir from data.py, or a Hub dataset ID")
    parser.add_argument("--fit-on", choices=["starter", "stage2"], default="starter",
                        help="split whose weights are shipped; the other is reported for comparison")
    parser.add_argument("--push-to-hub", metavar="REPO_ID", help="publish the model folder, with its weights, to the Hub")
    parser.add_argument("--max-samples", type=int, help="shrink every split, for quick smoke tests")
    args = parser.parse_args()

    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()
    data = load_data(args.dataset, args.max_samples)
    tokenizer, model = load_model(args.model)
    names = error_types(model)
    outputs = {split: split_outputs(output_probabilities(data[split]["text"], tokenizer, model), model)
               for split in ("starter", "stage2", "validation", "test")}
    probs = {split: error_probs for split, (error_probs, _) in outputs.items()}

    candidates = {split: fit(probs[split], np.array(data[split]["score"])) for split in ("starter", "stage2")}
    candidates["all_ones"] = np.ones(len(names))  # the untuned rule, as a reference
    report = {"shipped": args.fit_on,
              "weights": {k: dict(zip(names, w.round(4).tolist())) for k, w in candidates.items()}}

    # Compare every set of weights, and the score output if the model has one, on splits that no
    # step has trained or fitted on (and on the starter examples, where the score output is unfitted).
    for split in ("starter", "validation", "test"):
        labels, targets = np.array(data[split]["label"]), np.array(data[split]["score"])
        sources = np.array(data[split]["source"])
        scores = {name: combine(probs[split], w) for name, w in candidates.items()}
        if outputs[split][1] is not None:
            scores["score_output"] = outputs[split][1]
        report[split] = {}
        for name, values in scores.items():
            report[split][name] = metrics(values, labels, targets)
            for source in sorted(set(sources)) if len(set(sources)) > 1 else []:
                keep = sources == source
                report[split][f"{name}_{source}"] = metrics(values[keep], labels[keep], targets[keep])
    print_report(report, names)

    weights = candidates[args.fit_on]
    folder = Path(args.model)
    (folder / WEIGHTS_FILE).write_text(json.dumps(dict(zip(names, weights.round(4).tolist())), indent=2) + "\n")
    (folder / "stage2_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {folder / WEIGHTS_FILE} (fitted on {args.fit_on})")

    if args.push_to_hub:
        create_repo(args.push_to_hub, exist_ok=True)  # upload_folder fails with 404 on a repo that does not exist yet
        upload_folder(repo_id=args.push_to_hub, folder_path=folder, ignore_patterns=["training_args.bin"],
                      commit_message="Upload ModernBERT error-type model and tuned error weights")
        print(f"Pushed to https://huggingface.co/{args.push_to_hub}")


if __name__ == "__main__":
    main()
