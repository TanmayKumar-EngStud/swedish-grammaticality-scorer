# Swedish Grammaticality Scorer

Reads Swedish text and returns a score from 0 to 1: well-written Swedish scores high, text with grammatical errors scores low. Built for the [Swedish Grammaticality Scoring assignment](https://nicher92.github.io/swedish_correctness_classifier/).

- **Model:** [`TanmayKr/swedish-grammaticality-modernbert-large`](https://huggingface.co/TanmayKr/swedish-grammaticality-modernbert-large), 395M parameters
- **Data:** [`TanmayKr/swedish-grammaticality`](https://huggingface.co/datasets/TanmayKr/swedish-grammaticality)
- **Paper:** [`paper/paper.md`](paper/paper.md)

## Quick start

```bash
pip install -r requirements.txt
python predict.py --input test.jsonl --output scores.jsonl
```

Each line of `test.jsonl` is `{"id": ..., "text": "..."}`; each line of `scores.jsonl` is `{"id": ..., "score": 0.97}`. Add `--error-types` to also see which kinds of error the model found:

```json
{"id": 7, "score": 0.21, "error_types": {"spelling": 0.03, "capitalization": 0.01, "morphology": 0.91, "lexical": 0.05, "syntax": 0.08, "punctuation": 0.02}}
```

The model downloads from the Hub on first use. Set `GRAMMAR_MODEL=path/to/model` to use a local checkpoint instead.

## How it works

1. **Stage 1: error detection.** [AI-Sweden-Models/ModernBERT-large](https://huggingface.co/AI-Sweden-Models/ModernBERT-large) is fine-tuned as a multi-label classifier. For each text it outputs pᵢ, the probability that the text contains an error of type *i*: spelling, capitalization, morphology, lexical, syntax or punctuation.
2. **Stage 2: scoring.** The stage-1 model is frozen. Each error type gets a weight wᵢ ∈ [0, 1], and the score is

   **score = ∏ᵢ (1 − wᵢ · pᵢ)**

   Every factor lies in [0, 1], so the score does too. A text with no likely errors scores close to 1. One certain error of type *i* lowers the score to 1 − wᵢ, and several errors compound. [`fit_weights.py`](fit_weights.py) fits the six weights by minimising the squared error against the **graded scores of the assignment's 478 starter training examples**. That's the only data in the style of the hidden test, and stage 1 never trained on it. The grades compound much like the rule does: about 0.95 for good text, 0.39 with one error, 0.23 with two and 0.09 with three. The weights are stored in `error_weights.json` next to the model. For comparison, a second set is fitted on 5,000 held-out DaLAJ/ScaLA sentences with binary targets.

Stage 2 adds no inference cost, so the score is one encoder pass, and every prediction can explain itself through its error-type probabilities.

## Data

[`data.py`](data.py) merges two public Swedish acceptability datasets, keeping each source's official splits, and adds the assignment's graded starter examples:

| Source | What it is | Licence |
|---|---|---|
| [DaLAJ-GED](https://huggingface.co/datasets/sprakbanken-se/superlim-2) (SuperLim 2) | Learner sentences from the SweLL corpus, each with one real error, plus correct sentences | CC BY 4.0 |
| [ScaLA-sv](https://huggingface.co/datasets/mteb/scala_sv_classification) | UD Swedish-Talbanken sentences, half corrupted by deleting a word or swapping two neighbours | CC BY-SA 4.0 |
| [Starter `train.jsonl`](https://github.com/nicher92/swedish_correctness_classifier) | The assignment's 478 example texts with graded scores (0–1), pinned to commit `a3f4f81` | from the assignment repo (no licence stated) |

Error types come from DaLAJ's SweLL tags: M → morphology, L → lexical, S → syntax, P → punctuation. Orthographic errors (O) become *capitalization* when the error and its correction differ only in letter case (`även → Även`), and *spelling* otherwise. ScaLA's corruptions count as syntax.

| Split | Rows | Used for |
|---|---|---|
| `train` | 37,962 | stage 1 |
| `starter` | 478 | fitting the weights (graded scores) |
| `stage2` | 5,000 | comparison weights (binary labels) |
| `validation` | 4,953 | checkpoint selection |
| `test` | 6,418 | reported results |

Every row has a `score`. For DaLAJ and ScaLA it equals the binary label; for starter rows it is the assignment's graded score. Starter errors are only described in free text, so their `error_types` are left empty. Texts that also appear in a later split are removed, and every source is pinned to an exact commit. The starter *test* set is never used for training or fitting.

## Reproduce training

The published model was trained in a Kaggle notebook on 2×T4 GPUs: open [`notebooks/train_kaggle.ipynb`](notebooks/train_kaggle.ipynb) on Kaggle and follow its first cell. To run the same steps on any CUDA machine:

```bash
pip install -r requirements.txt
python data.py --push-to-hub TanmayKr/swedish-grammaticality
torchrun --nproc_per_node 2 train.py          # or: python train.py  (one GPU)
python fit_weights.py --push-to-hub TanmayKr/swedish-grammaticality-modernbert-large
```

| Stage 1 setting | Value |
|---|---|
| Effective batch size | 32 (8 per GPU × 2 GPUs × 2 accumulation steps) |
| Learning rate | 3e-5 for the encoder, 1e-3 for the new head; linear decay, 6% warmup |
| Head initialisation | zero output weights; output bias at the log-odds of each error type's training frequency |
| Epochs | 2 |
| Max length | 256 tokens |
| Weight decay | 0.01 |
| Precision | fp16 on T4 |
| Checkpoint selection | validation ROC-AUC for "contains any error" |
| Seed | 42 |

Dependencies are pinned in [`requirements.txt`](requirements.txt). For a quick CPU or Apple-silicon smoke test, add `--max-train-samples 48 --max-steps 3` to `train.py` and `--max-samples 48` to `fit_weights.py`.

## Evaluate

Run the assignment's starter evaluator against this repo:

```bash
git clone https://github.com/nicher92/swedish_correctness_classifier.git starter
cd starter && python evaluate.py --repo ../swedish-grammaticality-scorer
```

The training scripts also write `stage1_metrics.json` and `stage2_metrics.json` into the model folder. Those cover the DaLAJ and ScaLA test sets, overall and per source.

## Results

Model revision [`977fadb`](https://huggingface.co/TanmayKr/swedish-grammaticality-modernbert-large/tree/977fadbdb602abfee3d1b0eb0917b395660f5dc6):

| Test set | Spearman | ROC-AUC | Samples/min | Hardware |
|---|---|---|---|---|
| Starter `test.jsonl` (120), official `evaluate.py` | **0.804** | **0.958** | 355 | Kaggle, 1×T4 |
| DaLAJ + ScaLA test (6,418) | 0.782 | 0.952 | n/a | Kaggle, 1×T4 |
| &nbsp;&nbsp;DaLAJ only | 0.774 | 0.947 | n/a | |
| &nbsp;&nbsp;ScaLA only | 0.794 | 0.958 | n/a | |
| Starter baseline (frozen ModernBERT + SVR) | 0.528 | 0.783 | 714 | laptop CPU |

Samples per minute come from `evaluate.py`, whose timing includes loading the model; on 120 texts that dominates. On DaLAJ + ScaLA the targets are binary, so Spearman there measures how well the score separates the two classes.

Stage 1 alone, on the DaLAJ + ScaLA test split: ROC-AUC 0.951 for "contains an error", per-type F1 spelling 0.75, capitalization 0.81, morphology 0.75, lexical 0.31, syntax 0.81, punctuation 0.64. The fitted weights are spelling 0.66, morphology 0.71, lexical 0.73, syntax 0.75; capitalization and punctuation stay at the upper bound of 1.0 because the starter examples contain no such errors.

## Repository layout

```
data.py                        build and publish the dataset
train.py                       stage 1: fine-tune the error-type classifier
fit_weights.py                 stage 2: tune the error-type weights of the score
predict.py                     the submission interface
tests/                         unit tests (python -m pytest -q tests)
notebooks/train_kaggle.ipynb   end-to-end training on Kaggle
paper/paper.md                 the short paper
```
