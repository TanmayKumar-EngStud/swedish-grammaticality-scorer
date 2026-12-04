# Swedish Grammaticality Scorer

Reads Swedish text and returns a score from 0 to 1: well-written Swedish scores high, text with grammatical errors scores low. Built for the [Swedish Grammaticality Scoring assignment](https://nicher92.github.io/swedish_correctness_classifier/).

- **Model:** [`TanmayKr/swedish-grammaticality-modernbert-large`](https://huggingface.co/TanmayKr/swedish-grammaticality-modernbert-large), 395M parameters
- **Data:** [`TanmayKr/swedish-grammaticality`](https://huggingface.co/datasets/TanmayKr/swedish-grammaticality)
- **Paper:** [`paper/paper.tex`](paper/paper.tex) (LaTeX; build with `pdflatex paper.tex` inside `paper/`)

## Quick start

```bash
pip install -r requirements.txt
python predict.py --input test.jsonl --output scores.jsonl
```

Each line of `test.jsonl` is `{"id": ..., "text": "..."}`; each line of `scores.jsonl` is `{"id": ..., "score": 0.95}`. Add `--error-types` to also see which kinds of error the model found:

```json
{"id": 7, "score": 0.29, "error_types": {"spelling": 0.02, "capitalization": 0.01, "morphology": 0.93, "lexical": 0.04, "syntax": 0.06, "punctuation": 0.01, "other": 0.02}}
```

The model downloads from the Hub on first use. Set `GRAMMAR_MODEL=path/to/model` to use a local checkpoint instead.

## How it works

[AI-Sweden-Models/ModernBERT-large](https://huggingface.co/AI-Sweden-Models/ModernBERT-large) is fine-tuned with eight sigmoid outputs that share one binary cross-entropy loss:

- **seven error types**: spelling, capitalization, morphology, lexical, syntax, punctuation, and *other* (text that is poor without breaking a single rule: word salad, nonsense words). Each output is the probability that the text contains that kind of error, and explains the score.
- **score**: trained directly on a graded target on the assignment's scale: 0.95 for correct text, 0.39 / 0.23 / 0.09 with one / two / three errors, 0.0 for word salad. Binary cross-entropy accepts such soft targets. This output *is* the score that `predict.py` returns.

The graded targets need texts with several errors, which no public Swedish dataset has. [`corrupt.py`](corrupt.py) makes them: it copies each correct sentence and injects one to three errors, mostly **real DaLAJ learner errors moved to new sentences** (`i Stockholm → på Stockholm`, `ett → en`), plus rules for the error kinds the assignment's examples are full of but learner data rarely has: wrong word forms (`stort → stor`), pronoun and article forms (`mitt → min`, `vi → oss`), verb-second order (`Idag det regnar`), negation placement, split compounds, nonsense words and word salad. Learner errors and vocabulary come from the training split only, and the output is deterministic.

The first version used a two-stage design instead: error types only, then score = ∏ᵢ (1 − wᵢ · pᵢ) with weights fitted on the starter examples. [`fit_weights.py`](fit_weights.py) still fits that rule on the error-type outputs, as a comparison; the score output beats it (see Results), and `predict.py` only uses the rule for models without a score output.

## Data

[`data.py`](data.py) merges two public Swedish acceptability datasets, keeping each source's official splits, adds synthetic errors, and adds the assignment's graded starter examples:

| Source | What it is | Licence |
|---|---|---|
| [DaLAJ-GED](https://huggingface.co/datasets/sprakbanken-se/superlim-2) (SuperLim 2) | Learner sentences from the SweLL corpus, each with one real error, plus correct sentences | CC BY 4.0 |
| [ScaLA-sv](https://huggingface.co/datasets/mteb/scala_sv_classification) | UD Swedish-Talbanken sentences, half corrupted by deleting a word or swapping two neighbours | CC BY-SA 4.0 |
| Synthetic (`corrupt.py`) | A copy of every correct DaLAJ/ScaLA sentence of the same split with 1–3 injected errors | as the sources |
| [Starter `train.jsonl`](https://github.com/nicher92/swedish_correctness_classifier) | The assignment's 478 example texts with graded scores (0–1), pinned to commit `a3f4f81` | from the assignment repo (no licence stated) |

Error types come from DaLAJ's SweLL tags: M → morphology, L → lexical, S → syntax, P → punctuation. Orthographic errors (O) become *capitalization* when the error and its correction differ only in letter case (`även → Även`), and *spelling* otherwise. ScaLA's corruptions count as syntax.

| Split | Rows | Synthetic | Used for |
|---|---|---|---|
| `train` | 56,486 | 18,524 | training |
| `starter` | 478 | | fitting the comparison weights (graded scores) |
| `stage2` | 5,000 | | comparison weights (scores 0.95 / 0.39) |
| `validation` | 7,475 | 2,522 | checkpoint selection |
| `test` | 9,626 | 3,208 | reported results |

Every DaLAJ and ScaLA sentence holds at most one error, so it scores 0.95 or 0.39. Starter errors are only described in free text, so their `error_types` are left empty. Texts that also appear in a later split are removed, and every source is pinned to an exact commit. The starter *test* set is never used for training or fitting.

## Reproduce training

The published model was trained in a Kaggle notebook on 2×T4 GPUs: open [`notebooks/train_kaggle.ipynb`](notebooks/train_kaggle.ipynb) on Kaggle and follow its first cell. To run the same steps on any CUDA machine:

```bash
pip install -r requirements.txt
python data.py --push-to-hub TanmayKr/swedish-grammaticality
torchrun --nproc_per_node 2 train.py          # or: python train.py  (one GPU)
python fit_weights.py --push-to-hub TanmayKr/swedish-grammaticality-modernbert-large
```

| Setting | Value |
|---|---|
| Effective batch size | 32 (8 per GPU × 2 GPUs × 2 accumulation steps) |
| Learning rate | 3e-5 for the encoder, 1e-3 for the new head; linear decay, 6% warmup |
| Head initialisation | zero output weights; output bias at the log-odds of each output's training mean |
| Epochs | 2 (3,532 steps) |
| Max length | 256 tokens |
| Weight decay | 0.01 |
| Precision | fp16 on T4 |
| Checkpoint selection | validation Spearman of the score output, every 500 steps |
| Seed | 42 |

Training prints one table row per 100 steps and per validation run (`--verbose` restores the library's own logs) and saves the whole log in `stage1_metrics.json`. Dependencies are pinned in [`requirements.txt`](requirements.txt). For a quick CPU or Apple-silicon smoke test, add `--max-train-samples 48 --max-steps 3` to `train.py` and `--max-samples 48` to `fit_weights.py`.

## Evaluate

Run the assignment's starter evaluator against this repo:

```bash
git clone https://github.com/nicher92/swedish_correctness_classifier.git starter
cd starter && python evaluate.py --repo ../swedish-grammaticality-scorer
```

The training scripts also write `stage1_metrics.json` and `stage2_metrics.json` into the model folder, covering the test split overall and per source.

## Results

Model revision [`9da1698`](https://huggingface.co/TanmayKr/swedish-grammaticality-modernbert-large/tree/9da1698d2643ec4d54e54678da71f42766e43759); the first version stays available as revision [`977fadb`](https://huggingface.co/TanmayKr/swedish-grammaticality-modernbert-large/tree/977fadbdb602abfee3d1b0eb0917b395660f5dc6).

| Test set | Spearman | ROC-AUC | Samples/min | Hardware |
|---|---|---|---|---|
| **Starter `test.jsonl` (120), official `evaluate.py`** | **0.835** | **0.983** | 880 | Kaggle, 1×T4 |
| &nbsp;&nbsp;first version (two-stage) | 0.804 | 0.958 | 355 | Kaggle, 1×T4 |
| &nbsp;&nbsp;starter baseline (frozen ModernBERT + SVR) | 0.528 | 0.783 | 714 | laptop CPU |
| DaLAJ test (first version) | 0.762 (0.774) | 0.940 (0.947) | | |
| ScaLA test (first version) | 0.778 (0.794) | 0.949 (0.958) | | |

Samples per minute come from `evaluate.py`, whose timing includes loading the model; on 120 texts that dominates. DaLAJ and ScaLA sentences hold at most one error, so Spearman there measures how well the score separates correct from incorrect sentences. The synthetic errors move the model towards the assignment's style at a small cost on learner and treebank sentences (ROC-AUC −0.007 and −0.009).

On the starter test, the mean absolute error to the gold score halved (0.121 → 0.064), and bad texts scored as good (≥ 0.7) fell from 14 to 5; no good text scores below 0.84. On the test split, the score output (Spearman 0.809) beats every product rule over the error-type outputs (0.774–0.781). Error types on the synthetic test rows: macro F1 0.82, *other* 0.84, lexical 0.76.

![v1 and v2 against the gold scores of the starter test](paper/figures/v1_vs_v2_starter_test.png)

## Repository layout

```
data.py                        build and publish the dataset
corrupt.py                     inject synthetic errors with graded scores
train.py                       fine-tune the error-type and score outputs
fit_weights.py                 fit the product rule over the error types, for comparison
predict.py                     the submission interface
tests/                         unit tests (python -m pytest -q tests)
notebooks/train_kaggle.ipynb   end-to-end training on Kaggle
paper/paper.tex                the short paper (LaTeX)
```
