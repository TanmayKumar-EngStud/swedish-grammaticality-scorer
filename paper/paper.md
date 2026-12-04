# Scoring Swedish Grammaticality with a Fine-Tuned ModernBERT

## Implementation

We fine-tune **AI-Sweden-Models/ModernBERT-large** (395M parameters), a Swedish encoder, as a classifier with one sigmoid output per error type. The code is a small Python pipeline:

- `data.py` builds the dataset;
- `train.py` fine-tunes the model with the Hugging Face Trainer;
- `predict.py` is the submission interface;
- unit tests cover the data code.

Training ran in a Kaggle notebook on 2×T4 GPUs. Model and data are on the Hugging Face Hub (`TanmayKr/swedish-grammaticality-modernbert-large`, `TanmayKr/swedish-grammaticality`).

## Data

We merge two public Swedish acceptability datasets and keep their official splits:

- **DaLAJ-GED**: learner sentences with one real error each, tagged by kind;
- **ScaLA-sv**: treebank sentences, half corrupted by deleting or swapping words.

Their tags give each wrong sentence an error type: spelling, capitalization, morphology, lexical, syntax or punctuation. The assignment's 478 graded starter examples are kept apart; we use them only to fit the score in approach 1. The starter test set is used only for evaluation.

## Approach 1: error types, then a weighted score

The model learns only *which* errors a text contains, giving a probability pᵢ for each type. A second stage turns them into a score:

score = ∏ᵢ (1 − wᵢ pᵢ)

The weights wᵢ ∈ [0, 1] are fitted on the starter examples. A text with no likely errors scores near 1, and each detected error lowers the score by its type's weight.

## Approach 1: results

| Test set | Spearman | ROC-AUC |
|---|---|---|
| Starter test (official `evaluate.py`) | 0.804 | 0.958 |
| DaLAJ test | 0.774 | 0.947 |
| ScaLA test | 0.794 | 0.958 |
| Starter baseline (frozen embeddings + SVR) | 0.528 | 0.783 |

The model separates correct from incorrect text well, but its scores were too coarse. Every training sentence has at most one error, so it never learned that three errors are worse than one. It also scored 14 of the 120 starter-test texts with errors as good (≥ 0.7); most of them were short sentences with agreement or verb-form errors.

## Approach 2: graded synthetic errors and a direct score

To teach the model degrees of wrongness, `corrupt.py` copies every correct sentence and injects one to three errors. The copies get the assignment's graded targets: 0.39, 0.23 and 0.09 for one, two and three errors, and 0.0 for word salad. Most injected errors are real learner errors from DaLAJ moved into new sentences. Rules add the error kinds the starter examples show, such as wrong word forms, pronoun case and word order. This adds 18.5k synthetic training texts.

The model gets two new outputs:

- a **score** output, trained directly on the graded target (binary cross-entropy accepts soft targets);
- an ***other*** error type, for text that is wrong without breaking one rule.

The architecture and training settings are unchanged, except that the checkpoint is now chosen by validation Spearman.

## Approach 2: results

| Test set | Spearman | ROC-AUC | Approach 1 (Spearman / ROC-AUC) |
|---|---|---|---|
| Starter test (official `evaluate.py`) | **0.835** | **0.983** | 0.804 / 0.958 |
| DaLAJ test | 0.762 | 0.940 | 0.774 / 0.947 |
| ScaLA test | 0.778 | 0.949 | 0.794 / 0.958 |

On the starter test, the mean distance to the gold score halved (0.121 → 0.064), and only 5 texts with errors still score as good. The model ran at 880 samples per minute on one T4, including model loading. On our test split, the direct score (Spearman 0.809) also beats approach 1's weighted product over the same model's error types (0.774–0.781). The cost is a small drop on single-error learner and treebank sentences.

Two weaknesses remain:

- Texts with three errors score 0.19 on average instead of 0.09, so the model ranks degrees of badness less well than it separates good from bad.
- A few short native-style slips are still missed, for example *"med den enorma målning"*.

![Predicted vs gold scores on the starter test; approach 1 (left) and approach 2 (right).](figures/v1_vs_v2_starter_test.png)
