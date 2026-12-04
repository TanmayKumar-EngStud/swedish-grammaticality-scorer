# Scoring Swedish Grammaticality with Graded Synthetic Errors

## Approach

We fine-tune **AI-Sweden-Models/ModernBERT-large** (395M parameters), a Swedish-native encoder, with eight sigmoid outputs on its mean-pooled token representations, trained jointly with one binary cross-entropy loss:

- **Seven error types**: spelling, capitalization, morphology, lexical, syntax, punctuation and *other* (text that is poor without breaking a single rule, such as word salad or nonsense words). Each output pᵢ is the probability that the text contains that kind of error. They explain the score and add supervision about *what* is wrong.
- **Score**: trained directly on a graded target on the assignment's scale: 0.95 for correct text, 0.39 / 0.23 / 0.09 with one / two / three errors (the average starter scores per error count), and 0.0 for word salad. Binary cross-entropy accepts these soft targets, and its minimiser is the target itself. This output is the submitted score.

We chose a fine-tuned encoder over the two main alternatives:

- **Frozen embeddings with a regressor** (the starter baseline): the encoder never learns which token-level cues signal an error.
- **Decoder perplexity**: it confuses rare but correct words with errors and is slower per sample.

**First version (v1).** Our first model learned only the error types, and computed the score with a fixed product rule, score = ∏ᵢ (1 − wᵢ pᵢ) with wᵢ ∈ [0, 1], fitted on the 478 graded starter examples. Every factor lies in [0, 1], one certain error of type *i* lowers the score to 1 − wᵢ, and several errors compound. It scored 0.804 Spearman on the starter test but had two weaknesses. It mapped errors to the scale only through seven weights, so it could not tell one error from three of the same type. And it never saw a text with more than one error, because every public Swedish example holds at most one. Version 2 fixes both: it generates multi-error text, and it learns the score directly. We keep the product rule as an ablation.

## Data

We combine two public acceptability datasets, keeping their official splits, and add synthetic errors (dataset on the Hub: `TanmayKr/swedish-grammaticality`):

- **DaLAJ-GED** (SuperLim 2; CC BY 4.0) contains sentences from the SweLL learner corpus. Each incorrect sentence carries one real learner error, and the correct sentences come from COCTAILL course texts. Its SweLL tags give our error types directly: M → morphology, L → lexical, S → syntax, P → punctuation. Orthographic errors (O) become *capitalization* when the error and its correction differ only in letter case (`även → Även`), and *spelling* otherwise.
- **ScaLA-sv** (CC BY-SA 4.0) contains UD Swedish-Talbanken sentences, half of them corrupted by deleting a word or swapping two neighbouring words. We label these corruptions as *syntax*.
- **Synthetic errors.** For every correct DaLAJ and ScaLA sentence, `corrupt.py` makes one copy with one to three injected errors, scored 0.39, 0.23 or 0.09, and a small share of word salad, scored 0.0. Most errors are **real DaLAJ learner edits moved to new sentences** (`i Stockholm → på Stockholm`, `ett → en`). Rules add the error kinds the assignment's examples are full of but learner data rarely has: wrong adjective and noun forms (`stort → stor`), pronoun and article forms (`mitt → min`, `vi → oss`), verb-second order (`Idag det regnar`), negation placement, split compounds and nonsense words. Edits and vocabulary come only from the training split, a later edit may not undo an earlier one, and the output does not depend on Python's string hashing, so the data is reproducible.

We stripped whitespace, dropped ten incorrect DaLAJ rows whose error tag was missing or unusable, and removed texts that also appear in a later split. The final splits have 56,486 train rows (18,524 synthetic), 7,475 validation (2,522), 9,626 test (3,208) and a 5,000-row `stage2` slice of DaLAJ/ScaLA sentences for the ablation. The **478 starter training examples** (pinned to a fixed commit of the assignment repository) are used only to fit the ablation weights and to monitor training, and the starter test set is used only for evaluation. All sources are pinned to exact commits.

## Experiments

Training ran on a Kaggle notebook with 2×NVIDIA T4 GPUs in fp16, with seed 42, and took about 85 minutes. We used an effective batch of 32 (8 per GPU with 2 gradient-accumulation steps), learning rate 3e-5 for the encoder and 1e-3 for the new head, both with linear decay and 6% warmup, and 2 epochs (3,532 steps). The head's output layer starts with zero weights and a bias equal to the log-odds of each output's training mean, so training starts from the base rates. With the default random initialisation, an early v1 run was still at a validation loss of 0.53 after 1,000 steps, worse than always predicting the base rates (0.28). We evaluated every 500 steps and kept the checkpoint with the best validation Spearman of the score output, which was step 3,500 (0.800): validation Spearman rose at every evaluation and had flattened by the end, so there was no overfitting to stop early (Figure 1).¹

As ablations, we score the same model with the v1 product rule over its seven error-type outputs, with three sets of weights: fitted on the graded starter examples (L-BFGS-B, mean squared error, wᵢ ∈ [0, 1]), fitted on the binary `stage2` slice, and untuned (all wᵢ = 1). We evaluate on the merged test split, overall and per source, and on the assignment's 120-example starter test set through the official `evaluate.py`.

¹ The training loss Trainer logs for ModernBERT is the sum over the 2 accumulation steps, because the model's forward accepts `**kwargs`; the figure and our logger halve it. Gradients are scaled the same way, which gradient clipping and Adam make irrelevant.

![Figure 1: training and validation loss (left), validation Spearman and error ROC-AUC (right).](figures/v2_training_curves.png)

## Results

| Test set | Spearman | ROC-AUC | Samples/min | Hardware |
|---|---|---|---|---|
| **Starter test (120), official `evaluate.py`** | **0.835** | **0.983** | 880 | Kaggle, 1×T4 |
| &nbsp;&nbsp;v1 (error types + product rule) | 0.804 | 0.958 | 355 | Kaggle, 1×T4 |
| &nbsp;&nbsp;starter baseline | 0.528 | 0.783 | 714 | laptop CPU |
| DaLAJ test (v1) | 0.762 (0.774) | 0.940 (0.947) | | |
| ScaLA test (v1) | 0.778 (0.794) | 0.949 (0.958) | | |

Samples per minute include model loading, which dominates on 120 texts. On the starter test, the mean absolute error to the gold score halved (0.121 → 0.064). Texts with errors that score as good (≥ 0.7) fell from 14 to 5, and no correct text scores below 0.84 (Figure 2). The graded scale is reproduced in order but compressed at the bottom: texts with about one, two and three errors average 0.46, 0.31 and 0.19, against gold means of 0.40, 0.21 and 0.07.

The direct score beats every product rule. On the test split, Spearman is 0.809 for the score output against 0.774–0.781 for the rules (ROC-AUC 0.953 for both), and on validation 0.800 against 0.765–0.779. The rule fitted on starter scores 0.839 on the starter *training* examples it was fitted to, but only 0.779 on the test split. The error-type outputs remain useful explanations: on synthetic test rows, where every error is labelled, macro F1 is 0.82 (capitalization 0.95, morphology 0.87, spelling 0.85, *other* 0.84, syntax 0.82, lexical 0.76, punctuation 0.67). The synthetic errors cost a little on single-error learner and treebank sentences: ROC-AUC drops by 0.007 on DaLAJ and 0.009 on ScaLA compared with v1.

![Figure 2: predicted vs gold scores on the starter test, texts sorted by gold score; v1 (left) and v2 (right).](figures/v1_vs_v2_starter_test.png)

## Limitations

- **Missed errors in short native-style sentences.** Five starter-test texts with errors still score above 0.7, for example *"Konstnären arbetade … med den enorma målning"* (gold 0.40, predicted 0.96), *"Ringa mig"* (0.91) and *"mer korta"* (0.90). Definiteness agreement, comparative forms and imperatives are under-represented in both learner data and our rules.
- **A floor for heavily broken text.** Texts with three errors score 0.19 on average instead of 0.09. Within the texts with errors, Spearman is only 0.57: the model separates good from bad much better than it ranks degrees of badness.
- **Sentence-level training.** Every training example is a single sentence, while the hidden test set also contains paragraphs. Incoherent but locally fluent text has no counterpart in the training data beyond word salad.
- **Synthetic distribution.** Rule-made errors are cleaner and more regular than real ones, which may explain the small drop on DaLAJ and ScaLA. The 0.39 / 0.23 / 0.09 targets assume every error costs the same, whatever its kind.
- **Rare types.** Capitalization and punctuation have the fewest training examples, and the starter examples contain neither, so the product rule cannot fit their weights (they stay at 1.0).

## References

- Volodina, E. et al. (2023). DaLAJ-GED: a dataset for grammatical error detection tasks on Swedish. *NEALT Proceedings*.
- Berdičevskis, A. et al. (2023). Superlim: a Swedish language understanding evaluation benchmark. *EMNLP*.
- Nielsen, D. (2023). ScandEval: a benchmark for Scandinavian natural language processing. *NoDaLiDa*.
- Warner, B. et al. (2024). Smarter, better, faster, longer: a modern bidirectional encoder (ModernBERT). *arXiv:2412.13663*.
