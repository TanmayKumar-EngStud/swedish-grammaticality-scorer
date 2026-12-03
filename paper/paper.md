# Scoring Swedish Grammaticality with Error-Type Supervision

*Draft. Numbers marked TBD are filled in after the Kaggle training run.*

## Approach

We fine-tune **AI-Sweden-Models/ModernBERT-large** (395M parameters), a Swedish-native encoder, in two stages. In **stage 1**, the encoder and a multi-label head learn to detect six error types: spelling, capitalization, morphology, lexical, syntax and punctuation. For each text the model outputs pᵢ, the probability that it contains an error of type *i*. In **stage 2**, the model is frozen and the score is computed with a fixed rule that has one tunable weight per type:

$$\text{score} = \prod_{i=1}^{6} (1 - w_i\, p_i), \qquad w_i \in [0, 1].$$

Every factor lies in [0, 1], so the score does too. A text with no likely errors scores close to 1, one certain error of type *i* lowers it to 1 − wᵢ, and several errors compound. We first considered a linear rule, score = 1 − Σ wᵢpᵢ with Σ wᵢ ≤ 1. It keeps the score in [0, 1] as well, but the weights share a budget of one. With six types, a sentence with a single certain error would still score about 0.83. The product rule lets each weight range over [0, 1] independently.

We chose a fine-tuned encoder over the two main alternatives:

- **Frozen embeddings with a regressor** (the starter baseline): the encoder never learns which token-level cues signal an error.
- **Decoder perplexity**: it confuses rare but correct words with errors and is slower per sample.

Splitting the work into error detection and scoring gives the model explicit supervision about *what* is wrong. It also makes the score interpretable: every prediction comes with per-type probabilities, and every weight says how much an error of that type costs. The weights are fitted on the assignment's 478 graded starter examples, which stage 1 never saw. Their grades compound much like the product rule: the average score is 0.95 for good text, 0.39 with one error, 0.23 with two and 0.09 with three. Fitting on data the network was trained on would not work, because stage 1 is over-confident there and the weights would over-trust it.

## Data

We combine two public acceptability datasets and keep their official splits (dataset on the Hub: `TanmayKr/swedish-grammaticality`):

- **DaLAJ-GED** (SuperLim 2; CC BY 4.0) contains sentences from the SweLL learner corpus. Each incorrect sentence carries one real learner error, and the correct sentences come from COCTAILL course texts. Its SweLL tags give our error types directly: M → morphology, L → lexical, S → syntax, P → punctuation. Orthographic errors (O) become *capitalization* when the error and its correction differ only in letter case (`även → Även`), and *spelling* otherwise.
- **ScaLA-sv** (CC BY-SA 4.0) contains UD Swedish-Talbanken sentences, half of them corrupted by deleting a word or swapping two neighbouring words. We label these corruptions as *syntax*.

We stripped whitespace and dropped ten incorrect DaLAJ rows whose error tag was missing or unusable. We also removed duplicated texts across splits: 4 validation rows that also appear in test, and 57 training rows that also appear in validation, test or the stage-2 slice. The final splits are 37,962 train, 5,000 stage-2, 4,953 validation and 6,418 test rows, balanced between grammatical and ungrammatical sentences. Grammatical sentences have target 1 and no error types. Both sources are pinned to exact Hub commits.

To fit the stage-2 weights we add the assignment's **478 starter training examples** (pinned to a fixed commit of the assignment repository). Their targets are graded scores rather than binary labels: about 0.95 for good text and 0.0–0.55 for text with one to three inserted errors. They are used only for the six weights, never for training the network, and the starter test set is used only for evaluation.

## Experiments

Training ran on a Kaggle notebook with 2×NVIDIA T4 GPUs in fp16, with seed 42. Stage 1 used an effective batch of 32 (8 per GPU with 2 gradient-accumulation steps), learning rate 3e-5 for the encoder and 1e-3 for the new classification head, both with linear decay and 6% warmup, and 2 epochs. The head's output layer starts with zero weights and a bias equal to the log-odds of each error type's training frequency, so training starts from the base rates: with the default random initialisation, the untrained head produced logits with a standard deviation of about 4 (validation loss 1.59), and a first run with that setup was still at a loss of 0.53, worse than always predicting the base rates (0.28), after 1,000 steps. Checkpoints were chosen by validation ROC-AUC for detecting *any* error. In stage 2, the six weights were fitted with L-BFGS-B within the bounds [0, 1], minimising the mean squared error between the score and the graded starter scores. As ablations, we compare three sets of weights on the DaLAJ/ScaLA validation and test splits: weights fitted on 5,000 held-out DaLAJ/ScaLA sentences with binary targets (the `stage2` split), and the untuned rule (all wᵢ = 1).

We evaluate on three test sets:

1. the merged DaLAJ + ScaLA test split, overall and per source;
2. the assignment's 120-example starter test set, run through the official `evaluate.py`;
3. the starter baseline, as a reference.

*TBD (v2): graded synthetic errors and a direct score output, compared with this version.*

## Results

| Test set | Spearman | ROC-AUC | Samples/min | Hardware |
|---|---|---|---|---|
| Starter test (120), official `evaluate.py` | 0.804 | 0.958 | 355 | Kaggle, 1×T4 |
| DaLAJ test | 0.774 | 0.947 | n/a | Kaggle, 1×T4 |
| ScaLA test | 0.794 | 0.958 | n/a | Kaggle, 1×T4 |
| Starter baseline | 0.528 | 0.783 | 714 | laptop CPU |

Samples per minute include model loading, which dominates on 120 texts. Stage 1 detects *some* error with a test ROC-AUC of 0.951; per-type F1 is spelling 0.75, capitalization 0.81, morphology 0.75, lexical 0.31, syntax 0.81 and punctuation 0.64. Lexical errors are hardest: the sentence is often well-formed and only the word choice is wrong, which needs meaning rather than form. The fitted weights are spelling 0.66, morphology 0.71, lexical 0.73 and syntax 0.75. Capitalization and punctuation stay at the bound of 1.0, because the starter examples contain neither, so those two weights are not identified by the data. On the binary DaLAJ/ScaLA test, the untuned rule (all wᵢ = 1) is marginally better (ROC-AUC 0.954 vs 0.952): the tuned weights trade a little binary separation for scores on the graded starter scale.

## Limitations

- **Sentence-level training.** Every training example is a single sentence, while the hidden test set also contains paragraphs. Incoherent but locally fluent text, such as the assignment's ~0.3 example, has no counterpart in the training data.
- **Binary targets.** The weights are fitted to binary labels, so the score is not calibrated to a graded quality scale. The product rule does lower the score further for every additional detected error type, but two errors of the *same* type count once.
- **Domain bias.** DaLAJ errors are learner errors. Errors that native speakers make (e.g. *de/dem*, *sär skrivning* in formal text) or that machine translation produces may be under-represented. ScaLA only adds artificial deletions and swaps.
- **Rare types.** Capitalization has only 719 training examples, so its per-type predictions are the least reliable.
- **Missed errors in native-style text.** The starter-test texts scored worst are all errors the model missed, in short sentences: *"Har du sett mitt nya cykel?"* (gold 0.40, predicted 0.90), *"Konstnären arbetade … med den enorma målning"* (0.40 vs 1.00), *"Priserna på el har stigat"* (0.40 vs 0.99), *"Oss två borde prata."* (0.45 vs 0.90), *"Gör ont."* (0.35 vs 0.97). Learner sentences rarely contain exactly these agreement, verb-form and pronoun-case slips, so stage 1 is confident the text is fine.

## References

- Volodina, E. et al. (2023). DaLAJ-GED: a dataset for grammatical error detection tasks on Swedish. *NEALT Proceedings*.
- Berdičevskis, A. et al. (2023). Superlim: a Swedish language understanding evaluation benchmark. *EMNLP*.
- Nielsen, D. (2023). ScandEval: a benchmark for Scandinavian natural language processing. *NoDaLiDa*.
- Warner, B. et al. (2024). Smarter, better, faster, longer: a modern bidirectional encoder (ModernBERT). *arXiv:2412.13663*.
