"""Build the training data: DaLAJ-GED + ScaLA-sv + synthetic errors + the assignment's graded examples.

Every row gets:

    text         the Swedish text
    label        1 = grammatical, 0 = ungrammatical
    score        graded correctness in [0, 1], on the scale of the assignment's examples:
                 0.95 for correct text, 0.39 / 0.23 / 0.09 for one / two / three errors
    error_types  the kinds of error in the text (empty when it is grammatical)
    source       "dalaj", "scala", "synthetic" or "starter"

Error types come from DaLAJ's SweLL tags (O, M, L, S, P). Orthographic errors (O) are split
into "capitalization" when the wrong span and its correction differ only in letter case, and
"spelling" otherwise. ScaLA's corruptions (a deleted word, two swapped words) are "syntax". Every
DaLAJ and ScaLA error sentence contains exactly one error, so it scores 0.39.

Synthetic rows (corrupt.py) are copies of the correct DaLAJ and ScaLA sentences of the same split
with one to three errors injected, mostly real DaLAJ learner errors moved to new sentences. They
add multi-error text, the agreement and pronoun errors the assignment's examples are full of,
and an "other" type for text that is poor without breaking a single rule (word salad, nonsense
words). The learner errors and the vocabulary come from the training split only.

Splits:
    train, validation, test   DaLAJ + ScaLA + synthetic, following each source's official splits
    stage2                    5,000 rows held out from train; a check for the stage-2 weights
    starter                   the assignment's 478 graded training examples, used to fit the
                              stage-2 weights. Their errors are only described in free text,
                              so error_types is left empty for them.

Texts that also occur in a later split are dropped. The assignment's starter *test* set is
never included: it is kept for evaluation.

Usage:
    python data.py                                   # save to data/processed
    python data.py --push-to-hub USER/swedish-grammaticality
"""

import argparse
import json
from collections import Counter
from urllib.request import urlopen

import numpy as np
from datasets import ClassLabel, Dataset, DatasetDict, Features, List, Value, concatenate_datasets, load_dataset

from corrupt import OTHER, SCORE_BY_ERRORS, Corruptor, build_vocabulary, mine_edits

OUTPUT_DIR = "data/processed"
SEED = 42
STAGE2_SIZE = 5000

ERROR_TYPES = ["spelling", "capitalization", "morphology", "lexical", "syntax", "punctuation", OTHER]
GOOD_SCORE, ONE_ERROR_SCORE = SCORE_BY_ERRORS[0], SCORE_BY_ERRORS[1]
SWELL_TAGS = {"M": "morphology", "L": "lexical", "S": "syntax", "P": "punctuation"}  # "O" is split below

FEATURES = Features({
    "text": Value("string"),
    "label": ClassLabel(names=["ungrammatical", "grammatical"]),
    "score": Value("float32"),
    "error_types": List(ClassLabel(names=ERROR_TYPES)),
    "source": Value("string"),
})

# Pinned dataset revisions (commit SHAs on the Hub) so the build is reproducible.
DALAJ = ("sprakbanken-se/superlim-2", "dalaj-ged-superlim")
DALAJ_REVISION = "e70516a7f2397b68e4f2bef3cb984944b1c670eb"
SCALA = "mteb/scala_sv_classification"
SCALA_REVISION = "aded78beae37445bf3917102d0b332049cfc8c99"
STARTER_URL = ("https://raw.githubusercontent.com/nicher92/swedish_correctness_classifier/"
               "a3f4f81b16694473f528975f20939e4ca586c88a/data/train.jsonl")


def dalaj_error_types(meta: dict) -> list[str]:
    """Map a DaLAJ row's SweLL tags, e.g. "M, O", to our error-type names."""
    tags = {t.strip() for t in meta["error_label"].split(",")}
    types = {SWELL_TAGS[t] for t in tags if t in SWELL_TAGS}
    if "O" in tags:
        wrong = meta["confusion_pair"]["incorrect_span"] or ""
        right = meta["confusion_pair"]["correction"] or ""
        case_only = wrong != right and wrong.lower() == right.lower()
        types.add("capitalization" if case_only else "spelling")
    return sorted(types, key=ERROR_TYPES.index)


def score_of(grammatical: bool) -> float:
    return GOOD_SCORE if grammatical else ONE_ERROR_SCORE


def load_dalaj_raw(revision: str = DALAJ_REVISION) -> DatasetDict:
    ds = load_dataset(*DALAJ, revision=revision)
    return DatasetDict(train=ds["train"], validation=ds["dev"], test=ds["test"])


def learner_edits(raw_train: Dataset):
    """The (correction, mistake, error types) of every error in DaLAJ's training split."""
    return mine_edits((r["meta"]["confusion_pair"]["correction"], r["meta"]["confusion_pair"]["incorrect_span"],
                       dalaj_error_types(r["meta"])) for r in raw_train if r["label"] == 1)


def load_dalaj(raw: DatasetDict) -> DatasetDict:
    """DaLAJ-GED (SuperLim 2): learner sentences from SweLL. Its own label is 1 for *incorrect*."""
    ds = raw.map(
        lambda r: {
            "text": r["sentence"].strip(),
            "label": 1 - r["label"],
            "score": score_of(r["label"] == 0),
            "error_types": dalaj_error_types(r["meta"]) if r["label"] == 1 else [],
            "source": "dalaj",
        },
        remove_columns=raw["train"].column_names,
        features=FEATURES,
    )
    # A handful of incorrect rows carry no usable tag ("" or "TA BORT"); drop them.
    return ds.filter(lambda r: r["label"] == 1 or len(r["error_types"]) > 0)


def load_scala(revision: str = SCALA_REVISION) -> DatasetDict:
    """ScaLA-sv: UD Swedish-Talbanken sentences, half corrupted by a word deletion or swap."""
    ds = load_dataset(SCALA, revision=revision)
    ds = DatasetDict(train=ds["full_train"], validation=ds["val"], test=ds["test"])
    return ds.map(
        lambda r: {
            "text": r["text"].strip(),
            "label": int(r["label"] == "correct"),
            "score": score_of(r["label"] == "correct"),
            "error_types": [] if r["label"] == "correct" else ["syntax"],
            "source": "scala",
        },
        remove_columns=ds["train"].column_names,
        features=FEATURES,
    )


def load_starter(url: str = STARTER_URL) -> Dataset:
    """The assignment's 478 starter training texts with graded scores (pinned to one commit)."""
    with urlopen(url) as response:
        ds = Dataset.from_list([json.loads(line) for line in response.read().decode("utf-8").splitlines() if line])
    return ds.map(
        lambda r: {
            "text": r["text"].strip(),
            "label": int(r["label"] == "good"),
            "score": r["score"],
            "error_types": [],
            "source": "starter",
        },
        remove_columns=ds.column_names,
        features=FEATURES,
    )


def drop_leaked(split: Dataset, *later: Dataset) -> Dataset:
    """Remove texts that also occur in a later (held-out) split."""
    seen = {t for part in later for t in part["text"]}
    return split.filter(lambda r: r["text"] not in seen)


def synthesize(split: Dataset, corruptor: Corruptor) -> Dataset:
    """One corrupted copy of every correct sentence in `split` (see corrupt.py)."""
    rows = []
    for text in split.filter(lambda r: r["label"] == 1)["text"]:
        if corrupted := corruptor.corrupt(text):
            new_text, types, score = corrupted
            rows.append({"text": new_text, "label": 0, "score": score, "source": "synthetic",
                         "error_types": sorted(types, key=ERROR_TYPES.index)})
    return Dataset.from_list(rows, features=FEATURES)


def build() -> DatasetDict:
    raw_dalaj = load_dalaj_raw()
    parts = [load_dalaj(raw_dalaj), load_scala()]
    merged = {split: concatenate_datasets([p[split] for p in parts]) for split in ("train", "validation", "test")}

    validation = drop_leaked(merged["validation"], merged["test"])
    train = drop_leaked(merged["train"], validation, merged["test"])
    holdout = train.train_test_split(test_size=STAGE2_SIZE, seed=SEED)
    train = drop_leaked(holdout["train"], holdout["test"])

    # Learner errors and vocabulary come from the training split only; each split has its own seed.
    edits = learner_edits(raw_dalaj["train"])
    vocabulary = build_vocabulary(train.filter(lambda r: r["label"] == 1)["text"])
    synthetic = {name: synthesize(part, Corruptor(edits, vocabulary, seed=SEED + offset))
                 for offset, (name, part) in enumerate({"train": train, "validation": validation,
                                                        "test": merged["test"]}.items())}
    # Same leak rule as above: a synthetic text may not repeat a text of its own or a later split.
    test = concatenate_datasets([merged["test"], drop_leaked(synthetic["test"], merged["test"])])
    validation = concatenate_datasets([validation, drop_leaked(synthetic["validation"], validation, test)])
    train = concatenate_datasets([train, drop_leaked(synthetic["train"], train, holdout["test"], validation, test)])

    return DatasetDict(
        train=train,
        stage2=holdout["test"],
        starter=load_starter(),
        validation=validation,
        test=test,
    )


def describe(ds: DatasetDict) -> None:
    for split, part in ds.items():
        labels = Counter(part["label"])
        types = Counter(ERROR_TYPES[t] for row in part["error_types"] for t in row)
        print(f"{split:<10} {len(part):>6} rows  good={labels[1]:<6} poor={labels[0]:<6} "
              f"mean score={np.mean(part['score']):.2f}  " +
              " ".join(f"{t}={types[t]}" for t in ERROR_TYPES))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--push-to-hub", metavar="REPO_ID", help="also publish the dataset to this Hub repo")
    args = parser.parse_args()

    ds = build()
    describe(ds)
    ds.save_to_disk(args.output_dir)
    print(f"Saved to {args.output_dir}")
    if args.push_to_hub:
        ds.push_to_hub(args.push_to_hub)
        print(f"Pushed to https://huggingface.co/datasets/{args.push_to_hub}")


if __name__ == "__main__":
    main()
