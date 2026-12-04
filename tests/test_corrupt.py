"""Unit tests for the synthetic error injector in corrupt.py (no downloads needed)."""

import os
import subprocess
import sys
from pathlib import Path

from corrupt import OTHER, SALAD_SCORE, SCORE_BY_ERRORS, Corruptor, LearnerEdit, build_vocabulary, mine_edits, tidy

VOCABULARY = {"stora", "stor", "stort", "bilen", "bil", "cykel", "cykeln", "sommarstuga", "sommar", "stuga",
              "fantastisk", "kommer", "regnar", "läser", "boken", "böcker"}


def corruptor(edits=(), seed=0):
    return Corruptor(list(edits), VOCABULARY, seed=seed)


def test_mine_edits_needs_repeated_evidence():
    pairs = [("på", "i", ["lexical"])] * 9 + [("staten", "staden", ["spelling"])] * 3 + [("ett", "en", ["morphology"])] * 2
    edits = mine_edits(pairs)
    assert [(e.correction, e.mistake) for e in edits] == [("staten", "staden")]  # lexical needs 10, others 3


def test_mine_edits_skips_insertions_reorderings_and_long_spans():
    pairs = [("", "att", ["syntax"])] * 5 + [("kan inte", "kan inte", ["syntax"])] * 5 \
        + [("a b c d", "a b c", ["syntax"])] * 5 + [("hus", "huset", ["morphology"])] * 5
    assert [e.correction for e in mine_edits(pairs)] == ["hus"]


def test_learner_edit_pattern_matches_whole_words_and_keeps_the_final_stop():
    word = LearnerEdit("en", "ett", ("morphology",), 5)
    assert word.pattern().findall("en penna och ens egen") == ["en"]
    comma = LearnerEdit(",", "", ("punctuation",), 5)
    assert comma.pattern().search("Han kom, och gick.")
    assert not comma.pattern().search("Det kostar 3,5 kronor")
    stop = LearnerEdit(".", "", ("punctuation",), 5)
    assert not stop.pattern().search("Han kom.")


def test_learner_edit_applies_the_mistake():
    edit = LearnerEdit("i", "på", ("lexical",), 20)
    text, types = corruptor([edit]).learner_edit("Hon bor i Stockholm.")
    assert text == "Hon bor på Stockholm." and types == ("lexical",)


def test_tidy_removes_leftover_spaces():
    assert tidy("Han  kom ,  och gick .") == "Han kom, och gick."


def test_word_form_changes_an_ending_of_a_known_word():
    text, types = corruptor().word_form("Det var en stor bil.")
    assert types == ("morphology",)
    assert text in {"Det var en stora bil.", "Det var en stort bil.", "Det var en stor bilen."}


def test_word_form_keeps_definiteness_without_a_determiner():
    # "bilen" -> "bil" needs "den/det/de + adjective" before it; here there is none.
    assert corruptor().word_form("Jag tvättar bilen.") is None


def test_closed_class_swaps_forms_and_keeps_capitals():
    text, _ = corruptor().closed_class("Vi har mitt nya hus.")
    assert text in {"Oss har mitt nya hus.", "Vi har min nya hus.", "Vi har mina nya hus."}


def test_verb_second_after_fronted_adverbial():
    assert corruptor().verb_second("Idag regnar det mycket.") == ("Idag det regnar mycket.", ("syntax",))


def test_negation_only_in_unambiguous_patterns():
    assert corruptor().negation("Jag kan inte komma.") == ("Jag inte kan komma.", ("syntax",))
    assert corruptor().negation("Hon sa att jag inte kan komma.") == ("Hon sa att jag kan inte komma.", ("syntax",))
    assert corruptor().negation("Om inte människor förstår det.") is None


def test_compound_split():
    assert corruptor().compound_split("Vi har en sommarstuga.") == ("Vi har en sommar stuga.", ("spelling",))


def test_nonsense_word_is_other():
    text, types = corruptor().nonsense_word("Han läser en fantastisk bok.")
    assert types == (OTHER,) and text != "Han läser en fantastisk bok."


def test_corrupt_scores_by_number_of_errors_and_is_deterministic():
    edits = [LearnerEdit("i", "på", ("lexical",), 20), LearnerEdit("en", "ett", ("morphology",), 20)]
    text = "Idag regnar det i Stockholm, och jag kan inte cykla till en stor sommarstuga."
    results = [corruptor(edits, seed).corrupt(text) for seed in range(50)]
    assert results == [corruptor(edits, seed).corrupt(text) for seed in range(50)]
    for new_text, types, score in results:
        assert new_text != text and types
        assert score in SCORE_BY_ERRORS[1:] or (score == SALAD_SCORE and types == [OTHER])
    assert len({score for _, _, score in results}) >= 3  # one, two and three errors all occur


def test_build_vocabulary_drops_rare_short_and_frequent_words():
    sentences = ["Hon läser boken i parken."] * 5 + ["Han läser."] * 5
    assert build_vocabulary(sentences, min_count=5, skip_most_frequent=1) == {"boken", "parken"}


def test_corrupt_does_not_depend_on_string_hashing():
    # Python randomises string hashes per process, which reorders sets; the output must not change.
    code = ("from corrupt import Corruptor, LearnerEdit; "
            "edits = [LearnerEdit('i', 'på', ('lexical',), 20), LearnerEdit('en', 'ett', ('morphology',), 20)]; "
            f"vocabulary = {sorted(VOCABULARY)!r}; "
            "print([Corruptor(edits, set(vocabulary), s).corrupt('Idag regnar det i Stockholm och jag har en stor bil.') "
            "for s in range(30)])")
    root = Path(__file__).resolve().parent.parent
    outputs = set()
    for seed in range(4):
        env = {**os.environ, "PYTHONHASHSEED": str(seed), "PYTHONPATH": str(root)}
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=root)
        assert result.returncode == 0, result.stderr
        outputs.add(result.stdout)
    assert len(outputs) == 1
