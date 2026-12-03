"""Unit tests for the error-type mapping in data.py (no downloads needed)."""

from data import ERROR_TYPES, dalaj_error_types


def meta(tags: str, wrong: str | None = None, right: str | None = None) -> dict:
    return {"error_label": tags, "confusion_pair": {"incorrect_span": wrong, "correction": right}}


def test_single_tags_map_to_names():
    assert dalaj_error_types(meta("M")) == ["morphology"]
    assert dalaj_error_types(meta("L")) == ["lexical"]
    assert dalaj_error_types(meta("S")) == ["syntax"]
    assert dalaj_error_types(meta("P")) == ["punctuation"]


def test_orthography_is_split_into_spelling_and_capitalization():
    assert dalaj_error_types(meta("O", "punklighet", "punktlighet")) == ["spelling"]
    assert dalaj_error_types(meta("O", "även", "Även")) == ["capitalization"]
    assert dalaj_error_types(meta("O", "minoritets språk", "minoritetsspråk")) == ["spelling"]


def test_multiple_tags_are_kept_in_canonical_order():
    assert dalaj_error_types(meta("M, O", "gamal", "gammalt")) == ["spelling", "morphology"]
    assert dalaj_error_types(meta("L, S")) == ["lexical", "syntax"]


def test_unknown_tags_are_ignored():
    assert dalaj_error_types(meta("")) == []
    assert dalaj_error_types(meta("TA BORT")) == []


def test_error_type_order_is_stable():
    # The model's output heads are indexed by this list; changing it breaks published checkpoints.
    assert ERROR_TYPES == ["spelling", "capitalization", "morphology", "lexical", "syntax", "punctuation", "other"]
