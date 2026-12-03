"""Unit tests for the stage-2 score rule and weight fitting (no model needed)."""

import numpy as np

from fit_weights import fit
from predict import combine


def test_score_stays_in_unit_interval():
    rng = np.random.default_rng(0)
    probs, weights = rng.random((1000, 6)), rng.random(6)
    scores = combine(probs, weights)
    assert scores.min() >= 0 and scores.max() <= 1


def test_no_errors_scores_one_and_sure_errors_score_low():
    weights = np.full(6, 0.8)
    assert combine(np.zeros(6), weights) == 1.0
    assert np.isclose(combine(np.eye(6)[2], weights), 0.2)  # one certain error costs its weight
    assert combine(np.ones(6), weights) < 0.001  # several errors stack


def test_fit_finds_bounded_weights_that_separate_the_classes():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 2000)
    probs = rng.random((2000, 6)) * 0.1
    probs[labels == 0, 0] = rng.uniform(0.7, 1.0, (labels == 0).sum())  # type 0 marks every bad text
    weights = fit(probs, labels)
    assert ((weights >= 0) & (weights <= 1)).all()
    assert weights[0] > weights[1:].max()  # the informative type gets the largest weight


def test_fit_recovers_weights_from_graded_scores():
    rng = np.random.default_rng(1)
    true_weights = np.array([0.9, 0.2, 0.7, 0.5, 0.8, 0.1])
    probs = rng.random((500, 6))
    weights = fit(probs, combine(probs, true_weights))  # graded targets made by the rule itself
    assert np.allclose(weights, true_weights, atol=0.02)
