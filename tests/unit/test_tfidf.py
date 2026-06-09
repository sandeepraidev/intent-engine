"""Unit tests for the TF-IDF + Logistic Regression classifier."""

from __future__ import annotations

import math

import pytest

from opsintent.classifiers.tfidf_lr import TfidfLogRegClassifier
from tests.data import SPEC_EXAMPLES

pytestmark = pytest.mark.unit


def test_requires_training_flag():
    assert TfidfLogRegClassifier().requires_training is True


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        TfidfLogRegClassifier().predict_one("anything")


def test_is_fitted_after_fit(trained_tfidf):
    assert trained_tfidf.is_fitted is True


def test_knows_all_fifteen_classes(trained_tfidf):
    assert len(trained_tfidf._classes) == 15


@pytest.mark.parametrize("query,expected", SPEC_EXAMPLES)
def test_spec_examples_in_top_two(trained_tfidf, query, expected):
    """The correct intent should be the top prediction or a close runner-up."""
    pred = trained_tfidf.predict_one(query)
    top2 = {s.intent.value for s in pred.top_k(2)}
    assert expected in top2


def test_probabilities_sum_to_one(trained_tfidf):
    pred = trained_tfidf.predict_one("FactSet batch failed")
    total = sum(s.confidence for s in pred.scores)
    assert math.isclose(total, 1.0, abs_tol=0.02)


def test_confidence_is_top_probability(trained_tfidf):
    pred = trained_tfidf.predict_one("Morningstar file has not arrived yet")
    assert pred.confidence == max(s.confidence for s in pred.scores)


def test_scores_ranked_descending(trained_tfidf):
    pred = trained_tfidf.predict_one("can I rerun the pipeline?")
    confs = [s.confidence for s in pred.scores]
    assert confs == sorted(confs, reverse=True)


def test_save_load_roundtrip(trained_tfidf, tmp_path):
    path = tmp_path / "model.joblib"
    trained_tfidf.save(path)
    loaded = TfidfLogRegClassifier.load(path)
    q = "FactSet batch failed during staging load"
    assert loaded.predict_one(q).intent == trained_tfidf.predict_one(q).intent


def test_save_unfitted_raises(tmp_path):
    with pytest.raises(RuntimeError):
        TfidfLogRegClassifier().save(tmp_path / "x.joblib")


def test_batch_predict_matches_single(trained_tfidf):
    qs = [q for q, _ in SPEC_EXAMPLES]
    batch = [p.intent for p in trained_tfidf.predict(qs)]
    single = [trained_tfidf.predict_one(q).intent for q in qs]
    assert batch == single


def test_explanation_present(trained_tfidf):
    assert trained_tfidf.predict_one("FactSet batch failed").explanation
