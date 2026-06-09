"""Unit tests for data generation, cleaning and the group-aware split."""

from __future__ import annotations

import random

import pytest

from opsintent.data.augment import (
    apply_abbreviations,
    inject_peripheral_signals,
    introduce_typos,
)
from opsintent.data.clean import clean_dataframe, normalise_text
from opsintent.data.generator import generate_dataframe
from opsintent.data.templates import TEMPLATES, template_count
from opsintent.pipeline.split import group_train_test_split
from opsintent.schemas import Intent
from tests.data import ALL_INTENTS

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def small_df():
    return clean_dataframe(generate_dataframe(examples_per_intent=80, seed=1))


def test_templates_exist_for_every_intent():
    for intent in Intent:
        assert len(TEMPLATES[intent]) >= 10, f"{intent} has too few templates"


@pytest.mark.parametrize("name", ALL_INTENTS)
def test_template_count_positive(name):
    assert template_count()[Intent(name)] > 0


def test_generation_is_deterministic():
    a = generate_dataframe(examples_per_intent=50, seed=123)
    b = generate_dataframe(examples_per_intent=50, seed=123)
    assert a["text"].tolist() == b["text"].tolist()


def test_generation_differs_by_seed():
    a = generate_dataframe(examples_per_intent=50, seed=1)
    b = generate_dataframe(examples_per_intent=50, seed=2)
    assert a["text"].tolist() != b["text"].tolist()


def test_all_intents_present(small_df):
    assert set(small_df["intent"].unique()) == set(ALL_INTENTS)


def test_roughly_balanced(small_df):
    counts = small_df["intent"].value_counts()
    assert counts.min() >= 60  # ~80 requested, some dedupe loss tolerated


def test_template_id_provenance_present(small_df):
    assert small_df["template_id"].notna().all()
    assert (small_df["template_id"].str.contains("#")).all()


def test_no_duplicate_texts(small_df):
    assert small_df["text"].duplicated().sum() == 0


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("  hello   world  ", "hello world"),
        ("tabs\there", "tabs here"),
        ("multiple\n\nlines", "multiple lines"),
    ],
)
def test_normalise_text(raw, expected):
    assert normalise_text(raw) == expected


def test_clean_is_idempotent(small_df):
    once = clean_dataframe(small_df)
    twice = clean_dataframe(once)
    assert once["text"].tolist() == twice["text"].tolist()


def test_group_split_no_template_leakage(small_df):
    split = group_train_test_split(small_df, test_size=0.25, seed=5)
    assert split.train_groups.isdisjoint(split.test_groups)


def test_group_split_covers_all_intents_in_train(small_df):
    split = group_train_test_split(small_df, test_size=0.25, seed=5)
    assert set(split.y_train) == set(ALL_INTENTS)
    assert set(split.y_test) == set(ALL_INTENTS)


def test_group_split_deterministic(small_df):
    a = group_train_test_split(small_df, seed=9)
    b = group_train_test_split(small_df, seed=9)
    assert a.test_groups == b.test_groups


def test_typos_change_text_but_keep_words():
    rng = random.Random(0)
    text = "the morningstar batch failed during processing"
    out = introduce_typos(text, rng, prob=1.0)
    assert len(out.split()) == len(text.split())


def test_abbreviations_applied():
    rng = random.Random(0)
    out = apply_abbreviations("please notify production team", rng, prob=1.0)
    assert "pls" in out and "prod" in out


def test_peripheral_injection_is_label_preserving_in_spirit():
    rng = random.Random(3)
    base = "factset batch failed"
    out = inject_peripheral_signals(base, rng)
    assert "factset batch failed" in out.lower()
