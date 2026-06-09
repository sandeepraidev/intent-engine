"""Fast, explainable regex rule-engine classifier.

Scoring model
-------------
For an input, each intent accrues a score = sum of the ``weight`` of every one of
its patterns that matches. The highest-scoring intent wins; exact ties are broken
by the ``intents.yaml`` precedence policy (shared with the data generator).

Confidence is a DOCUMENTED HEURISTIC, **not** a calibrated probability:

    share      = winner_score / sum(all matched scores)      # dominance in (0, 1]
    saturation = 1 - 0.5 ** winner_score                      # 0.5 at score=1 -> 1.0 as evidence grows
    confidence = round(share * saturation, 4)

``share`` rewards a clear winner over close rivals; ``saturation`` prevents a
single weak match from claiming high confidence. When nothing matches, the engine
returns the configured fallback intent with confidence 0.0 (flagged downstream).
"""

from __future__ import annotations

import functools
import re
from collections.abc import Sequence
from pathlib import Path

import yaml

from opsintent.classifiers.base import BaseClassifier, Prediction
from opsintent.schemas import Intent, IntentScore
from opsintent.settings import get_settings
from opsintent.taxonomy import get_taxonomy


class _CompiledRule:
    __slots__ = ("regex", "weight", "source")

    def __init__(self, pattern: str, weight: float) -> None:
        self.regex = re.compile(pattern, re.IGNORECASE)
        self.weight = float(weight)
        self.source = pattern


class RuleEngineClassifier(BaseClassifier):
    """Regex + weighted-vote intent classifier."""

    name = "rule"
    requires_training = False

    def __init__(
        self,
        rules: dict[Intent, list[_CompiledRule]] | None = None,
        fallback_intent: Intent = Intent.STATUS_REQUEST,
        min_strong_score: float = 2.0,
    ) -> None:
        self._rules = rules or {}
        self._fallback = fallback_intent
        # Intents scoring at/above this are "clearly present"; among those the
        # precedence policy is authoritative (so an actual failure outranks a
        # co-mentioned SLA forecast, matching the spec example & intents.yaml).
        self._min_strong_score = min_strong_score
        self._taxonomy = get_taxonomy()

    # -- construction ---------------------------------------------------------
    @classmethod
    def from_config(cls, path: Path | None = None) -> RuleEngineClassifier:
        path = path or get_settings().rules_file
        with path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        rules: dict[Intent, list[_CompiledRule]] = {}
        for intent_name, entries in raw.get("rules", {}).items():
            intent = Intent(intent_name)
            rules[intent] = [_CompiledRule(e["pattern"], e.get("weight", 1)) for e in entries]
        fallback = Intent(raw.get("fallback_intent", "STATUS_REQUEST"))
        return cls(
            rules=rules,
            fallback_intent=fallback,
            min_strong_score=float(raw.get("min_strong_score", 2.0)),
        )

    # -- BaseClassifier -------------------------------------------------------
    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> RuleEngineClassifier:
        """No-op: the rule engine is config-driven, not trained."""
        return self

    def predict_one(self, text: str) -> Prediction:
        scores: dict[Intent, float] = {}
        matched: dict[Intent, list[str]] = {}
        for intent, compiled in self._rules.items():
            total = 0.0
            hits: list[str] = []
            for rule in compiled:
                if rule.regex.search(text):
                    total += rule.weight
                    hits.append(rule.source)
            if total > 0:
                scores[intent] = total
                matched[intent] = hits

        if not scores:
            return Prediction(
                intent=self._fallback,
                confidence=0.0,
                scores=[IntentScore(intent=self._fallback, confidence=0.0)],
                explanation="No rule matched; returned fallback intent.",
            )

        max_score = max(scores.values())

        # Among "strongly present" intents, the precedence policy decides the
        # single label. If none are strong, fall back to the top raw score
        # (precedence still breaks exact ties).
        strong = [i for i, s in scores.items() if s >= self._min_strong_score]
        if strong:
            winner = self._taxonomy.most_precedent(strong)
        else:
            top = [i for i, s in scores.items() if s == max_score]
            winner = self._taxonomy.most_precedent(top)

        # Confidence = evidence strength for the CHOSEN intent (saturating in the
        # winner's own matched weight). It deliberately ignores rival scores: a
        # co-present rival is a different intent, not counter-evidence. A clean
        # multi-pattern match (score >= 4) yields ~0.94+; a single weak match 0.5.
        winner_score = scores[winner]
        confidence = round(1.0 - 0.5 ** winner_score, 4)

        ranked = [
            IntentScore(intent=i, confidence=round(1.0 - 0.5 ** s, 4))
            for i, s in sorted(scores.items(), key=lambda kv: (-kv[1], self._taxonomy.precedence_rank(kv[0])))
        ]
        rivals = [i.value for i in strong if i != winner]
        explanation = (
            f"Matched {len(matched[winner])} pattern(s) for {winner.value} "
            f"(score={winner_score:g}): {matched[winner]}"
            + (f"; precedence over co-present {rivals}" if rivals else "")
        )
        return Prediction(
            intent=winner, confidence=confidence, scores=ranked, explanation=explanation
        )

    # -- persistence ----------------------------------------------------------
    def save(self, path: Path) -> None:
        """Rule engine has no learned state; persistence is a no-op marker file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("rule-engine: config-driven, nothing to persist\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> RuleEngineClassifier:  # noqa: ARG003
        """Load is equivalent to building from config."""
        return cls.from_config()


@functools.lru_cache(maxsize=1)
def get_rule_engine() -> RuleEngineClassifier:
    """Cached, ready-to-use rule engine built from config."""
    return RuleEngineClassifier.from_config()
