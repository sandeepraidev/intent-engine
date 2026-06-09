"""Evaluation & benchmarking harness.

Trains each available strategy on the group-split train set and evaluates it on
TWO test sets, reporting both so the generalisation gap is explicit and honest:

  * "synthetic test"  — held-out template groups from the generator (hard split,
                         no template leakage).
  * "held-out validation" — hand-written, template-disjoint examples that share
                         no provenance with the generator (the true OOD signal).

Outputs precision/recall/F1 (per-class + macro), a confusion matrix and a
cross-strategy benchmark table, and can persist a Markdown report.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from opsintent.classifiers import registry
from opsintent.classifiers.base import BaseClassifier
from opsintent.pipeline.split import SplitResult, group_train_test_split
from opsintent.schemas import Intent
from opsintent.settings import Settings, get_settings

logger = logging.getLogger(__name__)

LABELS = [i.value for i in Intent]


@dataclass
class EvalScore:
    name: str
    accuracy: float
    macro_f1: float
    n: int


@dataclass
class StrategyReport:
    strategy: str
    train_seconds: float
    scores: dict[str, EvalScore] = field(default_factory=dict)
    per_class: dict[str, dict] = field(default_factory=dict)  # split_name -> sklearn report dict
    confusion: dict[str, list[list[int]]] = field(default_factory=dict)


def load_validation(path: Path | None = None) -> tuple[list[str], list[str]]:
    """Load the hand-written validation set (JSONL: {"text":..,"intent":..})."""
    path = path or get_settings().validation_set
    texts: list[str] = []
    labels: list[str] = []
    if not path.exists():
        logger.warning("Validation set not found at %s; skipping held-out eval.", path)
        return texts, labels
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            texts.append(rec["text"])
            labels.append(rec["intent"])
    return texts, labels


def _score(clf: BaseClassifier, X: list[str], y: list[str], name: str) -> tuple[EvalScore, dict, list[list[int]]]:
    preds = [p.intent.value for p in clf.predict(X)]
    acc = round(accuracy_score(y, preds), 4)
    mf1 = round(f1_score(y, preds, average="macro", zero_division=0), 4)
    report = classification_report(y, preds, labels=LABELS, output_dict=True, zero_division=0)
    cm = confusion_matrix(y, preds, labels=LABELS).tolist()
    return EvalScore(name=name, accuracy=acc, macro_f1=mf1, n=len(y)), report, cm


def evaluate_strategy(
    strategy: str,
    split: SplitResult,
    val_X: list[str],
    val_y: list[str],
) -> StrategyReport:
    """Train one strategy on the split and score it on both test sets."""
    clf = registry.create(strategy)
    t0 = time.perf_counter()
    clf.fit(split.X_train, split.y_train)
    train_secs = round(time.perf_counter() - t0, 3)

    rep = StrategyReport(strategy=strategy, train_seconds=train_secs)
    sc, pc, cm = _score(clf, split.X_test, split.y_test, "synthetic_test")
    rep.scores["synthetic_test"] = sc
    rep.per_class["synthetic_test"] = pc
    rep.confusion["synthetic_test"] = cm
    if val_X:
        sc, pc, cm = _score(clf, val_X, val_y, "held_out_validation")
        rep.scores["held_out_validation"] = sc
        rep.per_class["held_out_validation"] = pc
        rep.confusion["held_out_validation"] = cm
    return rep


def run_benchmark(
    strategies: list[str] | None = None,
    settings: Settings | None = None,
) -> list[StrategyReport]:
    """Benchmark all (or given) available strategies."""
    settings = settings or get_settings()
    df = pd.read_csv(settings.clean_dataset)
    split = group_train_test_split(df)
    val_X, val_y = load_validation(settings.validation_set)

    strategies = strategies or registry.available_strategies()
    reports: list[StrategyReport] = []
    for strat in strategies:
        logger.info("Benchmarking strategy '%s' ...", strat)
        reports.append(evaluate_strategy(strat, split, val_X, val_y))
    return reports


# --------------------------------------------------------------------------- #
# Report rendering
# --------------------------------------------------------------------------- #
def _confusion_md(cm: list[list[int]]) -> str:
    """Render a confusion matrix as a compact Markdown table (abbreviated labels)."""
    abbr = [lbl[:6] for lbl in LABELS]
    header = "| true\\pred | " + " | ".join(abbr) + " |\n"
    sep = "|" + "---|" * (len(LABELS) + 1) + "\n"
    rows = ""
    for i, row in enumerate(cm):
        rows += f"| {abbr[i]} | " + " | ".join(str(v) for v in row) + " |\n"
    return header + sep + rows


def render_report(reports: list[StrategyReport], settings: Settings | None = None) -> str:
    settings = settings or get_settings()
    lines: list[str] = []
    lines.append("# OpsIntent — Model Evaluation Report\n")
    lines.append(
        "_Auto-generated by `opsintent.pipeline.evaluate`. Numbers are real, produced "
        "by a seeded run._\n"
    )
    lines.append(f"- Seed: `{settings.seed}`  |  Examples/intent: `{settings.examples_per_intent}`")
    lines.append(f"- Generated (UTC): `{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}`\n")

    lines.append("## Why two test sets?\n")
    lines.append(
        "The dataset is synthetic (template + slot-fill). A *random* split would leak "
        "near-duplicate templates across train/test and report a meaningless ~99%. We "
        "instead **group-split by template provenance** (`synthetic test`) AND evaluate "
        "on a **hand-written, template-disjoint** set (`held-out validation`). The gap "
        "between the two is the real generalisation signal.\n"
    )

    # Benchmark table
    lines.append("## Benchmark (accuracy / macro-F1)\n")
    lines.append("| Strategy | Train (s) | Synthetic test acc | Synthetic test F1 | Held-out val acc | Held-out val F1 |")
    lines.append("|---|---|---|---|---|---|")
    for r in reports:
        st = r.scores.get("synthetic_test")
        hv = r.scores.get("held_out_validation")
        lines.append(
            f"| `{r.strategy}` | {r.train_seconds} | "
            f"{st.accuracy if st else '—'} | {st.macro_f1 if st else '—'} | "
            f"{hv.accuracy if hv else '—'} | {hv.macro_f1 if hv else '—'} |"
        )
    lines.append("")

    # Per-strategy detail
    for r in reports:
        lines.append(f"## Strategy: `{r.strategy}`\n")
        for split_name, sc in r.scores.items():
            lines.append(f"### {split_name} (n={sc.n}) — acc={sc.accuracy}, macroF1={sc.macro_f1}\n")
            pc = r.per_class[split_name]
            lines.append("| Intent | Precision | Recall | F1 | Support |")
            lines.append("|---|---|---|---|---|")
            for lbl in LABELS:
                m = pc.get(lbl, {})
                lines.append(
                    f"| {lbl} | {m.get('precision', 0):.3f} | {m.get('recall', 0):.3f} "
                    f"| {m.get('f1-score', 0):.3f} | {int(m.get('support', 0))} |"
                )
            lines.append("")
            lines.append("<details><summary>Confusion matrix</summary>\n")
            lines.append(_confusion_md(r.confusion[split_name]))
            lines.append("</details>\n")
    return "\n".join(lines)


def write_report(out_path: Path | None = None, strategies: list[str] | None = None) -> Path:
    settings = get_settings()
    out_path = out_path or (settings.project_root / "docs" / "model_evaluation_report.md")
    reports = run_benchmark(strategies=strategies, settings=settings)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_report(reports, settings), encoding="utf-8")
    logger.info("Wrote evaluation report -> %s", out_path)
    return out_path


def main() -> None:  # pragma: no cover - CLI wrapper
    import argparse

    parser = argparse.ArgumentParser(description="Benchmark OpsIntent strategies.")
    parser.add_argument("--strategies", nargs="*", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=get_settings().log_level)
    path = write_report(strategies=args.strategies)
    print(f"Report written to {path}")


if __name__ == "__main__":  # pragma: no cover
    main()
