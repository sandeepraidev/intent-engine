"""Dataset cleaning / normalisation.

Light, reversible normalisation only — we must NOT strip the signal the rule
engine and TF-IDF rely on (vendor names, 'SLA', severity tags). Cleaning:
  * trims and collapses whitespace,
  * removes control characters,
  * drops empty / too-short rows,
  * de-duplicates exact texts,
  * validates the intent column against the taxonomy.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from pathlib import Path

import pandas as pd

from opsintent.schemas import Intent
from opsintent.settings import get_settings

logger = logging.getLogger(__name__)

_WS = re.compile(r"\s+")
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_VALID_INTENTS = {i.value for i in Intent}


def normalise_text(text: str) -> str:
    """Normalise a single string."""
    text = unicodedata.normalize("NFKC", str(text))
    text = _CTRL.sub(" ", text)
    text = _WS.sub(" ", text)
    return text.strip()


def clean_dataframe(df: pd.DataFrame, min_len: int = 3) -> pd.DataFrame:
    """Clean a raw dataset DataFrame. Idempotent."""
    df = df.copy()
    df["text"] = df["text"].map(normalise_text)

    before = len(df)
    df = df[df["text"].str.len() >= min_len]
    df = df[df["intent"].isin(_VALID_INTENTS)]
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    logger.info("Cleaning dropped %d / %d rows", before - len(df), before)
    return df


def clean_file(in_path: Path | None = None, out_path: Path | None = None) -> Path:
    """Read raw dataset, clean it, persist processed CSV. Returns output path."""
    settings = get_settings()
    in_path = in_path or settings.raw_dataset
    out_path = out_path or settings.clean_dataset
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(in_path)
    cleaned = clean_dataframe(df)
    cleaned.to_csv(out_path, index=False)
    logger.info("Wrote clean dataset -> %s (%d rows)", out_path, len(cleaned))
    return out_path


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    clean_file()
