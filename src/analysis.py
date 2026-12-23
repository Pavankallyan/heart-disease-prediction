"""Descriptive analysis helpers for the committed heart-disease artifacts.

The modelling itself lives in ``Code/heart analysis Final Project .R``.
These helpers cover the questions a reader asks of the committed outputs
(``Data/heart_clean.csv`` and ``Data/model_comparison.csv``) without
re-running R: disease rates by subgroup, which numeric features track the
target, how many rows are duplicates, and which model leads on each
metric. Everything is computed from the frames passed in; no numbers are
hard-coded here.
"""

import pandas as pd

TARGET_COLUMN = "target"
POSITIVE_LABEL = "yes"
TARGET_LABELS = {"yes", "no"}

CATEGORICAL_COLUMNS = [
    "sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal",
]
NUMERIC_COLUMNS = [
    "age", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
    "exang", "oldpeak", "slope", "ca", "thal",
]
METRIC_COLUMNS = ["Accuracy", "Sensitivity", "Specificity", "AUC"]


def target_flag(heart: pd.DataFrame) -> pd.Series:
    """Binary 1/0 series for the target (1 = disease present).

    Raises ``ValueError`` if the target holds anything other than the
    committed ``yes``/``no`` labels, so a silently recoded file cannot
    produce plausible-looking rates.
    """
    labels = set(heart[TARGET_COLUMN].unique())
    if not labels <= TARGET_LABELS:
        raise ValueError(f"unexpected target labels: {sorted(labels)}")
    return (heart[TARGET_COLUMN] == POSITIVE_LABEL).astype(int)


def disease_rate_by(heart: pd.DataFrame, column: str) -> pd.DataFrame:
    """Rows, positive cases, and disease rate for each value of ``column``.

    The result is indexed by the column's values in sorted order with
    ``count``, ``cases``, and ``rate`` columns. Rates are descriptive
    only: the committed file contains many duplicate rows (see
    :func:`duplicate_report`), so they describe this sample, not a
    population.
    """
    if column not in heart.columns:
        raise ValueError(f"unknown column: {column}")
    grouped = target_flag(heart).groupby(heart[column])
    result = pd.DataFrame({
        "count": grouped.size(),
        "cases": grouped.sum(),
    })
    result["rate"] = result["cases"] / result["count"]
    return result.sort_index()


def age_band_rates(
    heart: pd.DataFrame,
    bins: tuple = (0, 40, 50, 60, 70, 120),
) -> pd.DataFrame:
    """Disease rate by age band (``<=40``, ``41-50``, ..., ``71+``).

    Bands with no rows are omitted. Same columns as
    :func:`disease_rate_by`.
    """
    labels = []
    for low, high in zip(bins, bins[1:]):
        if low == 0:
            labels.append(f"<={high}")
        elif high >= 120:
            labels.append(f"{low + 1}+")
        else:
            labels.append(f"{low + 1}-{high}")
    bands = pd.cut(heart["age"], bins=list(bins), labels=labels)
    grouped = target_flag(heart).groupby(bands, observed=True)
    result = pd.DataFrame({
        "count": grouped.size(),
        "cases": grouped.sum(),
    })
    result["rate"] = result["cases"] / result["count"]
    return result


def numeric_correlations(heart: pd.DataFrame) -> pd.Series:
    """Correlation of each numeric feature with the binary target.

    Sorted by absolute strength, strongest first, so the sign still shows
    direction: positive means higher values go with disease present in
    this sample.
    """
    frame = heart[NUMERIC_COLUMNS].copy()
    frame["_target"] = target_flag(heart)
    correlations = frame.corr(numeric_only=True)["_target"].drop("_target")
    return correlations.reindex(
        correlations.abs().sort_values(ascending=False).index)


def duplicate_report(heart: pd.DataFrame) -> dict:
    """Row counts exposing how much of the file is repeated rows.

    Returns ``rows``, ``unique_rows``, ``duplicate_rows`` (rows beyond
    the first copy), and ``duplicate_share``. The committed
    ``heart_clean.csv`` is mostly duplicates, which matters for how the
    R script's random train/test split should be read.
    """
    rows = len(heart)
    unique = len(heart.drop_duplicates())
    return {
        "rows": rows,
        "unique_rows": unique,
        "duplicate_rows": rows - unique,
        "duplicate_share": (rows - unique) / rows if rows else 0.0,
    }


def metric_leaders(comparison: pd.DataFrame) -> dict:
    """``{metric: model}`` naming the leading model on each metric."""
    return {
        metric: comparison.loc[comparison[metric].idxmax(), "Model"]
        for metric in METRIC_COLUMNS
    }


def metric_gap(comparison: pd.DataFrame, metric: str) -> float:
    """Best-minus-worst spread for one metric in the comparison table."""
    if metric not in METRIC_COLUMNS:
        raise ValueError(f"unknown metric: {metric}")
    return float(comparison[metric].max() - comparison[metric].min())
