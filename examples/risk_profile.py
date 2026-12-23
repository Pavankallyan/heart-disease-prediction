"""Print subgroup disease rates for the committed heart-disease data.

Uses ``src/analysis.py`` on ``Data/heart_clean.csv``: disease rate by
chest-pain type, exercise-induced angina, and sex, the numeric features
most correlated with the target, and the file's duplicate-row profile.
The rates describe this sample only - most rows are duplicates of a
smaller set of patients, so read them as sample description, not
population risk.

Usage (from the repository root)::

    python examples/risk_profile.py
"""

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis import (  # noqa: E402
    disease_rate_by,
    duplicate_report,
    numeric_correlations,
)

PROFILE_COLUMNS = ["cp", "exang", "sex"]


def render_profile(heart):
    """Render the risk-profile text printed by the script."""
    report = duplicate_report(heart)
    lines = [
        f"heart_clean.csv: {report['rows']} rows, "
        f"{report['unique_rows']} unique "
        f"({report['duplicate_rows']} duplicate rows, "
        f"{100 * report['duplicate_share']:.1f}%)",
        "Rates below describe this sample, duplicates included.",
    ]
    for column in PROFILE_COLUMNS:
        lines.append(f"Disease rate by {column}:")
        for value, row in disease_rate_by(heart, column).iterrows():
            lines.append(
                f"  {column}={value}: {int(row['cases'])}/"
                f"{int(row['count'])} ({100 * row['rate']:.1f}%)")
    lines.append("Strongest numeric correlations with target:")
    for name, value in numeric_correlations(heart).head(5).items():
        lines.append(f"  {name}: {value:+.3f}")
    return "\n".join(lines)


def main() -> None:
    heart = pd.read_csv(REPO_ROOT / "Data" / "heart_clean.csv")
    print(render_profile(heart))


if __name__ == "__main__":
    main()
