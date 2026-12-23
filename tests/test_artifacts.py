"""Contract tests for the committed non-data artifacts.

The plots, presentation, and R script are deliverables of this repo just
like the CSVs: these tests fail if one is deleted, truncated, or replaced
by a placeholder, and they pin the R script's reproducibility settings
that the README quotes.
"""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_IMAGES = [
    "age_by_target.png",
    "age_histogram.png",
    "chol_boxplot.png",
    "chol_by_target.png",
    "oldpeak_by_target.png",
    "pairplot_numeric.png",
    "pairwise_preview.png",
    "roc_knn.png",
    "roc_logistic.png",
]
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def test_all_expected_images_committed():
    present = sorted(p.name for p in (REPO_ROOT / "Images").glob("*.png"))
    assert present == sorted(EXPECTED_IMAGES)


def test_images_are_real_pngs():
    for name in EXPECTED_IMAGES:
        path = REPO_ROOT / "Images" / name
        data = path.read_bytes()
        assert data.startswith(PNG_SIGNATURE), name
        assert len(data) > 10_000, name


def test_presentation_is_a_real_pptx():
    path = REPO_ROOT / "Presentation" / "Predicting Heart Disease.pptx"
    data = path.read_bytes()
    # .pptx is a zip container; a renamed placeholder would not start PK.
    assert data[:2] == b"PK"
    assert len(data) > 100_000


def test_r_script_reproducibility_settings():
    script = (REPO_ROOT / "Code"
              / "heart analysis Final Project .R").read_text()
    assert "set.seed(123)" in script
    assert "createDataPartition" in script
    assert "seq(3, 31, 2)" in script  # KNN tuning grid quoted in README
    for package in ["tidyverse", "caret", "pROC", "GGally"]:
        assert package in script


def test_r_script_writes_the_committed_artifacts():
    script = (REPO_ROOT / "Code"
              / "heart analysis Final Project .R").read_text()
    assert 'write.csv(df, "heart_clean.csv"' in script
    assert 'write.csv(comparison, "model_comparison.csv"' in script
    for plot in ["age_by_target.png", "chol_by_target.png",
                 "oldpeak_by_target.png", "pairplot_numeric.png",
                 "roc_logistic.png", "roc_knn.png"]:
        assert plot in script
