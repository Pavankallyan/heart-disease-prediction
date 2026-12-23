"""Unit tests for src/analysis.py.

Synthetic frames pin the arithmetic; the committed artifacts pin the
real values a reader sees, including the duplicate-row profile of
``Data/heart_clean.csv``.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis import (  # noqa: E402
    age_band_rates,
    disease_rate_by,
    duplicate_report,
    metric_gap,
    metric_leaders,
    numeric_correlations,
    target_flag,
)


def synthetic():
    return pd.DataFrame({
        "age": [35, 45, 55, 65, 75, 46],
        "sex": ["female", "male", "female", "male", "female", "male"],
        "cp": [0, 1, 2, 3, 2, 1],
        "trestbps": [120, 130, 140, 150, 160, 130],
        "chol": [200, 220, 240, 260, 280, 220],
        "fbs": [0, 0, 1, 0, 1, 0],
        "restecg": [0, 1, 1, 2, 1, 1],
        "thalach": [170, 160, 150, 140, 130, 160],
        "exang": [0, 0, 1, 1, 0, 0],
        "oldpeak": [0.0, 0.5, 1.0, 1.5, 2.0, 0.5],
        "slope": [2, 2, 1, 0, 1, 2],
        "ca": [0, 0, 1, 2, 3, 0],
        "thal": [2, 2, 3, 3, 1, 2],
        "target": ["yes", "yes", "no", "no", "yes", "yes"],
    })


def test_target_flag_maps_yes_to_one():
    assert list(target_flag(synthetic())) == [1, 1, 0, 0, 1, 1]


def test_target_flag_rejects_recoded_labels():
    frame = synthetic()
    frame["target"] = [1, 1, 0, 0, 1, 1]
    with pytest.raises(ValueError, match="unexpected target labels"):
        target_flag(frame)


def test_disease_rate_by_synthetic():
    rates = disease_rate_by(synthetic(), "sex")
    assert list(rates.index) == ["female", "male"]
    assert rates.loc["female", "count"] == 3
    assert rates.loc["female", "cases"] == 2
    assert rates.loc["female", "rate"] == pytest.approx(2 / 3)
    assert rates.loc["male", "rate"] == pytest.approx(2 / 3)


def test_disease_rate_by_unknown_column():
    with pytest.raises(ValueError, match="unknown column"):
        disease_rate_by(synthetic(), "bmi")


def test_age_band_rates_synthetic():
    rates = age_band_rates(synthetic())
    assert list(rates.index) == ["<=40", "41-50", "51-60", "61-70", "71+"]
    assert rates.loc["41-50", "count"] == 2
    assert rates.loc["41-50", "rate"] == 1.0
    assert rates.loc["61-70", "rate"] == 0.0


def test_numeric_correlations_sorted_by_strength():
    correlations = numeric_correlations(synthetic())
    strengths = correlations.abs().tolist()
    assert strengths == sorted(strengths, reverse=True)
    assert "target" not in correlations.index
    # Older synthetic patients are the disease-free ones here.
    assert correlations["age"] < 0


def test_duplicate_report_synthetic():
    frame = pd.concat([synthetic(), synthetic().iloc[[0]]],
                      ignore_index=True)
    report = duplicate_report(frame)
    assert report == {
        "rows": 7,
        "unique_rows": 6,
        "duplicate_rows": 1,
        "duplicate_share": pytest.approx(1 / 7),
    }


def test_metric_helpers_synthetic():
    comparison = pd.DataFrame({
        "Model": ["A", "B"],
        "Accuracy": [0.80, 0.90],
        "Sensitivity": [0.95, 0.85],
        "Specificity": [0.70, 0.92],
        "AUC": [0.88, 0.97],
    })
    assert metric_leaders(comparison) == {
        "Accuracy": "B", "Sensitivity": "A",
        "Specificity": "B", "AUC": "B",
    }
    assert metric_gap(comparison, "Accuracy") == pytest.approx(0.10)
    with pytest.raises(ValueError, match="unknown metric"):
        metric_gap(comparison, "F1")


def test_committed_duplicate_profile(heart_clean):
    report = duplicate_report(heart_clean)
    assert report["rows"] == 1025
    assert report["unique_rows"] == 302
    assert report["duplicate_rows"] == 723
    assert report["duplicate_share"] == pytest.approx(0.705, abs=0.001)


def test_committed_rates_by_chest_pain(heart_clean):
    rates = disease_rate_by(heart_clean, "cp")
    assert list(rates.index) == [0, 1, 2, 3]
    assert rates.loc[0, "count"] == 497
    assert rates.loc[0, "rate"] == pytest.approx(0.245, abs=0.001)
    assert rates.loc[1, "rate"] == pytest.approx(0.802, abs=0.001)
    # Every non-zero chest-pain code sits far above code 0 in this sample.
    assert (rates.loc[1:, "rate"] > 0.65).all()


def test_committed_rates_by_sex_and_exang(heart_clean):
    by_sex = disease_rate_by(heart_clean, "sex")
    assert by_sex.loc["female", "count"] == 312
    assert by_sex.loc["female", "rate"] == pytest.approx(0.724, abs=0.001)
    assert by_sex.loc["male", "rate"] == pytest.approx(0.421, abs=0.001)
    by_exang = disease_rate_by(heart_clean, "exang")
    assert by_exang.loc[0, "rate"] == pytest.approx(0.669, abs=0.001)
    assert by_exang.loc[1, "rate"] == pytest.approx(0.206, abs=0.001)


def test_committed_age_band_rates(heart_clean):
    rates = age_band_rates(heart_clean)
    assert rates["count"].sum() == 1025
    assert rates.loc["51-60", "count"] == 438
    assert rates.loc["<=40", "rate"] == pytest.approx(0.662, abs=0.001)
    assert rates.loc["61-70", "rate"] == pytest.approx(0.373, abs=0.001)


def test_committed_correlations(heart_clean):
    correlations = numeric_correlations(heart_clean)
    assert correlations.index[0] == "oldpeak"
    assert correlations["oldpeak"] == pytest.approx(-0.438, abs=0.001)
    assert correlations["cp"] == pytest.approx(0.435, abs=0.001)
    assert correlations["thalach"] == pytest.approx(0.423, abs=0.001)
    assert correlations["fbs"] == pytest.approx(-0.041, abs=0.001)


def test_committed_metric_leaders(model_comparison):
    leaders = metric_leaders(model_comparison)
    assert leaders == {
        "Accuracy": "KNN (K=3)",
        "Sensitivity": "Logistic Regression",
        "Specificity": "KNN (K=3)",
        "AUC": "KNN (K=3)",
    }
    assert metric_gap(model_comparison, "AUC") == pytest.approx(
        0.0573, abs=0.0001)
    assert metric_gap(model_comparison, "Sensitivity") == pytest.approx(
        0.0476, abs=0.0001)
