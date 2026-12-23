# Heart Disease Risk Prediction

Heart disease risk classification in R — model comparison study.

## Overview
Binary classification of heart disease risk using clinical features, comparing
Logistic Regression and K-Nearest Neighbors.

## Approach
- Data cleaning and exploratory analysis (`Images/` — distributions by target,
  boxplots, histograms, pairplots)
- Model training: Logistic Regression vs KNN (`Code/heart analysis Final Project .R`)
- ROC curve analysis for both models (`Images/roc_logistic.png`, `Images/roc_knn.png`)
- Model comparison summary (`Data/model_comparison.csv`)

## Project structure
```
├── Code/          # analysis script (.R)
├── Data/          # heart_clean.csv, model_comparison.csv
├── Images/        # EDA plots and ROC curves
├── Presentation/  # project presentation (.pptx)
├── tests/         # pytest data-validation suite
├── examples/      # runnable summary / risk-profile scripts
├── src/           # descriptive analysis helpers (Python)
├── Makefile       # setup/test/summary shortcuts
└── requirements.txt
```

## Architecture
```mermaid
flowchart LR
    A[heart.csv<br/>raw input, not committed] --> B[Code/heart analysis<br/>Final Project .R]
    B --> C[Data/heart_clean.csv<br/>1,025 rows, 302 unique]
    B --> D[Data/model_comparison.csv<br/>Logistic Regression vs KNN]
    B --> E[Images/<br/>EDA plots and ROC curves]
    C --> F[examples/data_summary.py]
    C --> G[src/analysis.py<br/>rates, correlations, duplicates]
    G --> H[examples/risk_profile.py]
    D --> F
    I[tests/ + GitHub Actions CI] -.guards.-> C
    I -.guards.-> D
    I -.guards.-> G
```

## Results

From `Data/model_comparison.csv` (test-set metrics):

| Model | Accuracy | Sensitivity | Specificity | AUC |
|---|---|---|---|---|
| Logistic Regression | 0.8431 | 0.8857 | 0.7980 | 0.9286 |
| KNN (k=3) | 0.8775 | 0.8381 | 0.9192 | 0.9859 |

KNN wins on accuracy and AUC; logistic regression catches slightly more true
positives. ROC curves live in `Images/roc_logistic.png` and `Images/roc_knn.png`.

## Data dictionary

`Data/heart_clean.csv` — 1025 rows, 14 columns, no missing values.

| Column | Meaning |
|---|---|
| `age` | Age in years |
| `sex` | Sex (`male` / `female`) |
| `cp` | Chest pain type (0–3) |
| `trestbps` | Resting blood pressure (mm Hg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl (1 = true, 0 = false) |
| `restecg` | Resting ECG results (0–2) |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina (1 = yes, 0 = no) |
| `oldpeak` | ST depression induced by exercise |
| `slope` | Slope of the peak exercise ST segment (0–2) |
| `ca` | Major vessels colored by fluoroscopy (0–4) |
| `thal` | Thalassemia type, recoded 0–3 in the committed file |
| `target` | Heart disease present (`yes` / `no`) |

## Reproducibility

- R packages: `tidyverse`, `caret`, `pROC`, `GGally`
- Random seed: `set.seed(123)`; 80/20 stratified split via `caret::createDataPartition`
- KNN tuned over k = 3–31 (step 2); best k = 3
- The script expects the raw dataset as `heart.csv` in the same folder as the
  `.R` file; it writes `heart_clean.csv` and `model_comparison.csv`

## Data checks

`tests/test_data.py` validates the committed data artifacts (schema, no
missing values, binary target, sane clinical ranges, valid model metrics).
`tests/test_summary.py` covers the example script's helpers (loading, target
balance, means by target, best-model pick) against the same committed files.
`tests/test_analysis.py` covers the `src/analysis.py` helpers (subgroup
disease rates, age bands, feature correlations, duplicate profile,
per-metric model leaders) on synthetic frames and the committed files.
`tests/test_artifacts.py` guards the committed plots, presentation,
and R script settings (33 tests in total). Install deps with `pip install -r requirements.txt` and run `pytest tests/`.

## Examples

`examples/data_summary.py` prints the dataset shape, target balance,
mean clinical values by target, and the best model by accuracy, all
computed from the committed files:

```
python examples/data_summary.py
```

`examples/risk_profile.py` prints disease rates by chest-pain type,
exercise-induced angina, and sex, the strongest numeric correlations
with the target, and the duplicate-row profile of the committed file:

```
python examples/risk_profile.py
```

## Make shortcuts

```
make setup    # install dependencies
make test     # run the data-validation suite
make summary  # print the data summary
make profile  # print subgroup disease rates
```

## How to run
Open `Code/heart analysis Final Project .R` in RStudio and run top to bottom.

## FAQ / troubleshooting

**Why does `heart_clean.csv` have 1,025 rows but only 302 unique ones?**
723 rows are exact duplicates of another row, so the file describes 302
distinct patient records repeated to 1,025 rows. That matters for the
reported metrics: the R script splits rows at random (80/20, seed 123),
so copies of the same patient can land in both train and test, which
flatters both models - KNN most of all, since a test row's nearest
neighbors can be its own duplicates. Read the 0.8775 KNN accuracy and
0.9859 AUC as an upper bound from a leaky split, not expected performance
on new patients. `src/analysis.py`'s `duplicate_report` and
`examples/risk_profile.py` surface the counts, and the tests pin them.

**KNN wins on accuracy and AUC, so why keep logistic regression?**
The two models trade errors differently. Logistic regression has the
higher sensitivity (0.8857 vs 0.8381): it catches more of the patients
who do have heart disease. KNN has the higher specificity (0.9192 vs
0.7980): it raises fewer false alarms. For a screening use case, missing
a case usually costs more than a false alarm, so the sensitivity leader
can be the better pick despite the lower headline accuracy.

**The disease rate for female patients (72.4%) is far above male
(42.1%). Is that a finding?**
It is a description of this sample, not a population finding. The rates
come from the duplicated 1,025-row file (312 female rows, 713 male), so
they reflect who is in this dataset and how often each record repeats.
`examples/risk_profile.py` prints them with that caveat attached.

**Re-running the R script does not reproduce `model_comparison.csv`
exactly. Why?**
As committed, the script builds the comparison table with only Model,
Accuracy, and AUC columns and labels the second model `KNN`, while the
committed CSV also carries Sensitivity and Specificity and labels it
`KNN (K=3)`. The extra columns match the confusion matrices the script
prints (`conf_logit`, `conf_knn`), so the CSV was evidently assembled
with those values included. The script also expects the raw `heart.csv`
beside it and writes its outputs to the working directory, so a rerun
needs that file supplied and the outputs moved into `Data/` and
`Images/` by hand.
