# Dermatology Classifier — with Calibration, Bias Analysis, and Uncertainty

> Skin lesion classification on HAM10000 — but the contribution is the analysis,
> not the classifier. Per-class metrics, confusion matrices, calibration error,
> demographic subgroup performance, and uncertainty quantification — the work
> that distinguishes a portfolio project from a notebook tutorial.

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org)
[![Tests](https://img.shields.io/badge/tests-14%2F14%20passing-brightgreen.svg)](tests/)

> ⚠️ **NOT MEDICAL SOFTWARE.** This is a portfolio engineering project. The
> model is not validated for clinical use, has not been reviewed by a
> dermatologist, and trains on a single small public dataset with known
> demographic bias. Do not use for self-diagnosis, screening, or any decision
> involving real patients. If you have a skin concern, see a doctor.

## Why this project exists

Dermatology image classification is one of the most popular ML beginner
tutorials. There are thousands of "I trained ResNet on HAM10000" repos.
Nearly all of them stop after reporting accuracy.

Accuracy alone hides everything that matters in medical AI:

- **Classifiers can be 99% accurate and useless** if they always predict the
  majority class on imbalanced data.
- **Models can be 90% accurate on the test set and dangerous in deployment**
  if their confidence is poorly calibrated — they'll say "92% sure" when they
  should say "60% sure".
- **A model can perform well in aggregate and badly on subgroups** — older
  patients, darker skin, less-photographed lesion locations.
- **Models can be confidently wrong on out-of-distribution inputs** without
  flagging that they're outside their training distribution.

The contribution of this project is the **analysis layer** that surfaces
these failures honestly. The classifier itself is a baseline EfficientNet-B0
— deliberately not state-of-the-art, because the engineering judgment is
what's being demonstrated.

## What's in v1 (this commit)

- **Patient-level stratified splits** so the same lesion never appears in
  two splits — preventing the data leakage that inflates ~70% of public
  HAM10000 results.
- **Class-balanced loss** with inverse-frequency weights, since melanoma is
  only 11% of the data and is the class we most need to catch.
- **Per-class metrics + Cohen's kappa + melanoma vs. rest PR-AUC** — the
  metrics that actually matter when classes are imbalanced and one of them
  is dangerous.
- **Calibration analysis** — Expected Calibration Error, multiclass Brier
  score, reliability diagram data.
- **Subgroup performance breakdown** by age band, sex, and lesion location.
- **MC Dropout uncertainty** scaffolded in `models.py` — used in the
  evaluation notebook (week 2).
- **14 unit tests** covering the pure-logic pieces (splits, weights, metrics,
  calibration). No GPU needed for CI.

## Project plan

This is a 3-4 week project, not a one-shot demo:

| Week | Focus | Deliverable |
| :---: | --- | --- |
| 1 | Baseline + honest evaluation | Stratified splits, EfficientNet-B0 baseline, per-class + calibration metrics |
| 2 | Calibration + subgroup + uncertainty | Reliability diagram, temperature scaling, demographic analysis, MC Dropout |
| 3 | Robustness | Bias mitigation experiment, OOD detection, optional Fitzpatrick17k generalization test |
| 4 | Arabic angle | Bilingual Streamlit demo with Arabic clinical findings text |

Each week ships an independent commit. If life gets in the way at week 3,
weeks 1-2 are still a complete, defensible project.

## How it works

```
HAM10000 metadata.csv
       │
       ▼
[patient-level stratified split]    ← so the same lesion never leaks across splits
       │
       ▼
[class-balanced data loaders]
       │
       ▼
[EfficientNet-B0, ImageNet-pretrained]
       │
       ▼
[2-stage fine-tuning: head-only → full]
       │
       ▼
[per-class metrics, calibration, subgroup analysis]   ← the honest part
```

## Quickstart

```bash
git clone https://github.com/Abd-alrhman1/dermatology-classifier
cd dermatology-classifier
pip install -r requirements.txt

# Verify the pure-logic pieces work (no GPU needed)
python tests/test_core.py
```

For training, open `notebooks/01_train_colab.ipynb` in
[Google Colab](https://colab.research.google.com), select Runtime → T4 GPU,
and Run All. The notebook downloads HAM10000 from Kaggle, trains
EfficientNet-B0, evaluates on the test set, and saves the predictions for
the evaluation notebook (week 2).

## Library usage

```python
from derm import (
    load_metadata, make_splits, class_weights,
    compute_classification_report, expected_calibration_error,
    subgroup_performance,
)

metadata = load_metadata("data/HAM10000_metadata.csv")
splits = make_splits(metadata, val_frac=0.15, test_frac=0.15, seed=42)
weights = class_weights(splits.train)

# After training, evaluate honestly:
report = compute_classification_report(y_true, y_pred, y_proba)
print(report.summary())
print(f"ECE: {expected_calibration_error(y_true, y_proba):.4f}")
```

## Project structure

```
dermatology-classifier/
├── src/derm/
│   ├── data.py           # patient-level splits, augmentation, torch dataset
│   ├── models.py         # EfficientNet-B0 + MC Dropout inference
│   └── eval.py           # per-class metrics, calibration, subgroup analysis
├── notebooks/
│   └── 01_train_colab.ipynb   # end-to-end training on Colab T4
├── tests/
│   └── test_core.py      # 14 unit tests, no GPU/torch required
└── reports/figures/      # generated plots (week 2+)
```

## What this project is NOT

- **Not a medical device.** Do not use on real patients.
- **Not state-of-the-art.** EfficientNet-B0 is the baseline, not the SOTA.
- **Not validated against dermatologists.** Has not been reviewed clinically.
- **Not deployable.** The Streamlit demo (week 2) is a portfolio
  illustration, not a clinical product.
- **Not generalizable across all skin types.** HAM10000 underrepresents
  darker skin tones; we test this explicitly in week 3 but do not solve it.

## License

Apache 2.0 — see [LICENSE](LICENSE).

## Author

Built by **Abdalrhman Qasim** as part of an AI/ML engineering portfolio.

Companion projects:
- [OCI Arabic RAG Toolkit](https://github.com/Abd-alrhman1/oci-arabic-rag-toolkit)
- [Transaction Fraud Detector](https://github.com/Abd-alrhman1/transaction-fraud-detector)
- [Multilingual OCR Toolkit](https://github.com/Abd-alrhman1/multilingual-ocr-toolkit)
