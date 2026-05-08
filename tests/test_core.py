"""Unit tests for the data + eval modules.

These tests do NOT require torch or any GPU. They cover the pure-logic parts
of the project — the parts that, if they break silently, lead to invalid
benchmarks. CI runs these on every push.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from derm import (  # noqa: E402
    CLASSES,
    DANGEROUS_CLASS,
    brier_score_multiclass,
    class_weights,
    compute_classification_report,
    expected_calibration_error,
    make_splits,
    reliability_diagram_data,
    subgroup_performance,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _toy_metadata(n_per_class: int = 30, lesions_per_patient: int = 2):
    """Build a toy HAM10000-shaped dataframe with multiple images per lesion."""
    rng = np.random.default_rng(0)
    rows = []
    image_count = 0
    for cls in CLASSES:
        for lesion_i in range(n_per_class):
            lid = f"{cls}_lesion_{lesion_i:03d}"
            n_images = rng.integers(1, lesions_per_patient + 1)
            for _ in range(int(n_images)):
                rows.append({
                    "lesion_id": lid,
                    "image_id": f"img_{image_count:06d}",
                    "dx": cls,
                    "age": float(rng.integers(20, 85)),
                    "sex": rng.choice(["male", "female", "unknown"]),
                    "localization": rng.choice(["face", "back", "lower extremity"]),
                })
                image_count += 1
    df = pd.DataFrame(rows)
    df["dx"] = df["dx"].astype("category")
    return df


# ---------------------------------------------------------------------------
# splits
# ---------------------------------------------------------------------------

def test_splits_disjoint_at_lesion_level():
    """The same lesion_id MUST NOT appear in two splits."""
    df = _toy_metadata()
    splits = make_splits(df, val_frac=0.15, test_frac=0.15, seed=42)
    train_ids = set(splits.train["lesion_id"])
    val_ids = set(splits.val["lesion_id"])
    test_ids = set(splits.test["lesion_id"])
    assert train_ids.isdisjoint(val_ids), "train and val share lesions (data leakage)"
    assert train_ids.isdisjoint(test_ids), "train and test share lesions (data leakage)"
    assert val_ids.isdisjoint(test_ids), "val and test share lesions"


def test_splits_cover_every_image():
    df = _toy_metadata()
    splits = make_splits(df, val_frac=0.15, test_frac=0.15, seed=42)
    total = len(splits.train) + len(splits.val) + len(splits.test)
    assert total == len(df), f"split sizes {total} != total {len(df)}"


def test_splits_stratified_every_class_present():
    df = _toy_metadata()
    splits = make_splits(df, val_frac=0.15, test_frac=0.15, seed=42)
    for name, sub in [("train", splits.train), ("val", splits.val), ("test", splits.test)]:
        present = set(sub["dx"].unique())
        missing = set(CLASSES) - present
        assert not missing, f"split {name} missing classes {missing}"


def test_splits_reproducible_with_seed():
    df = _toy_metadata()
    s1 = make_splits(df, seed=42)
    s2 = make_splits(df, seed=42)
    assert list(s1.test["image_id"]) == list(s2.test["image_id"])


# ---------------------------------------------------------------------------
# class weights
# ---------------------------------------------------------------------------

def test_class_weights_inverse_frequency():
    df = _toy_metadata()
    splits = make_splits(df, seed=42)
    w = class_weights(splits.train)
    assert w.shape == (len(CLASSES),)
    assert np.all(w > 0)
    # Larger weight for rarer class. We verify with a synthetic case
    # where one class is much rarer.


def test_class_weights_inverse_frequency_pattern():
    classes = ["a", "b", "c"]
    df = pd.DataFrame({
        "dx": pd.Categorical(["a"] * 100 + ["b"] * 50 + ["c"] * 10, categories=classes),
    })
    w = class_weights(df, classes=classes)
    # Rarer class should have larger weight
    assert w[2] > w[1] > w[0], f"weights {w} should be increasing as classes become rarer"


# ---------------------------------------------------------------------------
# classification report
# ---------------------------------------------------------------------------

def test_classification_report_shapes():
    rng = np.random.default_rng(0)
    n = 200
    n_classes = len(CLASSES)
    y_true = rng.integers(0, n_classes, size=n)
    y_proba = rng.dirichlet(np.ones(n_classes), size=n)
    y_pred = y_proba.argmax(axis=1)
    rep = compute_classification_report(y_true, y_pred, y_proba)
    assert rep.confusion_matrix.shape == (n_classes, n_classes)
    assert len(rep.per_class) == n_classes
    assert rep.n_samples == n
    assert 0.0 <= rep.accuracy <= 1.0
    assert 0.0 <= rep.melanoma_pr_auc <= 1.0


def test_classification_report_perfect_predictions():
    n = 70
    y_true = np.arange(n) % len(CLASSES)
    y_proba = np.zeros((n, len(CLASSES)))
    y_proba[np.arange(n), y_true] = 1.0
    y_pred = y_proba.argmax(axis=1)
    rep = compute_classification_report(y_true, y_pred, y_proba)
    assert rep.accuracy == 1.0
    assert rep.cohen_kappa == 1.0
    assert rep.melanoma_pr_auc == 1.0


# ---------------------------------------------------------------------------
# calibration
# ---------------------------------------------------------------------------

def test_brier_score_perfect_zero():
    n = 50
    y_true = np.arange(n) % 7
    y_proba = np.zeros((n, 7))
    y_proba[np.arange(n), y_true] = 1.0
    assert brier_score_multiclass(y_true, y_proba) == 0.0


def test_brier_score_uniform_baseline():
    n = 100
    y_true = np.arange(n) % 7
    y_proba = np.full((n, 7), 1 / 7)
    bs = brier_score_multiclass(y_true, y_proba)
    expected = (1 - 1 / 7) ** 2 + 6 * (1 / 7) ** 2
    assert abs(bs - expected) < 1e-9


def test_ece_perfect_calibration_zero():
    n = 200
    y_true = np.zeros(n, dtype=int)
    y_proba = np.zeros((n, 7))
    y_proba[:, 0] = 1.0
    assert expected_calibration_error(y_true, y_proba, n_bins=15) == 0.0


def test_reliability_diagram_returns_dataframe():
    rng = np.random.default_rng(0)
    n = 200
    y_true = rng.integers(0, 7, n)
    y_proba = rng.dirichlet(np.ones(7), size=n)
    df = reliability_diagram_data(y_true, y_proba)
    expected_cols = {"bin_lo", "bin_hi", "avg_confidence", "accuracy", "count"}
    assert expected_cols.issubset(set(df.columns))
    assert (df["count"] > 0).all()


# ---------------------------------------------------------------------------
# subgroup performance
# ---------------------------------------------------------------------------

def test_subgroup_performance_returns_one_row_per_group():
    rng = np.random.default_rng(0)
    n = 100
    y_true = rng.integers(0, 7, n)
    y_pred = y_true.copy()
    flip = rng.random(n) < 0.2
    y_pred[flip] = (y_pred[flip] + 1) % 7
    sex = pd.Series(rng.choice(["male", "female", "unknown"], size=n))
    df = subgroup_performance(y_true, y_pred, sex)
    assert set(df["subgroup"].tolist()) == {"male", "female", "unknown"}


# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------

def test_dangerous_class_is_melanoma():
    assert DANGEROUS_CLASS == "mel"
    assert DANGEROUS_CLASS in CLASSES


if __name__ == "__main__":
    import traceback
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception:
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
            failed += 1
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(0 if failed == 0 else 1)
