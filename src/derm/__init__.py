"""derm — dermatology image classification with calibration and bias analysis."""

from .data import (
    CLASSES,
    CLASS_DESCRIPTIONS,
    DANGEROUS_CLASS,
    DatasetSplits,
    class_weights,
    load_metadata,
    make_splits,
    make_torch_dataset,
)
from .eval import (
    ClassificationReport,
    brier_score_multiclass,
    compute_classification_report,
    expected_calibration_error,
    reliability_diagram_data,
    subgroup_performance,
)

__version__ = "0.1.0"

__all__ = [
    "CLASSES",
    "CLASS_DESCRIPTIONS",
    "ClassificationReport",
    "DANGEROUS_CLASS",
    "DatasetSplits",
    "brier_score_multiclass",
    "class_weights",
    "compute_classification_report",
    "expected_calibration_error",
    "load_metadata",
    "make_splits",
    "make_torch_dataset",
    "reliability_diagram_data",
    "subgroup_performance",
]


def lazy_models():
    """Lazy import for the models module (avoids requiring torch in CI)."""
    from . import models  # noqa: F401
    return models
