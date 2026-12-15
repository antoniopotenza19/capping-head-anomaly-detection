"""Machine-learning contracts for versioned PLANT experiments.

The ML package is intentionally separate from EXP-001.  Statistical detectors remain the
interpretable production baseline, while EXP-002 implementations consume persisted R2
artifacts and must respect the frozen temporal evaluation protocol.
"""

from app.ml.contracts import (
    DEFAULT_FEATURE_COLUMNS,
    FeatureMatrixContract,
    select_fit_frame,
    select_scoring_frame,
    validate_feature_frame,
)
from app.ml.feature_matrix import (
    FeatureMatrixBuild,
    build_and_write_feature_matrix,
    build_feature_matrix,
    write_feature_matrix_outputs,
)

__all__ = [
    "DEFAULT_FEATURE_COLUMNS",
    "FeatureMatrixBuild",
    "FeatureMatrixContract",
    "build_and_write_feature_matrix",
    "build_feature_matrix",
    "select_fit_frame",
    "select_scoring_frame",
    "validate_feature_frame",
    "write_feature_matrix_outputs",
]
