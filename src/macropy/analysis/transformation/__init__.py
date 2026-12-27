"""Transformation subpackage — prepare the canonical panel for analysis.

Public API
----------
- ``DerivedIndicators``     — lags, growth rates, HP-filter, ratios
- ``FeatureMatrixPreparer`` — MultiIndex → X (samples×features) + y (response)
"""

from macropy.analysis.transformation.derived import DerivedIndicators
from macropy.analysis.transformation.feature_matrix import FeatureMatrixPreparer
from macropy.analysis.transformation.normalizer import Normalizer
from macropy.analysis.transformation.quarterly import (
    QUARTERLY_DEFAULTS,
    QuarterlyDerivedIndicators,
)

__all__ = [
    "DerivedIndicators",
    "FeatureMatrixPreparer",
    "Normalizer",
    "QuarterlyDerivedIndicators",
    "QUARTERLY_DEFAULTS",
]
