"""Transformation subpackage — prepare the canonical panel for analysis.

Public API
----------
- ``DerivedIndicators``     — lags, growth rates, HP-filter, ratios
- ``FeatureMatrixPreparer`` — MultiIndex → X (samples×features) + y (response)
"""

from macropy.transformation.derived import DerivedIndicators
from macropy.transformation.feature_matrix import FeatureMatrixPreparer
from macropy.transformation.normalizer import Normalizer
from macropy.transformation.quarterly import (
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
