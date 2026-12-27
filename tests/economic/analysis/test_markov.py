"""Tests for MarkovRegimeDetector.

All tests that require model fitting are skipped when statsmodels is not
installed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------


def make_panel(n_countries: int = 2, n_years: int = 30, seed: int = 7) -> pd.DataFrame:
    """Build a panel large enough for MS-AR fitting (>= 20 obs per country)."""
    rng = np.random.default_rng(seed)
    countries = ["US", "DE"][:n_countries]
    years = list(range(1990, 1990 + n_years))
    idx = pd.MultiIndex.from_product(
        [countries, years], names=["REF_AREA", "TIME_PERIOD"]
    )
    size = len(idx)
    df = pd.DataFrame(
        {
            "NGDP_RPCH": rng.standard_normal(size) * 2 + 2.5,
            "PCPIPCH": rng.standard_normal(size) + 2.0,
        },
        index=idx,
    )
    return df


# Conditional skip marker â€” only import after confirming statsmodels is present.
_has_statsmodels = False
try:
    import statsmodels  # noqa: F401

    _has_statsmodels = True
except ImportError:
    pass

needs_statsmodels = pytest.mark.skipif(
    not _has_statsmodels, reason="statsmodels not installed"
)

# Import the class unconditionally â€” it must not fail on import.
from macropy.analysis.economic.markov import MarkovRegimeDetector  # noqa: E402

# ======================================================================
# Import & validation (no statsmodels required)
# ======================================================================


class TestMarkovRegimeDetectorImport:
    def test_import_succeeds(self):
        assert MarkovRegimeDetector is not None

    def test_rejects_flat_dataframe(self):
        flat = pd.DataFrame({"NGDP_RPCH": [1.0, 2.0]})
        with pytest.raises(ValueError, match="MultiIndex"):
            MarkovRegimeDetector(flat)

    def test_rejects_missing_growth_col(self):
        panel = make_panel()
        with pytest.raises(ValueError, match="not found"):
            MarkovRegimeDetector(panel, growth_col="NOT_REAL")

    def test_init_does_not_fit(self):
        panel = make_panel()
        detector = MarkovRegimeDetector(panel)
        assert len(detector.fitted_countries) == 0


# ======================================================================
# fit() and detect() (require statsmodels)
# ======================================================================


class TestMarkovRegimeDetectorFit:
    @needs_statsmodels
    def test_fit_returns_self(self):
        panel = make_panel()
        detector = MarkovRegimeDetector(panel, min_obs=20)
        result = detector.fit()
        assert result is detector

    @needs_statsmodels
    def test_fitted_countries_non_empty(self):
        panel = make_panel()
        detector = MarkovRegimeDetector(panel, min_obs=20)
        detector.fit()
        assert len(detector.fitted_countries) > 0

    @needs_statsmodels
    def test_min_obs_skips_short_series(self):
        panel = make_panel(n_years=15)
        detector = MarkovRegimeDetector(panel, min_obs=20)
        detector.fit()
        assert len(detector.fitted_countries) == 0

    @needs_statsmodels
    def test_detect_returns_series(self):
        panel = make_panel()
        detector = MarkovRegimeDetector(panel, min_obs=20)
        labels = detector.detect()
        assert isinstance(labels, pd.Series)

    @needs_statsmodels
    def test_detect_has_multiindex(self):
        panel = make_panel()
        detector = MarkovRegimeDetector(panel, min_obs=20)
        labels = detector.detect()
        assert isinstance(labels.index, pd.MultiIndex)

    @needs_statsmodels
    def test_detect_name_is_regime(self):
        panel = make_panel()
        labels = MarkovRegimeDetector(panel, min_obs=20).detect()
        assert labels.name == "regime"

    @needs_statsmodels
    def test_detect_2state_label_values(self):
        panel = make_panel()
        labels = MarkovRegimeDetector(panel, n_states=2, min_obs=20).detect()
        valid = {"expansion", "recession"}
        assert set(labels.dropna().unique()).issubset(valid)

    @needs_statsmodels
    def test_detect_triggers_fit_if_not_yet_fitted(self):
        """detect() without a prior fit() call must auto-fit."""
        panel = make_panel()
        detector = MarkovRegimeDetector(panel, min_obs=20)
        labels = detector.detect()
        assert isinstance(labels, pd.Series)
        assert len(detector.fitted_countries) > 0


# ======================================================================
# smoothed_probs / filtered_probs
# ======================================================================


class TestMarkovRegimeDetectorProbs:
    @needs_statsmodels
    def test_smoothed_probs_returns_dataframe(self):
        panel = make_panel()
        detector = MarkovRegimeDetector(panel, n_states=2, min_obs=20)
        detector.fit()
        country = detector.fitted_countries[0]
        probs = detector.smoothed_probs(country)
        assert isinstance(probs, pd.DataFrame)

    @needs_statsmodels
    def test_smoothed_probs_sums_to_one(self):
        panel = make_panel()
        detector = MarkovRegimeDetector(panel, n_states=2, min_obs=20)
        detector.fit()
        country = detector.fitted_countries[0]
        probs = detector.smoothed_probs(country)
        row_sums = probs.sum(axis=1)
        assert (row_sums - 1.0).abs().max() < 1e-6

    @needs_statsmodels
    def test_smoothed_probs_columns_are_state_labels(self):
        panel = make_panel()
        detector = MarkovRegimeDetector(panel, n_states=2, min_obs=20)
        detector.fit()
        country = detector.fitted_countries[0]
        probs = detector.smoothed_probs(country)
        assert set(probs.columns).issubset({"expansion", "recession"})

    @needs_statsmodels
    def test_smoothed_probs_unfitted_country_raises(self):
        panel = make_panel()
        detector = MarkovRegimeDetector(panel, min_obs=20)
        detector.fit()
        with pytest.raises(KeyError):
            detector.smoothed_probs("ZZ")

    @needs_statsmodels
    def test_filtered_probs_sums_to_one(self):
        panel = make_panel()
        detector = MarkovRegimeDetector(panel, n_states=2, min_obs=20)
        detector.fit()
        country = detector.fitted_countries[0]
        probs = detector.filtered_probs(country)
        row_sums = probs.sum(axis=1)
        assert (row_sums - 1.0).abs().max() < 1e-6


# ======================================================================
# summary
# ======================================================================


class TestMarkovRegimeDetectorSummary:
    @needs_statsmodels
    def test_summary_before_fit_raises(self):
        panel = make_panel()
        detector = MarkovRegimeDetector(panel, min_obs=20)
        with pytest.raises(RuntimeError):
            detector.summary()

    @needs_statsmodels
    def test_summary_columns(self):
        panel = make_panel()
        detector = MarkovRegimeDetector(panel, min_obs=20)
        detector.fit()
        summ = detector.summary()
        for col in ("aic", "bic", "llf", "n_obs"):
            assert col in summ.columns

    @needs_statsmodels
    def test_summary_index_is_countries(self):
        panel = make_panel()
        detector = MarkovRegimeDetector(panel, min_obs=20)
        detector.fit()
        summ = detector.summary()
        assert set(summ.index).issubset({"US", "DE"})
