"""MarkovRegimeDetector — Markov-switching AR model for probabilistic regime labelling.

Requires ``statsmodels``.  Imports cleanly without it; raises ``ImportError``
at ``fit()`` time with a clear install instruction.

Unlike the rule-based :class:`~macropy.analysis.RegimeDetector`,
this detector:

* Fits a Markov-switching autoregression (MS-AR) per country using the
  Kim (1994) filter and smoother implemented in
  ``statsmodels.tsa.regime_switching.markov_autoregression``.
* Infers regime probabilities endogenously from the data — no threshold is
  required.
* Assigns a hard label to the most probable smoothed regime state at each
  observation.
* Exposes the full smoothed probability matrix for uncertainty-aware
  downstream use.

Output format
-------------
``detect()`` returns a ``pd.Series`` with a ``(REF_AREA, TIME_PERIOD)``
MultiIndex and string labels, **exactly matching the output format of**
``RegimeDetector.detect()``, so the two detectors are drop-in compatible.

State labelling convention (2-state model)
------------------------------------------
The state with the **higher mean growth** is labelled ``"expansion"``; the
other is labelled ``"recession"``.  For ``n_states > 2`` states are ordered
by mean growth and labelled ``"state_0"`` (lowest) … ``"state_{k}"`` (highest).

Example
-------
>>> from macropy.analysis import MarkovRegimeDetector
>>> detector = MarkovRegimeDetector(panel, growth_col="NGDP_RPCH", n_states=2)
>>> labels = detector.detect()                  # same format as RegimeDetector
>>> probs  = detector.smoothed_probs("US")      # (TIME_PERIOD, n_states) DataFrame
>>> print(detector.summary())
"""

from __future__ import annotations

from logging import getLogger as setup_logger
from typing import Dict, List

import numpy as np
import pandas as pd

from macropy.config.config_economic_schema import PANEL_SCHEMA

__all__ = ["MarkovRegimeDetector"]

logger = setup_logger(__name__)

_AREA = PANEL_SCHEMA["area_col"]
_TIME = PANEL_SCHEMA["time_col"]

# Hard state labels for the 2-state case
_EXPANSION_LABEL = "expansion"
_RECESSION_LABEL = "recession"


class MarkovRegimeDetector:
    """Markov-switching autoregression regime detector.

    Parameters
    ----------
    panel:
        Canonical MultiIndex ``(REF_AREA, TIME_PERIOD)`` panel.
    growth_col:
        Column name of the real GDP growth rate (default ``"NGDP_RPCH"``).
    n_states:
        Number of latent regime states.  2 gives the standard
        expansion/recession dichotomy.  Higher values allow for
        stagnation or stagflation states.
    k_ar_diff:
        Autoregressive order of the switching model (AR lags in each state).
        Default 1 (MS-AR(1)).
    min_obs:
        Minimum non-NaN observations required per country.  Countries with
        fewer observations are skipped.

    Raises
    ------
    ValueError
        If *growth_col* is not in the panel.
    """

    def __init__(
        self,
        panel: pd.DataFrame,
        growth_col: str = "NGDP_RPCH",
        n_states: int = 2,
        k_ar_diff: int = 1,
        min_obs: int = 20,
    ) -> None:
        self._validate(panel, growth_col)
        self._panel = panel
        self._growth_col = growth_col
        self._n_states = n_states
        self._k_ar_diff = k_ar_diff
        self._min_obs = min_obs
        self._results: Dict[str, object] = {}
        self._state_map: Dict[str, Dict[int, str]] = {}  # country → {raw_state: label}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self) -> "MarkovRegimeDetector":
        """Fit the Markov-switching AR model for every country.

        Returns
        -------
        MarkovRegimeDetector
            Self — allows chaining ``detector.fit().detect()``.

        Raises
        ------
        ImportError
            If ``statsmodels`` is not installed.
        """
        try:
            from statsmodels.tsa.regime_switching.markov_autoregression import (
                MarkovAutoregression,
            )
        except ImportError:
            raise ImportError(
                "MarkovRegimeDetector requires statsmodels >= 0.13. "
                "Install with: pip install statsmodels"
            )

        countries = self._panel.index.get_level_values(0).unique().tolist()

        for country in countries:
            try:
                ts = self._panel.loc[country][self._growth_col].dropna().sort_index()
            except KeyError:
                continue

            if len(ts) < self._min_obs:
                logger.debug(
                    "MarkovRegimeDetector: skipping %s (only %d obs, need %d).",
                    country,
                    len(ts),
                    self._min_obs,
                )
                continue

            try:
                model = MarkovAutoregression(
                    ts.values.astype(float),
                    k_regimes=self._n_states,
                    order=self._k_ar_diff,
                    switching_ar=True,
                    switching_variance=True,
                )
                result = model.fit(disp=False)
                self._results[country] = result
                self._state_map[country] = self._build_state_map(result)
                logger.debug(
                    "MarkovRegimeDetector: fitted %s (%d obs, AIC=%.2f).",
                    country,
                    len(ts),
                    result.aic,
                )
            except Exception as exc:
                logger.warning("MarkovRegimeDetector: %s failed (%s).", country, exc)

        logger.info(
            "MarkovRegimeDetector: fitted %d / %d countries.",
            len(self._results),
            len(countries),
        )
        return self

    def detect(self) -> pd.Series:
        """Return a MultiIndex Series with regime labels for every observation.

        Unfitted countries are silently omitted.  Call :meth:`fit` first.

        Returns
        -------
        pandas.Series
            Index: ``(REF_AREA, TIME_PERIOD)``.  Values: string regime labels
            (``"expansion"`` / ``"recession"`` for 2-state; ``"state_0"`` …
            ``"state_{k}"`` for *k* > 2 states, where 0 = lowest growth).
            Name: ``"regime"``.
        """
        if not self._results:
            self.fit()

        parts: List[pd.Series] = []
        for country, result in self._results.items():
            ts = self._panel.loc[country][self._growth_col].dropna().sort_index()
            smoothed = result.smoothed_marginal_probabilities
            # Shape: (n_obs - k_ar_diff, n_states).  The first k_ar_diff
            # observations are consumed as initial AR conditions.
            hard_state = np.argmax(smoothed, axis=1)
            state_map = self._state_map[country]
            labels = [state_map[int(s)] for s in hard_state]
            ts_index = ts.index[self._k_ar_diff :]
            idx = pd.MultiIndex.from_arrays(
                [[country] * len(ts_index), list(ts_index)],
                names=[_AREA, _TIME],
            )
            parts.append(pd.Series(labels, index=idx, dtype="object", name="regime"))

        if not parts:
            return pd.Series(dtype="object", name="regime")

        return pd.concat(parts).sort_index()

    def smoothed_probs(self, country: str) -> pd.DataFrame:
        """Return the smoothed marginal regime probabilities for a country.

        Parameters
        ----------
        country:
            REF_AREA code.  Must have been fitted.

        Returns
        -------
        pandas.DataFrame
            Index: TIME_PERIOD.  Columns: one per state (labelled by their
            string regime name, e.g. ``"expansion"``, ``"recession"``).
            Values are probabilities (0–1).

        Raises
        ------
        KeyError
            If *country* was not fitted.
        """
        if country not in self._results:
            raise KeyError(
                f"No fitted model for '{country}'. "
                "Call fit() first and ensure the country has enough observations."
            )
        result = self._results[country]
        ts = self._panel.loc[country][self._growth_col].dropna().sort_index()
        probs = result.smoothed_marginal_probabilities  # (n_obs - k_ar_diff, n_states)
        ts_index = ts.index[self._k_ar_diff :]
        state_map = self._state_map[country]
        col_names = [state_map[i] for i in range(self._n_states)]
        df = pd.DataFrame(probs, index=ts_index, columns=col_names)
        df.index.name = _TIME
        return df

    def filtered_probs(self, country: str) -> pd.DataFrame:
        """Return the filtered (one-step-ahead) regime probabilities.

        Unlike :meth:`smoothed_probs`, filtered probabilities use only
        information up to time *t* and are appropriate for real-time
        monitoring without hindsight bias.

        Parameters
        ----------
        country:
            REF_AREA code.  Must have been fitted.

        Returns
        -------
        pandas.DataFrame
            Same format as :meth:`smoothed_probs`.
        """
        if country not in self._results:
            raise KeyError(f"No fitted model for '{country}'.")
        result = self._results[country]
        ts = self._panel.loc[country][self._growth_col].dropna().sort_index()
        probs = result.filtered_marginal_probabilities  # (n_obs - k_ar_diff, n_states)
        ts_index = ts.index[self._k_ar_diff :]
        state_map = self._state_map[country]
        col_names = [state_map[i] for i in range(self._n_states)]
        df = pd.DataFrame(probs, index=ts_index, columns=col_names)
        df.index.name = _TIME
        return df

    def summary(self) -> pd.DataFrame:
        """Return per-country model diagnostics.

        Returns
        -------
        pandas.DataFrame
            Columns: ``aic``, ``bic``, ``llf``, ``n_obs``.  Index: REF_AREA.
        """
        if not self._results:
            raise RuntimeError("Call fit() before summary().")
        rows = {}
        for country, result in self._results.items():
            ts = self._panel.loc[country][self._growth_col].dropna()
            rows[country] = {
                "aic": round(result.aic, 2),
                "bic": round(result.bic, 2),
                "llf": round(result.llf, 2),
                "n_obs": len(ts),
            }
        return pd.DataFrame(rows).T

    @property
    def fitted_countries(self) -> List[str]:
        """Countries for which a model was successfully fitted."""
        return list(self._results.keys())

    def select_n_states(
        self,
        country: str,
        n_states_range: tuple[int, int] = (2, 4),
        ic: str = "bic",
    ) -> dict:
        """Select the optimal number of Markov states for a single country.

        Fits separate MS-AR models for each candidate number of states and
        returns the information criteria table plus the recommended state count.

        Parameters
        ----------
        country:
            REF_AREA code to evaluate.
        n_states_range:
            Inclusive ``(min, max)`` range of state counts to test.
            Default ``(2, 4)``.
        ic:
            Information criterion to minimise: ``"aic"`` or ``"bic"``
            (default).  BIC penalises model complexity more strongly and
            tends to favour more parsimonious state counts.

        Returns
        -------
        dict
            Keys:

            - ``"ic_table"`` — :class:`~pandas.DataFrame` with columns
              ``n_states``, ``aic``, ``bic``, ``llf``.
            - ``"best_n_states"`` — integer, the state count with the
              lowest *ic* value.
            - ``"ic_used"`` — the criterion that was minimised.

        Raises
        ------
        ImportError
            If ``statsmodels`` is not installed.
        ValueError
            If *country* has insufficient observations.
        """
        try:
            from statsmodels.tsa.regime_switching.markov_autoregression import (
                MarkovAutoregression,
            )
        except ImportError:
            raise ImportError(
                "MarkovRegimeDetector.select_n_states() requires statsmodels >= 0.13."
            )
        if ic not in ("aic", "bic"):
            raise ValueError(f"ic must be 'aic' or 'bic', got '{ic}'.")

        try:
            ts = self._panel.loc[country][self._growth_col].dropna().sort_index()
        except KeyError:
            raise ValueError(f"Country '{country}' not found in panel.")
        if len(ts) < self._min_obs:
            raise ValueError(
                f"Country '{country}' has only {len(ts)} observations "
                f"(need {self._min_obs})."
            )

        n_min, n_max = int(n_states_range[0]), int(n_states_range[1])
        if n_min < 2:
            raise ValueError("n_states_range minimum must be at least 2.")

        rows: list[dict] = []
        for k in range(n_min, n_max + 1):
            try:
                model = MarkovAutoregression(
                    ts.values.astype(float),
                    k_regimes=k,
                    order=self._k_ar_diff,
                    switching_ar=True,
                    switching_variance=True,
                )
                res = model.fit(disp=False)
                rows.append(
                    {
                        "n_states": k,
                        "aic": round(res.aic, 4),
                        "bic": round(res.bic, 4),
                        "llf": round(res.llf, 4),
                    }
                )
                logger.debug(
                    "select_n_states: %s k=%d AIC=%.2f BIC=%.2f",
                    country,
                    k,
                    res.aic,
                    res.bic,
                )
            except Exception as exc:
                logger.warning(
                    "select_n_states: k=%d failed for %s (%s).", k, country, exc
                )

        if not rows:
            raise RuntimeError(f"All models failed for country '{country}'.")

        ic_table = pd.DataFrame(rows).set_index("n_states")
        best_k = int(ic_table[ic].idxmin())
        logger.info(
            "select_n_states: %s — best n_states=%d (by %s=%.4f).",
            country,
            best_k,
            ic,
            ic_table.loc[best_k, ic],
        )
        return {
            "ic_table": ic_table.reset_index(),
            "best_n_states": best_k,
            "ic_used": ic,
        }

    def ic_table(self, ic: str = "bic") -> pd.DataFrame:
        """Return a fitted-model IC table for all countries.

        Requires :meth:`fit` to have been called.

        Parameters
        ----------
        ic:
            Column to sort by: ``"aic"`` or ``"bic"``.

        Returns
        -------
        pandas.DataFrame
            Columns: ``aic``, ``bic``, ``llf``, ``n_obs``, ``n_states``.
            Sorted by *ic* ascending.
        """
        if not self._results:
            return pd.DataFrame(columns=["aic", "bic", "llf", "n_obs", "n_states"])
        rows = {}
        for country, result in self._results.items():
            ts = self._panel.loc[country][self._growth_col].dropna()
            rows[country] = {
                "aic": round(result.aic, 4),
                "bic": round(result.bic, 4),
                "llf": round(result.llf, 4),
                "n_obs": len(ts),
                "n_states": self._n_states,
            }
        df = pd.DataFrame(rows).T
        if ic in df.columns:
            df = df.sort_values(ic)
        return df

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_state_map(self, result) -> Dict[int, str]:
        """Map raw state indices (0..k-1) to human-readable labels.

        For 2-state models the state with higher mean growth → "expansion",
        the other → "recession".  For k > 2 states: "state_0" (lowest mean)
        … "state_{k-1}" (highest mean).

        statsmodels names the constant parameters ``const[0]``, ``const[1]``
        etc. in ``model.param_names``; ``result.params`` is a plain numpy
        array indexed positionally.
        """
        try:
            # Build a name→value lookup for the fitted parameters.
            param_names = list(result.model.param_names)
            param_dict = dict(zip(param_names, result.params))
            means = np.array(
                [float(param_dict[f"const[{i}]"]) for i in range(self._n_states)]
            )
        except Exception:
            # Fallback: identity mapping with generic labels
            return {i: f"state_{i}" for i in range(self._n_states)}

        # Rank states by mean (ascending)
        order = np.argsort(means)  # order[0] = index of lowest-mean state

        if self._n_states == 2:
            recession_raw = int(order[0])
            expansion_raw = int(order[1])
            return {recession_raw: _RECESSION_LABEL, expansion_raw: _EXPANSION_LABEL}

        # Generic labelling for n_states > 2
        return {int(order[i]): f"state_{i}" for i in range(self._n_states)}

    def _validate(self, panel: pd.DataFrame, growth_col: str) -> None:
        if not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
            raise ValueError(
                "MarkovRegimeDetector expects a MultiIndex panel (REF_AREA, TIME_PERIOD)."
            )
        if growth_col not in panel.columns:
            raise ValueError(
                f"Growth column '{growth_col}' not found in panel. "
                f"Available: {list(panel.columns)}"
            )
