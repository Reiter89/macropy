"""Phase transition dynamics: empirical Markov chain and survival analysis.

``PhaseTransitionMatrix``
    Fits a first-order Markov chain on an observed regime-label sequence and
    exposes one-step and n-step forward transition probabilities.

``PhaseDuration``
    Extracts run-length (phase duration) statistics from a turning-point
    table (``CycleDating.detect_peaks_troughs()`` output) and computes an
    empirical Kaplan-Meier survival curve per phase.

Example
-------
>>> from macropy.analysis.economic.regime import RegimeDetector
>>> from macropy.analysis.economic.cycle_dating import CycleDating
>>> from macropy.analysis.economic.phase_transition import (
...     PhaseTransitionMatrix, PhaseDuration
... )
>>>
>>> detector = RegimeDetector(panel)
>>> regimes = detector.detect_multivariate()
>>> ptm = PhaseTransitionMatrix(regimes)
>>> ptm.transition_matrix("US")
>>> ptm.n_step_probs("US", current_phase="expansion", n=5)
>>>
>>> dater = CycleDating(panel)
>>> turns = dater.detect_peaks_troughs()
>>> pd_obj = PhaseDuration(turns, current_year=2024)
>>> pd_obj.summary("US")
"""

from __future__ import annotations

from logging import getLogger as setup_logger
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from macropy.config.analysis.config_schema import PANEL_SCHEMA

__all__ = ["PhaseTransitionMatrix", "PhaseDuration"]

logger = setup_logger(__name__)

_AREA = PANEL_SCHEMA["area_col"]
_TIME = PANEL_SCHEMA["time_col"]


# ---------------------------------------------------------------------------
# PhaseTransitionMatrix
# ---------------------------------------------------------------------------


class PhaseTransitionMatrix:
    """Empirical first-order Markov chain on business-cycle phase labels.

    Parameters
    ----------
    regimes:
        MultiIndex Series ``(REF_AREA, TIME_PERIOD)`` → regime string.
        Typically the output of ``RegimeDetector.detect_multivariate()``.
    min_transitions:
        Minimum number of observed transitions required for a country to be
        included in per-country matrices.  Countries below this threshold are
        still included in pooled matrices.  Default ``5``.
    """

    def __init__(
        self,
        regimes: pd.Series,
        min_transitions: int = 5,
    ) -> None:
        if not isinstance(regimes.index, pd.MultiIndex):
            raise ValueError("regimes must have a (REF_AREA, TIME_PERIOD) MultiIndex.")
        self._regimes = regimes.sort_index()
        self._min_transitions = min_transitions
        self._phases: List[str] = sorted(
            s for s in self._regimes.unique() if s != "unknown"
        )
        self._matrices: Dict[str, pd.DataFrame] = {}
        self._pooled: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def phases(self) -> List[str]:
        """Sorted list of phase labels (excluding ``"unknown"``)."""
        return list(self._phases)

    def transition_matrix(self, country: Optional[str] = None) -> pd.DataFrame:
        """One-step empirical transition probability matrix.

        Parameters
        ----------
        country:
            REF_AREA code.  When ``None`` (or ``"pooled"``), the matrix is
            built by pooling all countries' sequences.

        Returns
        -------
        pandas.DataFrame
            Rows = from-phase, columns = to-phase.  Each row sums to 1.0
            (or 0.0 if a phase was never observed as a starting state).
        """
        if country is None or country == "pooled":
            return self._get_pooled()
        if country not in self._matrices:
            self._matrices[country] = self._fit_country(country)
        return self._matrices[country]

    def n_step_probs(
        self,
        current_phase: str,
        n: int,
        country: Optional[str] = None,
    ) -> pd.DataFrame:
        """Predicted phase distribution at horizons 1 … n years ahead.

        Parameters
        ----------
        current_phase:
            The phase the economy is currently in.
        n:
            Forecast horizon (years).
        country:
            REF_AREA code, or ``None`` for the pooled matrix.

        Returns
        -------
        pandas.DataFrame
            Index = horizon (1 … n), columns = phase labels.  Values are
            predicted probabilities (row-wise sum ≈ 1.0).
        """
        tm = self.transition_matrix(country).values
        phases = self.phases

        if current_phase not in phases:
            raise ValueError(f"Phase '{current_phase}' not found. Available: {phases}")

        state = np.zeros(len(phases))
        state[phases.index(current_phase)] = 1.0

        rows = []
        for h in range(1, n + 1):
            state = state @ tm
            rows.append(state.copy())

        return pd.DataFrame(rows, index=range(1, n + 1), columns=phases)

    def switch_risk(
        self,
        countries: Optional[Sequence[str]] = None,
    ) -> pd.DataFrame:
        """Per-country phase switch risk derived from current phase + transition matrix.

        For each country, reads the most recent non-unknown phase label from
        ``self._regimes``, looks up the corresponding transition row, and reports:

        * ``current_phase`` — the last observed phase.
        * ``p_stay`` — probability of remaining in that phase next year.
        * ``p_switch`` — 1 − p_stay; overall probability of *any* transition.
        * ``next_phase`` — the single most likely destination phase (excl. current).
        * ``p_next`` — probability of transitioning specifically to ``next_phase``.

        Countries with too few transitions to build a reliable per-country matrix
        fall back to the pooled matrix.

        Parameters
        ----------
        countries:
            Optional list of REF_AREA codes to include.  When ``None``, all
            countries present in ``self._regimes`` are evaluated.

        Returns
        -------
        pd.DataFrame
            Indexed by country, sorted by ``p_switch`` descending so the highest
            switch-risk countries appear at the top.
        """
        all_countries = list(self._regimes.index.get_level_values(0).unique())
        if countries is not None:
            all_countries = [c for c in countries if c in all_countries]

        rows = []
        for country in all_countries:
            try:
                seq = self._regimes.xs(country, level=0).sort_index()
                seq = seq[seq != "unknown"]
                if seq.empty:
                    continue
                current_phase = str(seq.iloc[-1])
                # Try per-country matrix; fall back to pooled when too sparse
                try:
                    tm = self.transition_matrix(country)
                except Exception:
                    tm = self._get_pooled()
                if current_phase not in tm.index:
                    tm = self._get_pooled()
                if current_phase not in tm.index:
                    continue
                row_probs = tm.loc[current_phase]
                p_stay = float(row_probs.get(current_phase, 0.0))
                p_switch = round(1.0 - p_stay, 3)
                other = row_probs.drop(current_phase, errors="ignore")
                next_phase = str(other.idxmax()) if not other.empty else ""
                p_next = round(float(other.max()), 3) if not other.empty else 0.0
                rows.append(
                    {
                        "country": country,
                        "current_phase": current_phase,
                        "p_stay": round(p_stay, 3),
                        "p_switch": p_switch,
                        "next_phase": next_phase,
                        "p_next": p_next,
                    }
                )
            except Exception as exc:
                logger.debug("switch_risk: failed for %s: %s", country, exc)

        if not rows:
            return pd.DataFrame(
                columns=[
                    "country",
                    "current_phase",
                    "p_stay",
                    "p_switch",
                    "next_phase",
                    "p_next",
                ]
            ).set_index("country")

        return (
            pd.DataFrame(rows)
            .set_index("country")
            .sort_values("p_switch", ascending=False)
        )

    def styled_switch_risk(
        self,
        countries: Optional[Sequence[str]] = None,
    ) -> "pd.io.formats.style.Styler":
        """Gradient-styled version of :meth:`switch_risk` for notebook display.

        Columns ``p_switch`` and ``p_next`` are colour-coded red (high risk) → green
        (low risk).  ``p_stay`` is colour-coded green (high stability) → red.

        Parameters
        ----------
        countries:
            Optional list of REF_AREA codes to include.

        Returns
        -------
        pandas.io.formats.style.Styler
        """
        df = self.switch_risk(countries=countries)
        if df.empty:
            return df.style
        pct_cols = [c for c in ["p_stay", "p_switch", "p_next"] if c in df.columns]
        fmt = {c: "{:.1%}" for c in pct_cols}
        styler = df.style.format(fmt).set_caption(
            "Phase Switch Risk — Current Phase & 1-Year Transition Probabilities"
        )
        if "p_switch" in df.columns:
            styler = styler.background_gradient(
                subset=["p_switch"], cmap="YlOrRd", axis=0
            )
        if "p_stay" in df.columns:
            styler = styler.background_gradient(
                subset=["p_stay"], cmap="YlGn_r", axis=0
            )
        if "p_next" in df.columns:
            styler = styler.background_gradient(
                subset=["p_next"], cmap="YlOrRd", axis=0
            )
        return styler

    def styled_table(
        self,
        country: Optional[str] = None,
        cmap: str = "YlOrRd",
    ) -> "pd.io.formats.style.Styler":
        """Return a gradient-styled transition-matrix table for notebook display.

        Parameters
        ----------
        country:
            REF_AREA code, or ``None`` for the pooled matrix.
        cmap:
            Matplotlib colormap for the background gradient (default ``"YlOrRd"``).

        Returns
        -------
        pandas.io.formats.style.Styler
        """
        label = country if country else "Pooled"
        tm = self.transition_matrix(country)
        return (
            tm.style.background_gradient(cmap=cmap, axis=None)
            .format("{:.2f}")
            .set_caption(f"Phase Transition Matrix — {label}")
        )

    def expected_duration(self, country: Optional[str] = None) -> pd.Series:
        """Mean years spent in each phase, derived from the steady-state distribution.

        The steady-state probability π_i satisfies π = π · P.  The expected
        duration in phase i under a Markov chain is 1 / (1 - P_{ii}).

        Parameters
        ----------
        country:
            REF_AREA code, or ``None`` for the pooled matrix.

        Returns
        -------
        pandas.Series
            Index = phase label, values = expected years in that phase.
        """
        tm = self.transition_matrix(country)
        diag = np.diag(tm.values)
        with np.errstate(divide="ignore"):
            durations = np.where(diag < 1.0, 1.0 / (1.0 - diag), np.inf)
        return pd.Series(durations, index=tm.index, name="expected_duration_years")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _fit_country(self, country: str) -> pd.DataFrame:
        try:
            seq = self._regimes.xs(country, level=0).sort_index()
        except KeyError:
            raise KeyError(f"Country '{country}' not found in regime series.")

        seq = seq[seq != "unknown"]
        if len(seq) < self._min_transitions + 1:
            logger.warning(
                "PhaseTransitionMatrix: %s has only %d non-unknown observations "
                "(need %d+1). Returning uniform matrix.",
                country,
                len(seq),
                self._min_transitions,
            )
            n = len(self._phases)
            uniform = np.ones((n, n)) / n
            return pd.DataFrame(uniform, index=self._phases, columns=self._phases)

        return self._count_to_probs(seq.tolist())

    def _get_pooled(self) -> pd.DataFrame:
        if self._pooled is None:
            all_seqs: List[str] = []
            for country in self._regimes.index.get_level_values(0).unique():
                try:
                    seq = self._regimes.xs(country, level=0).sort_index()
                    all_seqs.extend(seq[seq != "unknown"].tolist())
                except KeyError:
                    continue
            self._pooled = self._count_to_probs(all_seqs)
        return self._pooled

    def _count_to_probs(self, sequence: List[str]) -> pd.DataFrame:
        """Build empirical transition probability matrix from a flat sequence."""
        phases = self._phases
        counts = pd.DataFrame(0, index=phases, columns=phases, dtype=float)
        for i in range(len(sequence) - 1):
            frm, to = sequence[i], sequence[i + 1]
            if frm in phases and to in phases:
                counts.loc[frm, to] += 1
        row_sums = counts.sum(axis=1)
        probs = counts.div(row_sums.replace(0, np.nan), axis=0).fillna(0.0)
        return probs


# ---------------------------------------------------------------------------
# PhaseDuration
# ---------------------------------------------------------------------------


class PhaseDuration:
    """Empirical phase-duration statistics from a turning-point table.

    Uses the ``CycleDating.detect_peaks_troughs()`` output to extract how
    long each contraction/expansion phase lasted across all countries, then
    computes summary statistics and a Kaplan-Meier survival curve.

    Parameters
    ----------
    turns:
        DataFrame from ``CycleDating.detect_peaks_troughs()`` with columns
        ``REF_AREA``, ``TIME_PERIOD``, ``type`` (``"peak"`` / ``"trough"``),
        ``value``.
    current_year:
        The most recent year in the data, used to compute ``elapsed_years``
        for the current phase.
    regimes:
        Optional MultiIndex Series ``(REF_AREA, TIME_PERIOD)`` → regime
        label (from ``RegimeDetector.detect_multivariate()``).  When provided,
        the *current* phase for each country is read from the most recent
        non-unknown label; otherwise it defaults to the phase following the
        last turning point.
    """

    _PHASE_FROM_TURN: Dict[str, str] = {
        "peak": "recession",  # after a peak → contraction begins
        "trough": "expansion",  # after a trough → expansion begins
    }

    def __init__(
        self,
        turns: pd.DataFrame,
        current_year: int,
        regimes: Optional[pd.Series] = None,
    ) -> None:
        required = {_AREA, _TIME, "type"}
        missing = required - set(turns.columns)
        if missing:
            raise ValueError(f"turns DataFrame is missing columns: {missing}")
        self._turns = turns.copy()
        self._current_year = current_year
        self._regimes = regimes
        self._durations: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def durations(self) -> pd.DataFrame:
        """All observed phase run lengths across countries.

        Returns
        -------
        pandas.DataFrame
            Columns: ``REF_AREA``, ``phase``, ``duration_years``.
            Each row is one complete phase episode.
        """
        if self._durations is not None:
            return self._durations
        rows = []
        for country, grp in self._turns.groupby(_AREA):
            grp = grp.sort_values(_TIME).reset_index(drop=True)
            for i in range(len(grp) - 1):
                turn_type = grp.loc[i, "type"]
                phase = self._PHASE_FROM_TURN.get(turn_type, "unknown")
                start = int(grp.loc[i, _TIME])
                end = int(grp.loc[i + 1, _TIME])
                duration = end - start
                if duration > 0:
                    rows.append(
                        {_AREA: country, "phase": phase, "duration_years": duration}
                    )
        self._durations = pd.DataFrame(rows)
        return self._durations

    def summary(self, country: Optional[str] = None) -> pd.DataFrame:
        """Duration statistics per phase.

        Parameters
        ----------
        country:
            REF_AREA code for country-specific statistics.  When ``None``,
            statistics are pooled across all countries.

        Returns
        -------
        pandas.DataFrame
            Index = phase label.  Columns: ``mean_duration``, ``median_duration``,
            ``p25_duration``, ``p75_duration``, ``n_episodes``,
            ``elapsed_years`` (current phase), ``survival_prob``.
        """
        df = self.durations()
        if df.empty:
            return pd.DataFrame()

        if country is not None:
            df_country = df[df[_AREA] == country]
            elapsed, current_phase = self._current_phase_info(country)
        else:
            df_country = df
            elapsed = None
            current_phase = None

        rows = []
        for phase, grp in df_country.groupby("phase"):
            durations = grp["duration_years"].values
            median_dur = float(np.median(durations))
            if elapsed is not None and phase == current_phase:
                surv = float(np.mean(durations >= elapsed))
            else:
                surv = np.nan
            rows.append(
                {
                    "phase": phase,
                    "mean_duration": round(float(np.mean(durations)), 2),
                    "median_duration": round(median_dur, 2),
                    "p25_duration": round(float(np.percentile(durations, 25)), 2),
                    "p75_duration": round(float(np.percentile(durations, 75)), 2),
                    "n_episodes": len(durations),
                    "elapsed_years": elapsed if phase == current_phase else np.nan,
                    "survival_prob": round(surv, 3) if not np.isnan(surv) else np.nan,
                }
            )
        result = pd.DataFrame(rows).set_index("phase") if rows else pd.DataFrame()
        return result

    def survival_curve(self, phase: str, country: Optional[str] = None) -> pd.DataFrame:
        """Kaplan-Meier–style empirical survival curve for a single phase.

        Parameters
        ----------
        phase:
            Phase name (e.g. ``"recession"``, ``"expansion"``).
        country:
            REF_AREA code, or ``None`` for pooled.

        Returns
        -------
        pandas.DataFrame
            Columns: ``years``, ``survival_prob``.  ``survival_prob[t]`` is
            the empirical probability that a phase episode lasts > t years.
        """
        df = self.durations()
        if country is not None:
            df = df[df[_AREA] == country]
        df = df[df["phase"] == phase]
        if df.empty:
            return pd.DataFrame(columns=["years", "survival_prob"])

        d = df["duration_years"].values
        max_dur = int(d.max()) + 1
        rows = [
            {"years": t, "survival_prob": float(np.mean(d > t))}
            for t in range(0, max_dur + 1)
        ]
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _current_phase_info(self, country: str):
        """Return (elapsed_years, current_phase) for *country*."""
        # Try regime series first (more precise for multivariate phases)
        if self._regimes is not None:
            try:
                seq = self._regimes.xs(country, level=0).sort_index()
                seq = seq[seq != "unknown"]
                if not seq.empty:
                    last_year = int(seq.index[-1])
                    current_phase = str(seq.iloc[-1])
                    elapsed = self._current_year - last_year
                    return elapsed, current_phase
            except KeyError:
                pass

        # Fallback: infer from the last turning point
        country_turns = self._turns[self._turns[_AREA] == country].sort_values(_TIME)
        if country_turns.empty:
            return None, None
        last_turn = country_turns.iloc[-1]
        last_turn_year = int(last_turn[_TIME])
        turn_type = str(last_turn["type"])
        current_phase = self._PHASE_FROM_TURN.get(turn_type, "unknown")
        elapsed = self._current_year - last_turn_year
        return elapsed, current_phase
