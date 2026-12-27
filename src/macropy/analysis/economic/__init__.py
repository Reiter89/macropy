"""Analysis subpackage — interpret and label the canonical panel.

Public API
----------
- ``SummaryReport``        — KPI table: latest values, ranks, changes across countries
- ``RegimeDetector``       — rule-based regime labeller (expansion/recession)
- ``MarkovRegimeDetector`` — Markov-switching AR probabilistic regime detector
- ``ComparativeAnalysis``  — gap analysis, rankings, σ-convergence, β-convergence
- ``CycleDating``          — Harding-Pagan turning-point detection
- ``CommonCycleModel``     — forward-looking common business-cycle factor model
- ``RecessionProbability`` — logit/probit recession probability model
- ``GrowthAtRisk``         — quantile regression growth-at-risk fan chart
- ``DebtDynamics``         — debt sustainability analysis and stress testing
- ``EconomicClock``        — 2D growth-inflation quadrant classifier
- ``PhaseForecast``        — translate forecast panels into phase labels
- ``PhaseTransitionMatrix`` — empirical Markov chain on phase sequences
- ``PhaseDuration``         — survival analysis on phase run lengths
- ``CompositeLeadingIndicator`` — weighted composite recession-risk score
"""

from macropy.analysis.economic.comparative import ComparativeAnalysis
from macropy.analysis.economic.cycle_dating import CommonCycleModel, CycleDating
from macropy.analysis.economic.economic_clock import EconomicClock
from macropy.analysis.economic.leading_indicator import CompositeLeadingIndicator
from macropy.analysis.economic.market_hypothesis import (
    HypothesisEvaluation,
    evaluate_allocation_hypotheses,
)
from macropy.analysis.economic.markov import MarkovRegimeDetector
from macropy.analysis.economic.outlook import EconomicOutlook
from macropy.analysis.economic.phase_forecast import PhaseForecast
from macropy.analysis.economic.phase_transition import (
    PhaseDuration,
    PhaseTransitionMatrix,
)
from macropy.analysis.economic.regime import (
    EXPANSION,
    RECESSION,
    RECOVERY,
    SLOWDOWN,
    UNKNOWN,
    RegimeDetector,
)
from macropy.analysis.economic.summary import SummaryReport
from macropy.analysis.economic.vulnerability import (
    DebtDynamics,
    GrowthAtRisk,
    RecessionProbability,
)

__all__ = [
    "SummaryReport",
    "RegimeDetector",
    "MarkovRegimeDetector",
    "ComparativeAnalysis",
    "CycleDating",
    "CommonCycleModel",
    "RecessionProbability",
    "GrowthAtRisk",
    "DebtDynamics",
    "EconomicClock",
    "PhaseForecast",
    "PhaseTransitionMatrix",
    "PhaseDuration",
    "CompositeLeadingIndicator",
    "EconomicOutlook",
    "HypothesisEvaluation",
    "evaluate_allocation_hypotheses",
    "EXPANSION",
    "SLOWDOWN",
    "RECESSION",
    "RECOVERY",
    "UNKNOWN",
]
