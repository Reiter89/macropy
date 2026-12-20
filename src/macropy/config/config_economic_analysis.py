"""Provider-independent defaults for economic analysis and modelling."""

ANNUAL_ANALYSIS_INDICATORS = [
    "NGDP_RPCH",
    "NGAP_NPGDP",
    "PCPIPCH",
    "LUR",
    "GGXCNL_NGDP",
    "GGXWDG_NGDP",
    "BCA_NGDPD",
]

VAR_DEFAULT_INDICATORS = ["NGDP_RPCH", "PCPIPCH", "LUR"]

CLOCK_INDICATORS = ["NGDP_RPCH", "PCPIPCH"]

REGIME_THRESHOLDS = {
    "growth_threshold": 0.0,
    "inflation_low": 1.0,
    "inflation_high": 4.0,
    "unemployment_rise": 0.5,
}

LEADING_INDICATORS = [
    "NGDP_RPCH",
    "PCPIPCH",
    "LUR",
    "BCA_NGDPD",
    "GGXWDG_NGDP",
    "CB_POLICY_RATE",
    "CREDIT_GAP",
    "DEBT_SERVICE_RATIO",
    "HOUSE_PRICE_REAL",
    "REER",
]

RECESSION_THRESHOLD = 0.5

__all__ = [
    "ANNUAL_ANALYSIS_INDICATORS",
    "VAR_DEFAULT_INDICATORS",
    "CLOCK_INDICATORS",
    "REGIME_THRESHOLDS",
    "LEADING_INDICATORS",
    "RECESSION_THRESHOLD",
]
