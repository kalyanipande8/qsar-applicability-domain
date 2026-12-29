"""QSAR with a real applicability domain, scaffold splits, and conformal prediction."""

from .data import load_tox21, featurise, murcko_scaffold, ENDPOINTS, DEFAULT_ENDPOINT
from .splits import random_split, scaffold_split, scaffold_overlap
from .applicability import ApplicabilityDomain, abstention_analysis
from .conformal import calibrate_marginal, calibrate_mondrian, predict_sets, evaluate_sets

__all__ = [
    "load_tox21", "featurise", "murcko_scaffold", "ENDPOINTS", "DEFAULT_ENDPOINT",
    "random_split", "scaffold_split", "scaffold_overlap",
    "ApplicabilityDomain", "abstention_analysis",
    "calibrate_marginal", "calibrate_mondrian", "predict_sets", "evaluate_sets",
]
__version__ = "0.1.0"
