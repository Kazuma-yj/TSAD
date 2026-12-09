"""HiTRAD V4 for multivariate time-series anomaly detection.

MSTFAD reconstructs input windows using a multiscale temporal SSM, a
wavelet-domain SSM, and a frequency-anchored cross-attention decoder.
OrderCompleteHypergraph predicts each variable from lagged histories of
the other variables. Its additive pairwise messages and accepted higher-order
corrections yield separately scored residuals. UnifiedHypergraphDetector
aligns both branches, fuses their evidence, and applies an empirical tail cutoff.

The published backbone uses 100-point windows (36 context, 64 scored points),
width 64, state width 16, temporal scales 1/2/4/8, and three levels of db4.
The relation network uses lags 1/2/4/8/16/32/64 and four candidate interaction
slots per target. The detector returns scores from index 128 onward.
"""
from .decoder import FrequencyAnchoredFusionDecoder
from .freq_ssm import FrequencyDomainEncoder
from .mine import MINECritic, MINEEnsemble
from .ms_ssm import MultiScaleTemporalEncoder, TemporalInputEncoder
from .mstfad import MSTFAD
from .order_complete_hypergraph import OrderCompleteHypergraph, OrderCompleteNetwork
from .ssm import selective_scan_chunked, selective_scan_ref
from .unified_hypergraph_detector import UnifiedHypergraphDetector

__all__ = [
    "FrequencyAnchoredFusionDecoder",
    "FrequencyDomainEncoder",
    "MINECritic",
    "MINEEnsemble",
    "MSTFAD",
    "MultiScaleTemporalEncoder",
    "OrderCompleteHypergraph",
    "OrderCompleteNetwork",
    "TemporalInputEncoder",
    "UnifiedHypergraphDetector",
    "selective_scan_chunked",
    "selective_scan_ref",
]
