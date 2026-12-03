"""Core spectral-smile estimation and identifiability pipeline."""

from .model import BLSPIC
from .identifiability import (
    audit_identifiability,
    crlb_p2p_floor_nm,
    estimate_snr_details,
    systematic_floor_nm,
)

__all__ = [
    "BLSPIC",
    "audit_identifiability",
    "crlb_p2p_floor_nm",
    "estimate_snr_details",
    "systematic_floor_nm",
]
