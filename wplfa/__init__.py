"""WPLFA thesis pipeline: LIDC-IDRI preprocessing, LNG-SWR-ResUNet18 training,
adversarial evaluation, spectral analysis, trade-off analysis and statistics.

This package deliberately imports nothing heavy at import time, so that every
stage can import only what it needs.
"""
__version__ = "1.0.0"
