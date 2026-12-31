"""RR-9 retinal transcriptomics analysis package.

The corrected workflow lives in :mod:`src.corrected_analysis`.  Modules that
mirror the publication-era workflow remain importable individually for audit
purposes, but are deliberately not imported here because several require
optional legacy dependencies and contain methods that must not be used for new
validation claims.
"""

__version__ = "3.0.0"
__author__ = "RR-9 retinal analysis contributors"
