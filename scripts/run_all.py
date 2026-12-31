#!/usr/bin/env python3
"""Default entry point for the corrected RR-9 analysis suite.

The publication-era notebook is preserved under ``legacy/`` and is never run
implicitly.  All command-line arguments are forwarded to
``scripts/run_corrected_suite.py``.
"""

from run_corrected_suite import main


if __name__ == "__main__":
    raise SystemExit(main())
