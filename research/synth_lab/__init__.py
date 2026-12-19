"""Permanent synthetic market laboratory. Everything here is SYNTHETIC: engineering evidence, never market evidence.

Two levels:
  streams.py / adaptation.py  candidate cohorts with planted, changing relationships, fed to the real adaptive
                              ranker in date order with delayed feedback (fast: thousands of sessions, many seeds).
  market.py / pipeline.py     synthetic price panels fed to the REAL scanner, desk, paper book and settlement,
                              with fault injection (slow: tens of sessions per scenario).
Results are written under the synthetic section of the intelligence scorecard and nowhere else.
"""
EVIDENCE_CLASS = "SYNTHETIC LABORATORY · NOT MARKET EVIDENCE"
