"""Predictive-intelligence infrastructure: features, models, walk-forward evaluation, uncertainty.

Engineering readiness only. Every acceptance test in tests/test_learning_*.py
runs on synthetic fixtures with a KNOWN planted signal or a known null. Passing
them proves the machinery finds what is there, rarely claims what is not, never
looks ahead, and states honest uncertainty. It proves nothing about markets.
Market effectiveness comes only from the prospective shadow ledger
(research/prospective/shadow_upstox.py) under its pre-registered claim rule.
"""
