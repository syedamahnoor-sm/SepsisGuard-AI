"""Leakage-safe feature engineering (Phase 3).

Features at hour t may use only observations at or before t (forward-fill within a
patient only; no backward fill, no whole-stay statistics)."""
