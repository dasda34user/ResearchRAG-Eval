"""Self-contained smoke tests for ResearchRAG evidence guard & numeric verification."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import evidence_guard


def test_identifiers_and_contains_match():
    ids = evidence_guard.identifiers("Compare OpenBMI and EEGdenoiseNet sampling rate at 1,000 Hz")
    assert "OpenBMI" in ids
    assert "EEGdenoiseNet" in ids
    assert evidence_guard.contains("EEG signals sampled via OpenBMI protocol.", "OpenBMI") is True
    assert evidence_guard.contains("Unrelated text without target token.", "OpenBMI") is False


def test_rates_distinguishes_sampling_rate_from_filter_cutoff():
    text = (
        "EEG signals were recorded with a sampling rate of 5,000 Hz and low-pass cutoff at 1,250 Hz. "
        "Later traces were down-sampled to 250 Hz."
    )
    vals = evidence_guard.rates(text)
    assert len(vals) == 1
    assert float(vals[0]) == 5000.0


def test_rates_ignores_negated_statements():
    text = "Signals were not sampled at 362 Hz; they were recorded at 181 Hz."
    vals = evidence_guard.rates(text)
    assert all(float(v) != 362.0 for v in vals)


def test_comparison_detector():
    assert evidence_guard.comparison("对比 Dreyer 与 OpenBMI 的采样率差异") is True
    assert evidence_guard.comparison("OpenBMI 的采样率是多少？") is False


def test_expected_rate_extraction():
    res = evidence_guard.expected("Is the sampling rate 1,000 Hz?")
    assert res is not None and float(res) == 1000.0
    assert evidence_guard.expected("What is the low-pass cutoff frequency 125 Hz?") is None
