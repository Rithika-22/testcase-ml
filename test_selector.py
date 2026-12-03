"""Tests for the selection logic. Run with: python -m pytest -q"""

import numpy as np
import pandas as pd
import pytest

from selector import REQUIRED_COLUMNS, SuiteReducer


def make_frame(n=200, fragile_fraction=0.2, seed=1):
    rng = np.random.default_rng(seed)
    times_run = rng.integers(20, 200, n)
    fragile = rng.random(n) < fragile_fraction
    rate = np.where(fragile, rng.uniform(0.1, 0.4, n), 0.0)
    return pd.DataFrame({
        "test_id": [f"TC-{i}" for i in range(n)],
        "duration": rng.uniform(0.5, 30, n).round(2),
        "times_run": times_run,
        "times_failed": (times_run * rate).astype(int),
        "last_result": np.where(rng.random(n) < rate, "fail", "pass"),
        "lines_covered": rng.integers(10, 1500, n),
    })


def test_required_columns_are_stable():
    assert REQUIRED_COLUMNS == ["test_id", "duration", "times_run",
                                "times_failed", "last_result", "lines_covered"]


def test_selects_the_requested_fraction():
    result = SuiteReducer().fit_select(make_frame(200), budget=0.25)
    assert result["suite"]["total_cases"] == 200
    assert result["suite"]["selected_cases"] == 50
    assert result["suite"]["reduction_percent"] == 75.0
    assert len(result["selected"]) == 50


def test_selected_cases_are_ranked_by_probability():
    result = SuiteReducer().fit_select(make_frame(150), budget=0.4)
    probs = [c["failure_probability"] for c in result["selected"]]
    assert probs == sorted(probs, reverse=True)


def test_rejects_a_single_class_suite():
    frame = make_frame(100, fragile_fraction=0.0)   # nothing ever failed
    with pytest.raises(ValueError, match="nothing to learn"):
        SuiteReducer().fit_select(frame)


def test_svm_model_also_works():
    result = SuiteReducer(model="svm").fit_select(make_frame(120), budget=0.5)
    assert result["model"] == "svm"
    assert 0.0 <= result["metrics"]["recall"] <= 1.0


def test_handles_missing_numeric_values():
    frame = make_frame(100)
    frame.loc[0:5, "duration"] = None       # a real CI export has gaps
    result = SuiteReducer().fit_select(frame, budget=0.5)
    assert result["suite"]["selected_cases"] == 50


def test_runtime_saving_is_reported():
    result = SuiteReducer().fit_select(make_frame(200), budget=0.3)
    suite = result["suite"]
    assert suite["selected_runtime_seconds"] < suite["total_runtime_seconds"]
    assert suite["runtime_saved_percent"] > 0
