"""Offline checks for the shared numeric results and paired bootstrap."""

from pathlib import Path

import pytest

from experiments.summarize_v16_cache import bootstrap, replay


def test_paired_bootstrap_pools_bytes_and_keeps_contexts_paired():
    rows = {
        "full": [(1, 4, 1), (5, 9, 4)],
        "C": [(2, 6, 1), (4, 12, 4)],
    }
    stats = bootstrap(rows, "full", ["full"], B=500)
    assert stats["full"]["gain"]["estimate"] == pytest.approx(7 / 5)
    # Gain increases by exactly one bit per byte on every resampled pair.
    assert stats["C"]["gain_minus_full"] == {"estimate": 1.0, "lo": 1.0, "hi": 1.0}


def test_public_observations_reproduce_reference_results():
    cache, tail, probes = replay(Path(__file__).resolve().parents[1] / "docs" / "results")
    assert (len(cache), len(tail), len(probes)) == (10, 4, 17)
    assert cache["C"]["gain"]["estimate"] == pytest.approx(0.224611, abs=1e-6)
    assert cache["C"]["positive_pairs"] == 24
    assert cache["full"]["gain"]["estimate"] == pytest.approx(0.221930, abs=1e-6)
    assert tail["C"] == pytest.approx(0.00017224, abs=1e-8)
    assert probes["L3_loc"]["gain"]["estimate"] == pytest.approx(0.01895, abs=1e-5)
    assert probes["L5_sem"]["gain"]["estimate"] == pytest.approx(0.00505, abs=1e-5)
