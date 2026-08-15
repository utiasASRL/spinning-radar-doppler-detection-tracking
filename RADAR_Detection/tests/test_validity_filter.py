"""Contiguous-NaN validity filter gate: matches the study definition (an invalid azimuth
survives iff its maximal CIRCULAR invalid run has length >= X+1)."""
import numpy as np

from radar_det.util.doppler import circular_run_lengths, filter_validity_runs


def _val(flags):
    """invalid-flag list -> validity vector (1=valid, 0=invalid)."""
    return 1.0 - np.asarray(flags, dtype=np.float32)


def test_circular_run_lengths():
    f = np.array([1, 0, 1, 1, 0, 0, 1, 1], dtype=bool)   # wrap: run {6,7,0} of length 3
    assert list(circular_run_lengths(f)) == [3, 0, 2, 2, 0, 0, 3, 3]
    assert circular_run_lengths(np.zeros(5, bool)).sum() == 0
    assert list(circular_run_lengths(np.ones(4, bool))) == [4, 4, 4, 4]


def test_filter_identity_at_x0():
    v = _val([1, 0, 1, 0, 0])
    assert np.array_equal(filter_validity_runs(v, 0), v)


def test_filter_reverts_short_runs():
    # runs: len 1 (idx 2), len 8 (idx 5..12) in a 20-vector; X=7 keeps only the len-8 run
    flags = np.zeros(20)
    flags[2] = 1
    flags[5:13] = 1
    out = filter_validity_runs(_val(flags), 7)
    assert out[2] == 1.0                       # isolated dropout reverted to valid
    assert np.all(out[5:13] == 0.0)            # len-8 run (>= X+1) survives as invalid
    # X=8 needs length >= 9: everything reverted
    assert np.all(filter_validity_runs(_val(flags), 8) == 1.0)


def test_filter_wraps_circularly():
    flags = np.zeros(12)
    flags[[9, 10, 11, 0, 1, 2, 3, 4]] = 1      # run of 8 across the seam
    out = filter_validity_runs(_val(flags), 7)
    assert np.all(out[[9, 10, 11, 0, 1, 2, 3, 4]] == 0.0)
    assert np.all(out[5:9] == 1.0)
