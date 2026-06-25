"""Step 1 gate: BevGrid metric<->pixel mapping is invertible and matches pyboreas."""
import numpy as np
import pytest

from radar_det.data.bev import BevGrid


def test_size_and_center():
    g = BevGrid(range_m=80.0, resolution=0.25)
    assert g.size == 640
    assert g.center == 319.5  # (640-1)/2


def test_production_default_grid():
    g = BevGrid()  # lidar extent +/-75.2 m at 1024 px
    assert g.range_m == 75.2 and g.size == 1024
    assert abs(g.resolution - 150.4 / 1024) < 1e-12  # ~0.1469 m/px, exact extent


def test_size_param_keeps_extent_exact():
    g = BevGrid(range_m=75.2, size=1024)
    # resolution is derived so the full pixel extent equals 2*range_m exactly
    assert abs(g.size * g.resolution / 2 - g.range_m) < 1e-9


def test_rejects_both_params():
    with pytest.raises(ValueError):
        BevGrid(range_m=75.2, resolution=0.15, size=1024)


def test_ego_at_centre():
    g = BevGrid(80.0, 0.25)
    col, row = g.metric_to_pixel(0.0, 0.0)
    assert (col, row) == (g.center, g.center)


def test_direction_signs():
    g = BevGrid(80.0, 0.25)
    # +x (forward) -> up (row < centre); +y (left) -> right (col > centre)
    _, row_fwd = g.metric_to_pixel(10.0, 0.0)
    col_left, _ = g.metric_to_pixel(0.0, 10.0)
    assert row_fwd < g.center
    assert col_left > g.center


def test_roundtrip():
    g = BevGrid(80.0, 0.25)
    rng = np.random.default_rng(0)
    x = rng.uniform(-79, 79, 1000)
    y = rng.uniform(-79, 79, 1000)
    col, row = g.metric_to_pixel(x, y)
    x2, y2 = g.pixel_to_metric(col, row)
    assert np.allclose(x, x2, atol=1e-9) and np.allclose(y, y2, atol=1e-9)


@pytest.mark.parametrize("size,res", [(640, 0.25), (641, 0.25), (800, 0.25)])
def test_matches_pyboreas_grid(size, res):
    # Replicate pyboreas radar_polar_to_cartesian's pixel grid and check BevGrid agrees:
    # metric at (row=i, col=j) must equal (-coords[i], coords[j]).
    if size % 2 == 0:
        cart_min_range = (size / 2 - 0.5) * res
    else:
        cart_min_range = (size // 2) * res
    coords = np.linspace(-cart_min_range, cart_min_range, size)
    g = BevGrid(range_m=size * res / 2, resolution=res)
    assert g.size == size
    idx = [0, size // 3, size // 2, size - 1]
    for i in idx:
        for j in idx:
            x, y = g.pixel_to_metric(col=j, row=i)
            assert np.isclose(x, -coords[i], atol=1e-9)
            assert np.isclose(y, coords[j], atol=1e-9)


def test_in_bounds():
    g = BevGrid(80.0, 0.25)
    col, row = g.metric_to_pixel([0.0, 200.0], [0.0, 0.0])
    assert g.in_bounds(col, row).tolist() == [True, False]
