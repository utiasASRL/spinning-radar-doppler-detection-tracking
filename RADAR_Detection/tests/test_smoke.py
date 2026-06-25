"""Step 0 gate: package imports and the reused lidar_gt deps are on the path."""


def test_radar_det_imports():
    import radar_det
    assert radar_det.__version__ == "0.1.0"


def test_reused_deps_available():
    # radar_det reuses lidar_gt for box math; pyboreas for raw IO. Both must import.
    from lidar_gt.boxes import Boxes
    from lidar_gt.util.transforms import transform_points
    import pyboreas  # noqa: F401

    assert Boxes is not None and transform_points is not None
