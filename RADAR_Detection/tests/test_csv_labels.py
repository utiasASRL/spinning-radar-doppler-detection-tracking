"""Transfer-CSV label gate: CsvRadarLabeler reads lidar_gt.transfer's `<seq>_radar.csv`
(boreas-sign yaw negated to standard CCW; in-span empty frames are labelled negatives)."""
import numpy as np
import pytest

from radar_det.data.labels import CsvRadarLabeler, TRANSFER_CSV_HEADER

_HDR = ",".join(TRANSFER_CSV_HEADER)


def _write(path, lines):
    path.write_text("\n".join([_HDR] + lines) + "\n")


def test_transfer_csv_read(tmp_path):
    csv = tmp_path / "labels.csv"
    _write(csv, [
        "1000,7,10.0,5.0,1.5,4.6,2.0,1.7,0.3,0.91,3.0,-1.0",
        "1000,12,-15.0,8.0,1.4,5.0,2.2,1.7,-2.8,0.42,0.0,0.5",
        "3000,7,11.0,5.5,1.5,4.6,2.0,1.7,0.35,0.9,3.1,-1.1",
    ])
    lab = CsvRadarLabeler(csv)

    boxes, ignore = lab.boxes_for_radar("1000")
    assert len(boxes) == 2 and not ignore.any()
    assert np.allclose(boxes.boxes[:, :6], [[10, 5, 1.5, 4.6, 2.0, 1.7],
                                            [-15, 8, 1.4, 5.0, 2.2, 1.7]])
    assert np.allclose(boxes.yaws, [-0.3, 2.8])          # negated: boreas sign -> CCW
    assert np.allclose(boxes.scores, [0.91, 0.42])
    assert list(boxes.track_ids) == [7, 12]
    assert np.allclose(boxes.velocities, [[3.0, -1.0], [0.0, 0.5]])


def test_transfer_csv_frame_span(tmp_path):
    csv = tmp_path / "labels.csv"
    _write(csv, [
        "1000,1,1.0,0.0,0.0,4.0,2.0,1.5,0.0,0.9,0.0,0.0",
        "3000,1,2.0,0.0,0.0,4.0,2.0,1.5,0.0,0.9,0.0,0.0",
    ])
    lab = CsvRadarLabeler(csv)
    assert lab.has_gt_for("2000")                        # in-span gap = labelled empty
    empty, empty_ignore = lab.boxes_for_radar("2000")
    assert len(empty) == 0 and len(empty_ignore) == 0
    assert not lab.has_gt_for("500") and not lab.has_gt_for("4000")   # outside clip span


def test_transfer_csv_rejects_wrong_header(tmp_path):
    csv = tmp_path / "labels.csv"
    csv.write_text("frame,track_id,x,y,z,l,w,h,yaw,cls,score,vx,vy\n")  # legacy 13-col
    with pytest.raises(ValueError, match="unexpected header"):
        CsvRadarLabeler(csv)
