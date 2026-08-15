"""route_split gate: whole-route splits by sequence id, with typo protection."""
import pytest

from radar_det.data.dataset import route_split


class _Fake:
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i]


def test_route_split_partitions_by_clip():
    ds = _Fake([(0, "a0"), (0, "a1"), (1, "b0"), (2, "c0"), (2, "c1"), (3, "d0")])
    train, val, test = route_split(ds, ["s0", "s1", "s2", "s3"],
                                   val_seqs=["s1"], test_seqs=["s3"])
    assert [ds.samples[i] for i in train.indices] == [(0, "a0"), (0, "a1"), (2, "c0"), (2, "c1")]
    assert [ds.samples[i] for i in val.indices] == [(1, "b0")]
    assert [ds.samples[i] for i in test.indices] == [(3, "d0")]
    assert len(train) + len(val) + len(test) == len(ds)


def test_route_split_rejects_unknown_seq():
    ds = _Fake([(0, "a0")])
    with pytest.raises(ValueError, match="unknown"):
        route_split(ds, ["s0"], val_seqs=["typo"], test_seqs=[])
