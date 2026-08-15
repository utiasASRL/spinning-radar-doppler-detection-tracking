"""Config loader gate: YAML -> dotted namespace with ${VAR} expansion."""
from radar_det.util.config import load_config


def test_env_expansion(tmp_path, monkeypatch):
    monkeypatch.setenv("RD_TEST_ROOT", "/data/here")
    cfg_file = tmp_path / "c.yaml"
    cfg_file.write_text("data:\n  root: ${RD_TEST_ROOT}\n  keep: ${RD_TEST_UNSET}\n  n: 4\n")
    cfg = load_config(str(cfg_file))
    assert cfg.data.root == "/data/here"
    assert cfg.data.keep == "${RD_TEST_UNSET}"  # unset vars stay literal (loud path errors)
    assert cfg.data.n == 4
