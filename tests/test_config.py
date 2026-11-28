import pytest

from alphawave.config import deep_merge, load_study_config


def test_deep_merge_is_pure():
    base = {"a": {"b": 1, "c": 2}, "d": 3}
    over = {"a": {"b": 10}}
    merged = deep_merge(base, over)
    assert merged == {"a": {"b": 10, "c": 2}, "d": 3}
    assert base == {"a": {"b": 1, "c": 2}, "d": 3}


def test_load_study_config_applies_defaults(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("name: t\nresearch:\n  primary_horizon: 10\n")
    cfg = load_study_config(path)
    assert cfg["research"]["primary_horizon"] == 10
    assert cfg["research"]["horizons"] == [1, 5, 10, 20]
    assert cfg["backtest"]["latency_days"] == 1


@pytest.mark.parametrize("body, message", [
    ("research: {}\n", "name"),
    ("name: t\nresearch:\n  primary_horizon: 3\n", "primary_horizon"),
    ("- 1\n- 2\n", "mapping"),
])
def test_load_study_config_errors(tmp_path, body, message):
    path = tmp_path / "config.yaml"
    path.write_text(body)
    with pytest.raises(ValueError, match=message):
        load_study_config(path)
