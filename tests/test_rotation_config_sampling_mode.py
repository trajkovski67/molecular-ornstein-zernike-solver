import pytest

from moz.config import RotationalSamplingConfig


def test_rotation_sampling_mode_default():
    cfg = RotationalSamplingConfig()
    assert cfg.sampling_mode == "deterministic"


def test_rotation_sampling_mode_invalid_raises():
    with pytest.raises(ValueError, match="sampling_mode"):
        RotationalSamplingConfig(sampling_mode="invalid")
