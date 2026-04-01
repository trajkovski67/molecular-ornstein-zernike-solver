import numpy as np

from moz.wigner_diagnostics import analyze_quaternion_grid_uniformity


def test_analyze_quaternion_grid_uniformity_metrics_finite(capsys):
    # Deterministic small unit-quaternion set (scalar-first)
    q = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    metrics = analyze_quaternion_grid_uniformity(q, print_first=2)
    out = capsys.readouterr().out

    assert "First quaternions" in out
    assert "Nearest-neighbor chordal distance statistics" in out

    for key in [
        "n_orient",
        "norm_dev_max",
        "ortho_err_max",
        "det_dev_max",
        "nn_min",
        "nn_max",
        "nn_mean",
        "nn_std",
        "nn_cv",
    ]:
        assert key in metrics
        assert np.isfinite(metrics[key])

    assert metrics["n_orient"] == 4.0
    assert metrics["norm_dev_max"] <= 1e-15
    assert metrics["nn_min"] > 0.0


def test_analyze_quaternion_grid_uniformity_rejects_shape():
    bad = np.zeros((8, 3), dtype=float)
    try:
        analyze_quaternion_grid_uniformity(bad)
    except ValueError as exc:
        assert "shape (N, 4)" in str(exc)
    else:
        raise AssertionError("Expected ValueError for invalid rotor shape")
