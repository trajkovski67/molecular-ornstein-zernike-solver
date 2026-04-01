import numpy as np

from moz.closures import BallonePastoreGalliGazzillo, create_closure


def test_bpgg_small_s_recovers_hnc_form():
    neg_beta_u = np.array([0.1, -0.3, 0.0, 0.2], dtype=float)
    gamma = np.array([-0.4, 0.2, 0.0, 0.5], dtype=float)

    closure = BallonePastoreGalliGazzillo(neg_beta_u, s=1e-12)
    c_bpgg = closure.apply(gamma)

    g_hnc = np.exp(neg_beta_u + gamma)
    c_hnc = g_hnc - 1.0 - gamma

    np.testing.assert_allclose(c_bpgg, c_hnc, rtol=1e-10, atol=1e-12)


def test_bpgg_bridge_function_matches_definition():
    neg_beta_u = np.zeros(4, dtype=float)
    gamma = np.array([-0.2, 0.0, 0.3, 1.0], dtype=float)

    for s in (0.5, -0.25):
        closure = BallonePastoreGalliGazzillo(neg_beta_u, s=s)
        bridge = closure.bridge_function(gamma)
        expected = np.power(np.maximum(1.0 + s * gamma, np.finfo(float).tiny), 1.0 / s) - gamma - 1.0
        np.testing.assert_allclose(bridge, expected, rtol=1e-12, atol=1e-12)


def test_bpgg_factory_default_s():
    neg_beta_u = np.array([0.2, -0.1], dtype=float)
    gamma = np.array([0.3, -0.2], dtype=float)

    c_default = create_closure("BPGG", neg_beta_u).apply(gamma)
    c_s1 = BallonePastoreGalliGazzillo(neg_beta_u, s=1.0).apply(gamma)

    np.testing.assert_allclose(c_default, c_s1, rtol=1e-12, atol=1e-12)
