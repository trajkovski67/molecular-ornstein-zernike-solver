import numpy as np

from moz.closures import create_closure


def test_new_closures_preserve_shape():
    neg_beta_u = np.array([0.1, -0.2, 0.0], dtype=float)
    gamma = np.array([0.2, -0.1, 0.05], dtype=float)
    r = np.array([0.2, 0.5, 1.0], dtype=float)
    u_lr = np.array([0.0, 0.01, -0.02], dtype=float)
    mayer_f = np.array([0.1, -0.2, 0.3], dtype=float)

    cases = [
        ("MS", {}),
        ("KHANPOUR", {"alpha": 0.7}),
        ("ERY", {"r": r, "alpha": 0.5, "a": 0.2}),
        ("HMSA", {"r": r, "alpha": 0.4, "u_lr": u_lr}),
        ("SMSA", {"u_lr": u_lr}),
        ("VM", {"u_lr": u_lr}),
        ("BB", {"u_lr": u_lr, "f": 0.1}),
        ("CJ", {"u_lr": u_lr, "alpha": 0.2}),
        ("CG", {"u_lr": u_lr, "alpha": 0.2}),
        ("DH", {"u_lr": u_lr}),
        ("LEE", {"mayer_f": mayer_f, "zeta": 0.5, "phi": 0.8, "alpha": 0.7, "rho": 0.1}),
        ("MVERLET", {"alpha": 0.8}),
        ("VERLET", {"A": 1.0, "B": 1.6}),
        ("MHNC", {"eta": 0.2, "sigma": 1.0}),
        ("BPGG", {"s": 0.5}),
    ]

    for name, kwargs in cases:
        c = create_closure(name, neg_beta_u, **kwargs).apply(gamma)
        assert c.shape == gamma.shape
        assert np.all(np.isfinite(c))


def test_modified_verlet_small_gamma_matches_quadratic_limit():
    neg_beta_u = np.zeros(5, dtype=float)
    gamma = 1e-8 * np.array([-2.0, -1.0, 0.0, 1.0, 2.0])

    closure = create_closure("MVERLET", neg_beta_u, alpha=0.7)
    c = closure.apply(gamma)
    expected = np.exp(gamma - 0.5 * gamma * gamma) - 1.0 - gamma

    np.testing.assert_allclose(c, expected, rtol=1e-8, atol=1e-14)
