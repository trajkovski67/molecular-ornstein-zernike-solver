from moz.config import SolverConfig
from moz.strategies import NewtonGammaStrategy, NewtonStrategy


def test_solver_config_preconditioner_default():
    config = SolverConfig()
    assert config.use_preconditioner is False


def test_newton_strategy_preconditioner_flag():
    strategy = NewtonStrategy(use_preconditioner=True)
    assert strategy.use_preconditioner is True


def test_newton_gamma_preconditioner_flag():
    strategy = NewtonGammaStrategy(use_preconditioner=True)
    assert strategy.use_preconditioner is True
