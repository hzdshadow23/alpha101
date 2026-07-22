"""Python implementation and backtest of the 101 Formulaic Alphas
(Kakushadze, 2016, arXiv:1601.00991)."""

from .alphas import ALL_ALPHAS, compute_alpha
from .backtest import run_backtest
from .data import Inputs, load_inputs

__all__ = ["ALL_ALPHAS", "compute_alpha", "run_backtest", "Inputs", "load_inputs"]
