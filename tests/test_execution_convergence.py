import numpy as np
import pandas as pd
import pytest

from strategy_evaluation.execution.replay import _max_dd
from strategy_evaluation.execution.sizing import round_buy_shares
from strategy_evaluation.gates.gate3_overfit_alpha import _cscv_pbo_proxy


@pytest.mark.parametrize(
    "code,cash,qty",
    [
        ("600001.SH", 979.99, 0),
        ("600001.SH", 980, 100),
        ("600001.SH", 1960, 200),
        ("688001.SH", 1960, 200),
        ("920001.BJ", 1960, 200),
        ("688001.SH", 1959.99, 0),
    ],
)
def test_cash_boundaries(code, cash, qty):
    assert round_buy_shares(code, cash, 9.8)[0] == qty


def test_first_loss_and_nonfinite_return():
    assert _max_dd(pd.Series([-0.1, 0.0, 0.01])) == pytest.approx(0.1)
    returns = pd.Series([0.001, 0.002] * 25)
    assert _cscv_pbo_proxy(returns) == 0
    returns.iloc[2] = np.inf
    assert _cscv_pbo_proxy(returns) == 1
