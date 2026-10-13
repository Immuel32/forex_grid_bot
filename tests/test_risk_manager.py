import pytest

from risk.risk_manager import (
    calculate_max_daily_loss,
    calculate_max_trade_risk,
    can_open_trade,
)


def test_calculate_max_daily_loss():
    assert calculate_max_daily_loss() == pytest.approx(0.10)


def test_calculate_max_trade_risk():
    assert calculate_max_trade_risk() == pytest.approx(0.05)


def test_allow_trade_within_limits():
    assert can_open_trade(
        daily_loss=0.02,
        estimated_trade_risk=0.03,
    ) is True


def test_reject_trade_when_daily_limit_reached():
    assert can_open_trade(
        daily_loss=0.10,
        estimated_trade_risk=0.02,
    ) is False


def test_reject_trade_when_risk_exceeds_limit():
    assert can_open_trade(
        daily_loss=0.02,
        estimated_trade_risk=0.06,
    ) is False


def test_reject_negative_daily_loss():
    with pytest.raises(ValueError):
        can_open_trade(
            daily_loss=-0.01,
            estimated_trade_risk=0.02,
        )


def test_reject_negative_trade_risk():
    with pytest.raises(ValueError):
        can_open_trade(
            daily_loss=0.02,
            estimated_trade_risk=-0.01,
        )


def test_reject_zero_starting_balance():
    with pytest.raises(ValueError):
        calculate_max_daily_loss(0)


def test_reject_zero_account_balance():
    with pytest.raises(ValueError):
        calculate_max_trade_risk(0)