import math
from decimal import Decimal, ROUND_HALF_EVEN, getcontext, localcontext

import pytest

from config.broker_spec import (
    BrokerSymbolSpec,
    floor_volume_to_step,
    is_volume_above_maximum,
    is_volume_below_minimum,
    is_volume_finite_and_positive,
    is_volume_on_step,
    is_volume_within_bounds,
    validate_volume_finite_and_positive,
)


def make_spec(**overrides):
    """Create an explicit, non-broker-verified test BrokerSymbolSpec.

    Values are supplied by tests and must not be treated as Exness specs.
    """
    data = {
        "symbol": "TESTPAIR",
        "contract_size": Decimal("100000"),
        "volume_min": Decimal("0.01"),
        "volume_max": Decimal("100.00"),
        "volume_step": Decimal("0.01"),
        "base_currency": "AAA",
        "quote_currency": "BBB",
        "profit_currency": "BBB",
    }
    data.update(overrides)
    return BrokerSymbolSpec(**data)


# 1. Valid broker specification.
def test_valid_broker_specification():
    spec = make_spec()

    assert spec.symbol == "TESTPAIR"
    assert spec.contract_size == Decimal("100000")
    assert spec.volume_min == Decimal("0.01")
    assert spec.volume_max == Decimal("100.00")
    assert spec.volume_step == Decimal("0.01")
    assert spec.base_currency == "AAA"
    assert spec.quote_currency == "BBB"
    assert spec.profit_currency == "BBB"


# 2. Invalid zero or negative contract size.
@pytest.mark.parametrize("contract_size", [Decimal("0"), Decimal("-1"), 0, -100000])
def test_invalid_zero_or_negative_contract_size(contract_size):
    with pytest.raises(ValueError, match="contract_size must be greater than zero"):
        make_spec(contract_size=contract_size)


# 3. Invalid minimum/maximum relationships.
def test_invalid_minimum_maximum_relationships():
    with pytest.raises(ValueError, match="volume_min must be less than or equal to volume_max"):
        make_spec(volume_min=Decimal("1.00"), volume_max=Decimal("0.50"))


# 4. Invalid zero or negative volume step.
@pytest.mark.parametrize("volume_step", [Decimal("0"), Decimal("-0.01"), 0, -0.01])
def test_invalid_zero_or_negative_volume_step(volume_step):
    with pytest.raises(ValueError, match="volume_step must be greater than zero"):
        make_spec(volume_step=volume_step)


# 5. Positive finite volume validation.
@pytest.mark.parametrize("volume", [Decimal("0.01"), 0.01, 1, "2.50"])
def test_positive_finite_volume_validation(volume):
    assert is_volume_finite_and_positive(volume) is True
    validated = validate_volume_finite_and_positive(volume)
    assert validated.is_finite()
    assert validated > 0


# 6. Non-finite volume rejection.
@pytest.mark.parametrize(
    "volume",
    [float("nan"), float("inf"), float("-inf"), Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")],
)
def test_non_finite_volume_rejection(volume):
    assert is_volume_finite_and_positive(volume) is False
    with pytest.raises(ValueError, match="volume must be a finite number"):
        validate_volume_finite_and_positive(volume)


# 7. Exact minimum volume.
def test_exact_minimum_volume():
    spec = make_spec(volume_min=Decimal("0.10"), volume_max=Decimal("5.00"), volume_step=Decimal("0.10"))

    assert is_volume_within_bounds(Decimal("0.10"), spec) is True
    assert is_volume_below_minimum(Decimal("0.10"), spec) is False
    assert is_volume_on_step(Decimal("0.10"), spec) is True
    assert floor_volume_to_step(Decimal("0.10"), spec) == Decimal("0.10")


# 8. Exact maximum volume.
def test_exact_maximum_volume():
    spec = make_spec(volume_min=Decimal("0.10"), volume_max=Decimal("5.00"), volume_step=Decimal("0.10"))

    assert is_volume_within_bounds(Decimal("5.00"), spec) is True
    assert is_volume_above_maximum(Decimal("5.00"), spec) is False
    assert is_volume_on_step(Decimal("5.00"), spec) is True
    assert floor_volume_to_step(Decimal("5.00"), spec) == Decimal("5.00")


# 9. Valid volume-step alignment.
@pytest.mark.parametrize("volume", [Decimal("0.01"), Decimal("0.03"), Decimal("1.25")])
def test_valid_volume_step_alignment(volume):
    spec = make_spec(volume_min=Decimal("0.01"), volume_max=Decimal("10.00"), volume_step=Decimal("0.01"))
    assert is_volume_on_step(volume, spec) is True


# 10. Invalid volume-step alignment.
@pytest.mark.parametrize("volume", [Decimal("0.015"), Decimal("0.011"), Decimal("1.234")])
def test_invalid_volume_step_alignment(volume):
    spec = make_spec(volume_min=Decimal("0.01"), volume_max=Decimal("10.00"), volume_step=Decimal("0.01"))
    assert is_volume_on_step(volume, spec) is False


# 11. Flooring a volume between permitted steps.
def test_flooring_volume_between_permitted_steps():
    spec = make_spec(volume_min=Decimal("0.01"), volume_max=Decimal("10.00"), volume_step=Decimal("0.01"))

    assert floor_volume_to_step(Decimal("0.037"), spec) == Decimal("0.03")
    assert floor_volume_to_step(Decimal("1.259"), spec) == Decimal("1.25")


# 12. Flooring never rounds upwards.
@pytest.mark.parametrize(
    "volume,expected",
    [
        (Decimal("0.0199999"), Decimal("0.01")),
        (Decimal("0.01"), Decimal("0.01")),
        (Decimal("0.029"), Decimal("0.02")),
    ],
)
def test_flooring_never_rounds_upwards(volume, expected):
    spec = make_spec(volume_min=Decimal("0.01"), volume_max=Decimal("10.00"), volume_step=Decimal("0.01"))
    floored = floor_volume_to_step(volume, spec)
    assert floored == expected
    assert floored <= volume


# 13. Flooring below minimum is distinguishable from invalid input.
def test_flooring_below_minimum_distinguishable_from_invalid_input():
    spec = make_spec(volume_min=Decimal("0.10"), volume_max=Decimal("10.00"), volume_step=Decimal("0.05"))

    # Valid numeric input that floors to a value below the broker minimum.
    floored = floor_volume_to_step(Decimal("0.07"), spec)
    assert floored == Decimal("0.05")
    assert floored < spec.volume_min
    assert is_volume_below_minimum(floored, spec) is True

    # Invalid inputs must be rejected as invalid volume (not as "below minimum").
    with pytest.raises(ValueError, match="volume must be a finite number"):
        floor_volume_to_step(float("nan"), spec)
    with pytest.raises(ValueError, match="volume must be greater than zero"):
        floor_volume_to_step(Decimal("-0.01"), spec)


# 14. Decimal/float representation consistency.
def test_decimal_float_representation_consistency():
    spec = make_spec(volume_min=Decimal("0.01"), volume_max=Decimal("10.00"), volume_step=Decimal("0.01"))
    # Classic binary float artifact: 0.1 + 0.2 -> 0.30000000000000004
    raw = 0.1 + 0.2

    # Flooring is deterministic and never rounds upward despite float artifacts.
    floored = floor_volume_to_step(raw, spec)
    assert floored == Decimal("0.30")

    # Clean decimal/float representations align consistently.
    assert is_volume_on_step(Decimal("0.30"), spec) is True
    assert is_volume_on_step(0.3, spec) is True
    assert is_volume_within_bounds(Decimal("0.30"), spec) is True
    assert is_volume_within_bounds(0.3, spec) is True

    # Float inputs are converted deterministically (string form) for validation.
    assert validate_volume_finite_and_positive(raw) == Decimal(str(raw))
    assert is_volume_within_bounds(raw, spec) is True


# 15. Decimal global context remains unchanged.
def test_decimal_global_context_remains_unchanged():
    spec = make_spec(volume_min=Decimal("0.01"), volume_max=Decimal("10.00"), volume_step=Decimal("0.01"))
    original_prec = getcontext().prec
    original_rounding = getcontext().rounding

    # Exercise helpers that use local decimal contexts internally.
    assert validate_volume_finite_and_positive(Decimal("0.30")) == Decimal("0.30")
    assert validate_volume_finite_and_positive(0.3) == Decimal("0.3")
    assert is_volume_on_step(Decimal("0.03"), spec) is True
    assert floor_volume_to_step(Decimal("0.037"), spec) == Decimal("0.03")

    assert getcontext().prec == original_prec
    assert getcontext().rounding == original_rounding

    # Behavior should remain deterministic under an altered caller context.
    with localcontext() as ctx:
        ctx.prec = 4
        ctx.rounding = ROUND_HALF_EVEN
        assert is_volume_on_step(Decimal("0.03"), spec) is True
        assert floor_volume_to_step(Decimal("0.037"), spec) == Decimal("0.03")


# 16. Different instruments can have different volume specifications.
def test_different_instruments_can_have_different_volume_specifications():
    spec_a = make_spec(
        symbol="ALPHA",
        contract_size=Decimal("100000"),
        volume_min=Decimal("0.01"),
        volume_max=Decimal("50.00"),
        volume_step=Decimal("0.01"),
        base_currency="EUR",
        quote_currency="USD",
        profit_currency="USD",
    )
    spec_b = make_spec(
        symbol="BETA",
        contract_size=Decimal("10"),
        volume_min=Decimal("1.00"),
        volume_max=Decimal("1000.00"),
        volume_step=Decimal("1.00"),
        base_currency="AAA",
        quote_currency="CCC",
        profit_currency="CCC",
    )

    assert spec_a.symbol != spec_b.symbol
    assert spec_a.contract_size != spec_b.contract_size
    assert spec_a.volume_step != spec_b.volume_step

    assert is_volume_on_step(Decimal("0.05"), spec_a) is True
    assert is_volume_on_step(Decimal("0.05"), spec_b) is False
    assert floor_volume_to_step(Decimal("1.75"), spec_a) == Decimal("1.75")
    assert floor_volume_to_step(Decimal("1.75"), spec_b) == Decimal("1.00")


# Additional strict validation coverage (spec-level) to keep helpers deterministic.
@pytest.mark.parametrize(
    "field,kwargs,match",
    [
        ("symbol", {"symbol": ""}, "symbol must not be empty"),
        ("base_currency", {"base_currency": ""}, "base_currency must not be empty"),
        ("quote_currency", {"quote_currency": ""}, "quote_currency must not be empty"),
        ("profit_currency", {"profit_currency": ""}, "profit_currency must not be empty"),
        ("volume_min", {"volume_min": Decimal("0")}, "volume_min must be greater than zero"),
        ("volume_max", {"volume_max": Decimal("0")}, "volume_max must be greater than zero"),
        ("volume_min", {"volume_min": Decimal("0.015"), "volume_step": Decimal("0.01")}, "volume_min must align with volume_step"),
        ("volume_max", {"volume_max": Decimal("10.005"), "volume_step": Decimal("0.01")}, "volume_max must align with volume_step"),
        ("contract_size", {"contract_size": Decimal("NaN")}, "contract_size must be a finite number"),
    ],
)
def test_broker_spec_strict_validation(field, kwargs, match):
    with pytest.raises(ValueError, match=match):
        make_spec(**kwargs)
