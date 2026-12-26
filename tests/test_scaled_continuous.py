"""Continuous coordinate normalization, through the public model and solution API."""

import math

import numpy as np
import pytest

import plira as pla


def test_scaled_total_and_output_units():
    m = pla.Model()
    cap = m.parameter("cap")
    x, y = [m.variable(k, ub=5) for k in "xy"]
    m.constraint(2*x + 3*y <= cap)
    m.minimize(-x - y)
    s = m.compile()
    first = s.solve(cap=13)
    assert first[x, y, 2*x + 3*y] == pytest.approx((5, 1, 13))
    with pytest.raises(pla.SolveError) as err:
        s.solve(cap=-1)
    assert err.value.status == pla.INFEASIBLE
    assert s.solve(cap=4)[x, y] == pytest.approx((2, 0))
    assert first[x, y] == pytest.approx((5, 1))


def test_negative_direction_and_weighted_penalty():
    m = pla.Model()
    x = m.variable("x", lb=-1, ub=3)
    y = m.variable("y", ub=2)
    m.constraint(4*x - 6*y >= -6)
    m.minimize(abs(2*x - 3*y + 2), -x)
    assert m.compile().solve()[x, y] == pytest.approx((2, 2))


def test_robust_bounds_use_original_coordinate_signs():
    m = pla.Model()
    x, y = [m.variable(k, ub=5) for k in "xy"]
    m.constraint(2*x - 3*y, lb=-6, ub=4, robust=True)
    m.minimize(-x-y)
    assert m.compile().solve()[x, y] == pytest.approx((2, 2))


def test_runtime_common_factor_sign_and_zero():
    m = pla.Model()
    factor = m.parameter("factor")
    x, y = [m.variable(k, ub=5) for k in "xy"]
    m.constraint(factor*(2*x + 3*y) <= 13)
    m.minimize(-x-y)
    s = m.compile()
    for a, expected in [(1, (5, 1)), (2, (3.25, 0)), (-1, (5, 5)), (0, (5, 5))]:
        assert s.solve(factor=a)[x, y] == pytest.approx(expected)
        assert m.compile(factor=a).solve()[x, y] == pytest.approx(expected)


def test_runtime_robust_common_factor():
    m = pla.Model()
    factor = m.parameter("factor")
    x, y = [m.variable(k, ub=5) for k in "xy"]
    m.constraint(factor*(2*x + 3*y) <= 13, robust=True)
    m.minimize(-x-y)
    s = m.compile()
    for a, expected in [(1, (5, 1)), (2, (3.25, 0)), (-1, (5, 5)), (0, (5, 5))]:
        assert s.solve(factor=a)[x, y] == pytest.approx(expected)


def test_fixed_inputs_certify_proportions_not_runtime_values():
    m = pla.Model()
    a, b, cap = [m.parameter(k) for k in ("a", "b", "cap")]
    x, y = [m.variable(k, ub=5) for k in "xy"]
    m.constraint(a*x + b*y <= cap)
    m.minimize(-x-y)
    with pytest.raises(pla.UnsupportedModel):
        m.compile()
    assert m.compile(a=2, b=3).solve(cap=13)[x, y, a, b] == pytest.approx((5, 1, 2, 3))


def test_runtime_fraction_factor_clears_static_denominators():
    m = pla.Model()
    a = m.parameter("a")
    x, y = [m.variable(k, ub=5) for k in "xy"]
    m.constraint((a/3)*x + (a/2)*y <= 13)
    m.minimize(-x-y)
    s = m.compile()
    assert s.solve(a=6)[x, y] == pytest.approx((5, 1))
    assert s.solve(a=12)[x, y] == pytest.approx((3.25, 0))


@pytest.mark.parametrize("other", [5.0, math.nextafter(6.0, math.inf)])
def test_incompatible_proportions_are_not_rounded_into_agreement(other):
    m = pla.Model()
    x, y = [m.variable(k, ub=5) for k in "xy"]
    m.constraint(2*x + 3*y <= 10, 4*x + other*y <= 20)
    m.minimize(-x-y)
    with pytest.raises(pla.UnsupportedModel):
        m.compile()


def test_weighted_subtotal_and_penalty_rules_are_unchanged():
    m = pla.Model()
    x, y, z, w = [m.variable(k, ub=5) for k in "xyzw"]
    full = 2*x - 3*y + 4*z - 5*w
    m.constraint(full == 2, 4*x - 6*y <= 4, 8*z - 10*w >= -4)
    m.minimize(abs(x-1) + abs(y-2) + abs(z-4) + abs(w-2), -x)
    # (1,2,4,2) is feasible and uniquely minimizes the sum of absolute deviations.
    s = m.compile()
    assert s.solve()[x, y, z, w, full] == pytest.approx((1, 2, 4, 2, 2))
    m.constraint(2*x + 4*z <= 10)  # overlaps both existing proper subtotals
    with pytest.raises(pla.UnsupportedModel):
        m.compile()
    assert s.solve()[x, y, z, w] == pytest.approx((1, 2, 4, 2))


def test_unary_bounds_costs_and_priorities_in_model_units():
    m = pla.Model()
    cap, target = [m.parameter(k) for k in ("cap", "target")]
    x = m.variable("x", lb=-4, ub=5)
    y = m.variable("y", lb=-2, ub=5)
    z = m.variable("z", ub=4, integer=True)
    m.constraint(2*x - 3*y == cap, x >= -1, -y <= 1)
    m.minimize(abs(x-target), pla.relu(1-y), -z)
    s = m.compile()
    first = s.solve(cap=-2, target=2)
    assert first[x, y, z, x+y, abs(x-target)] == pytest.approx((2, 2, 4, 4, 0))
    assert isinstance(first[z], int)
    assert isinstance(first[x], float)
    assert s.solve(cap=1, target=-1)[x, y, z] == pytest.approx((-1, -1, 4))
    assert first[x, y] == pytest.approx((2, 2))


def test_all_zero_tie_survives_unequal_scales():
    m = pla.Model()
    x, y = [m.variable(k, lb=-5, ub=5) for k in "xy"]
    m.minimize(abs(2*x - 3*y), 0)
    assert m.compile().solve()[x, y] == (0.0, 0.0)


def test_scaled_continuous_cost_agrees_with_independent_linear_program():
    optimize = pytest.importorskip("scipy.optimize")
    rng = np.random.default_rng(845)
    for n in (4, 9):
        m = pla.Model()
        x = [m.variable(f"x{i}", lb=-3, ub=5) for i in range(n)]
        targets = [m.parameter(f"t{i}") for i in range(n)]
        scales = np.arange(2, n+2) * rng.choice([-1, 1], n)
        costs = rng.uniform(-1, 1, size=n)
        weights = rng.uniform(0.25, 2, size=n)
        total = sum(int(a)*v for a, v in zip(scales, x, strict=True))
        subtotal = sum(int(a)*v for a, v in zip(scales[:2], x[:2], strict=True))
        m.constraint(total, lb=-4, ub=4)
        m.constraint(2*subtotal, lb=-6, ub=6)
        m.minimize(
            sum(float(c)*v + float(w)*abs(v-t)
                for c, v, w, t in zip(costs, x, weights, targets, strict=True))
            + 1.25*abs(total-1.5)
        )
        solver = m.compile()
        a = np.zeros((2*n+6, 2*n+1))
        a[:n, :n] = np.eye(n)
        a[n:2*n, :n] = -np.eye(n)
        a[:n, n:2*n] = a[n:2*n, n:2*n] = -np.eye(n)
        a[-6, :n] = a[-2, :n] = scales
        a[-5, :n] = a[-1, :n] = -scales
        a[-4, :2] = scales[:2]
        a[-3, :2] = -scales[:2]
        a[-2:, -1] = -1
        for _ in range(15):
            t = rng.uniform(-4, 6, n)
            ref = optimize.linprog(
                np.r_[costs, weights, 1.25],
                A_ub=a, b_ub=np.r_[t, -t, 4, 4, 3, 3, 1.5, -1.5],
                bounds=[(-3, 5)]*n + [(0, None)]*(n+1),
                method="highs",
            )
            assert ref.success, ref.message
            result = np.asarray(solver.solve(**dict(zip(solver.parameters, t, strict=True)))[tuple(x)])
            assert -4-1e-9 <= scales@result <= 4+1e-9
            assert -3-1e-9 <= scales[:2]@result[:2] <= 3+1e-9
            objective = costs@result + weights@abs(result-t) + 1.25*abs(scales@result-1.5)
            assert objective == pytest.approx(ref.fun, abs=2e-8)


def test_scaling_bound_and_cost_numeric_failures_are_recoverable():
    m = pla.Model()
    bound = m.parameter("bound")
    x = m.variable("x", ub=bound)
    y = m.variable("y", ub=1)
    m.constraint(1e-100*x + 2e-100*y <= 3e-100)
    m.minimize(-x-y)
    s = m.compile()
    with pytest.raises(pla.SolveError) as err, np.errstate(under="ignore"):
        s.solve(bound=1e-250)
    assert err.value.status == pla.NUMERICAL
    assert s.solve(bound=1)[x, y] == pytest.approx((1, 1))

    m = pla.Model()
    slope = m.parameter("slope")
    x, y = [m.variable(k, ub=1) for k in "xy"]
    m.constraint(1e200*x + 2e200*y <= 3e200)
    m.minimize(slope*x-y)
    s = m.compile()
    with pytest.raises(pla.SolveError) as err, np.errstate(under="ignore"):
        s.solve(slope=-1e-200)
    assert err.value.status == pla.NUMERICAL
    assert s.solve(slope=-1)[x, y] == pytest.approx((1, 1))
    with pytest.raises(pla.UnsupportedModel), np.errstate(under="ignore"):
        m.compile(slope=-1e-200)


def test_factoring_does_not_hide_numeric_failure_in_original_coefficients():
    m = pla.Model()
    factor = m.parameter("factor")
    x, y = [m.variable(k, ub=5) for k in "xy"]
    m.constraint(factor*(2*x + 3*y) <= 13)
    m.minimize(-x-y)
    s = m.compile()
    with pytest.raises(pla.SolveError) as err, np.errstate(over="ignore"):
        s.solve(factor=1e308)
    assert err.value.status == pla.NUMERICAL
    assert s.solve(factor=1)[x, y] == pytest.approx((5, 1))


def test_negative_runtime_factor_in_robust_row():
    m = pla.Model()
    # Register the static coefficients before the parameter, exercising a
    # common factor on the right of multiplication as well as on the left.
    x = m.variable("x", ub=2)
    y = m.variable("y", ub=3)
    a = m.parameter("a")
    m.constraint(-a*(2*x+3*y) <= 7, robust=True)
    m.minimize(-x-y)
    s = m.compile()
    assert s.solve(a=-1)[x, y] == pytest.approx((2, 1))
    assert s.solve(a=1)[x, y] == pytest.approx((2, 3))
    assert s.solve(a=0)[x, y] == pytest.approx((2, 3))


def test_extreme_symbolic_direction_can_be_rescaled_exactly():
    m = pla.Model()
    a = m.parameter("a")
    x = m.variable("x", ub=1)
    y = m.variable("y", ub=1)
    # The first static magnitude exceeds float64 range, but a common
    # power-of-two rescaling makes both coordinate scales representable.
    m.constraint(((a*2.**600)*2.**500)*x + a*y <= 2.**99)
    m.minimize(-x, y)
    assert m.compile().solve(a=2.**-1000)[x, y] == pytest.approx((0.5, 0))


@pytest.mark.parametrize("multipliers", [
    (math.nextafter(1., 2.),)*2,
    (2.**800,)*3,
])
def test_reject_direction_without_exact_float64_representation(multipliers):
    m = pla.Model()
    a = m.parameter("a")
    x, y = [m.variable(k, ub=1) for k in "xy"]
    b = a
    for multiplier in multipliers:
        b = b * multiplier
    m.constraint(b*x + a*y <= 1)
    m.minimize(-x-y)
    with pytest.raises(pla.UnsupportedModel):
        m.compile()


@pytest.mark.parametrize("first, second", [(2.**-900, 2.**900), (2.**900, 2.**-900)])
def test_unrepresentable_normalized_fixed_row_factor_is_rejected(first, second):
    m = pla.Model()
    x, y = [m.variable(k, ub=1) for k in "xy"]
    m.constraint(first*x + (2*first)*y <= first, second*x + (2*second)*y <= second)
    m.minimize(-x-y)
    with pytest.raises(pla.UnsupportedModel):
        m.compile()


def test_fixed_scaled_bound_overflow():
    m = pla.Model()
    x, y = [m.variable(k, ub=2) for k in "xy"]
    m.constraint(1e308*x + 5e307*y <= 1e308)
    m.minimize(-x)
    with pytest.raises(ValueError), np.errstate(over="ignore"):
        m.compile()


def test_nonzero_scaled_coordinate_must_not_disappear_on_recovery():
    m = pla.Model()
    cap = m.parameter("cap")
    x, y = [m.variable(k, ub=1) for k in "xy"]
    m.constraint(1e300*x + 2e300*y == cap)
    m.minimize(-x)
    s = m.compile()
    with pytest.raises(pla.SolveError) as err, np.errstate(under="ignore"):
        s.solve(cap=math.nextafter(0., 1.))
    assert err.value.status == pla.NUMERICAL
    assert s.solve(cap=1e300)[x, y] == pytest.approx((1, 0))


@pytest.mark.parametrize("options", [{"integer": True}, {"step": 1.0}])
def test_unequal_coefficients_remain_unsupported_on_unit_grids(options):
    m = pla.Model()
    x, y = [m.variable(k, ub=5, **options) for k in "xy"]
    m.constraint(2*x + 3*y <= 13)
    m.minimize(-x-y)
    with pytest.raises(pla.UnsupportedModel):
        m.compile()


def test_different_discrete_steps_with_equal_impact_are_still_supported():
    m = pla.Model()
    x = m.variable("x", ub=5, step=0.5)
    y = m.variable("y", ub=5, step=0.25)
    m.constraint(x + 2*y <= 6)
    m.minimize(-x-y)
    assert m.compile().solve()[x, y] == pytest.approx((5, 0.5))
