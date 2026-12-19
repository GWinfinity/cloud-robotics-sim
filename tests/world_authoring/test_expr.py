"""Tests for the ProgramAST expression interpreter (world_authoring/expr.py)."""

from __future__ import annotations

import math
import random

import pytest

from cloud_robotics_sim.world_authoring import expr

PARAMS = {"cab_w": 0.6, "gap": 0.01, "theta": 0.5, "ratio": 2.0, "a": 8.0, "b": 4.0}
DIMS = {
    "cab_w": expr.LENGTH,
    "gap": expr.LENGTH,
    "door_h": expr.LENGTH,
    "theta": expr.ANGLE,
    "ratio": expr.DIMENSIONLESS,
}

EVALUATION_CASES = [
    ("cab_w/2", 0.3),
    ("cab_w - 2*gap", 0.58),
    ("min(cab_w, 0.5)", 0.5),
    ("max(cab_w, 0.5)", 0.6),
    ("clamp(cab_w, 0.1, 0.5)", 0.5),
    ("clamp(0.2, 0.3, 0.5)", 0.3),
    ("abs(-cab_w)", 0.6),
    ("sin(theta)", math.sin(0.5)),
    ("cos(theta)", math.cos(0.5)),
    ("-cab_w", -0.6),
    ("+cab_w", 0.6),
    ("a / b", 2.0),
    ("a + b * 2", 16.0),
    ("(a + b) * 2", 24.0),
    ("1 - (2 - 3)", 2.0),
    ("1 - 2 - 3", -4.0),
    ("a / 2 / 3", 8.0 / 6.0),
    ("a / (2 / 3)", 12.0),
    ("min(1, 2, 3)", 1.0),
    ("max(1, 2, 3)", 3.0),
    ("  cab_w   *\n  2 ", 1.2),
    ("2.0", 2.0),
    ("1e-09", 1e-9),
    ("a / -b", -2.0),
]

REJECTED_SOURCES = [
    # arithmetic outside the language
    "a ** 2",
    "9**9**9",
    "a // 2",
    "a % 2",
    "a @ b",
    "~a",
    # escape attempts through attribute access or dynamic execution
    "a.__class__",
    "().__class__.__bases__[0].__subclasses__()",
    "__import__('os')",
    "eval('1')",
    "exec('1')",
    "open('x')",
    "a.system('ls')",
    "_private",
    "a._private",
    # control flow, comparisons and boolean logic
    "a > b",
    "a and b",
    "not a",
    "a if b else c",
    "a is b",
    "a in b",
    "lambda: 1",
    "[x for x in a]",
    "a := 1",
    # syntax that is not a single expression
    "a; b",
    "a, b",
    "a b",
    "*a",
    "(a",
    "a)",
    "",
    "   ",
    "1 # comment",
    "\x00",
    "örnik",
    # literals that are not finite real numbers
    "True",
    "False",
    "None",
    "1j",
    "'s'",
    "[1, 2]",
    "a[0]",
    # calls that are not whitelisted
    "foo(1)",
    "a(1)",
    "min",
    "abs + 1",
    "min(a)",
    "abs(a, b)",
    "min(x=1, y=2)",
    "min(*[1, 2])",
    "a.b(1)",
    "a.__import__('os')",
]

CANONICAL_CASES = [
    ("cab_w/2", "cab_w / 2"),
    ("(cab_w)", "cab_w"),
    ("  a  +  b ", "a + b"),
    ("1 + 2 * 3", "1 + 2 * 3"),
    ("(1 + 2) * 3", "(1 + 2) * 3"),
    ("1 - (2 - 3)", "1 - (2 - 3)"),
    ("1 - 2 - 3", "1 - 2 - 3"),
    ("a / (2 / 3)", "a / (2 / 3)"),
    ("a / 2 / 3", "a / 2 / 3"),
    ("--a", "-(-a)"),
    ("-(a + b)", "-(a + b)"),
    ("cab_w - 2*gap", "cab_w - 2 * gap"),
    ("1e-09", "1e-09"),
    (0.30, "0.3"),
    (2, "2"),
    (2.0, "2.0"),
    ("min( 1 ,2 )", "min(1, 2)"),
    ("+a", "+a"),
    ("a * (b + c)", "a * (b + c)"),
    ("(a + b) * c", "(a + b) * c"),
    ("a * b + c", "a * b + c"),
    ("a * (b * c)", "a * (b * c)"),
    ("a + (b + c)", "a + (b + c)"),
]

DIMENSION_CASES = [
    ("cab_w / 2", "m"),
    ("cab_w + 0.01", "m"),
    ("cab_w * sin(theta)", "m"),
    ("cab_w * ratio", "m"),
    ("cab_w / door_h", "dimensionless"),
    ("cab_w * door_h", "m^2"),
    ("sin(1.0)", "dimensionless"),
    ("sin(ratio)", "dimensionless"),
    ("min(cab_w, door_h)", "m"),
    ("max(cab_w, 0.5)", "m"),
    ("clamp(cab_w, 0.1, 0.5)", "m"),
    ("abs(-cab_w)", "m"),
    ("-cab_w", "m"),
    ("ratio + 1", "dimensionless"),
    ("cab_w + theta", expr.ExprUnitError),
    ("cab_w + ratio", expr.ExprUnitError),
    ("sin(cab_w)", expr.ExprUnitError),
    ("cos(door_h / cab_w * theta)", "dimensionless"),
    ("min(cab_w, theta)", expr.ExprUnitError),
    ("0.01 + cab_w", "m"),
    ("min(0.5, cab_w)", "m"),
    ("nope + 1", expr.UnknownParameterError),
]


@pytest.mark.parametrize(("source", "expected"), EVALUATION_CASES)
def test_evaluates_every_operator_and_function(source, expected):
    """Evaluate each operator and built-in of the language."""
    assert expr.Expr(source).evaluate(PARAMS) == pytest.approx(expected)


@pytest.mark.parametrize("source", REJECTED_SOURCES)
def test_rejects_constructs_outside_the_language(source):
    """Reject escape attempts and every construct outside the whitelist."""
    with pytest.raises(expr.ExprError):
        expr.Expr(source)


@pytest.mark.parametrize(
    ("source", "error", "params"),
    [
        ("a ** 2", expr.ExprSyntaxError, {}),
        ("1e999", expr.ExprLimitError, {}),
        ("1 " * 3000, expr.ExprLimitError, {}),
        ("-" * 32 + "a", expr.ExprLimitError, PARAMS),
        ("min(" + ",".join(["1"] * 300) + ")", expr.ExprLimitError, {}),
        ("1000000000000000000000000000000000000000", expr.ExprLimitError, {}),
        ("1 / (a - a)", expr.ExprEvalError, PARAMS),
        ("a + missing", expr.UnknownParameterError, PARAMS),
        ("a", expr.ExprEvalError, {"a": math.nan}),
        ("a", expr.ExprEvalError, {"a": math.inf}),
        ("a", expr.ExprEvalError, {"a": True}),
        ("a", expr.ExprEvalError, {"a": "1"}),
        ("a", expr.UnknownParameterError, {}),
        ("1e9 * 1e9 * 1e9", expr.ExprEvalError, {}),
        ("min(a, 0) / 0", expr.ExprEvalError, PARAMS),
    ],
)
def test_errors_are_classified(source, error, params):
    """Report syntax, limit and evaluation failures as distinct error types."""
    with pytest.raises(error):
        expr.Expr(source).evaluate(params)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_direct_non_finite_floats_are_rejected_not_read_as_parameter_names(value):
    """Refuse float nan/inf passed straight to Python constructors, not just pydantic."""
    for construct in (expr.Expr, expr.canonical_source):
        with pytest.raises(expr.ExprLimitError, match="non-finite"):
            construct(value)
    # The string 'nan' is a legitimate parameter identifier and stays allowed.
    assert expr.Expr("nan").param_names() == frozenset({"nan"})


def test_limits_sit_on_the_declared_boundary():
    """Accept a tree exactly at the depth limit and reject one level deeper."""
    assert expr.Expr("-" * 31 + "a").evaluate(PARAMS) == pytest.approx(-8.0)
    with pytest.raises(expr.ExprLimitError):
        expr.Expr("-" * 32 + "a")


def test_limits_are_configurable():
    """A custom limit set governs the compile it is passed to."""
    source = "min(" + ",".join(["1"] * 300) + ")"
    with pytest.raises(expr.ExprLimitError):
        expr.compile_expr(source)
    wide = expr.ExprLimits(max_nodes=1000)
    compiled = expr.compile_expr(source, wide)
    assert compiled.limits is wide
    assert compiled.evaluate({}) == 1.0


@pytest.mark.parametrize(("source", "canonical"), CANONICAL_CASES)
def test_canonical_form(source, canonical):
    """Normalize whitespace, numbers and redundant parentheses."""
    assert expr.Expr(source) == canonical


def test_whitespace_variants_share_one_compiled_expression():
    """Sources that build the same tree compare, hash and compile identically."""
    first = expr.Expr(" cab_w/2 ")
    second = expr.Expr("(cab_w)/2")
    assert first == second == "cab_w / 2"
    assert hash(first) == hash(second)
    assert first.compile() is second.compile()
    assert {first: 1}[second] == 1


def test_parentheses_preserve_the_order_of_operations():
    """Keep ``1 - (2 - 3)`` apart from ``1 - 2 - 3`` after rendering."""
    assert expr.Expr("1 - (2 - 3)").evaluate({}) == 2.0
    assert expr.Expr("1 - 2 - 3").evaluate({}) == -4.0
    assert expr.Expr("a / (b / 2)").evaluate(PARAMS) == 4.0
    assert expr.Expr("a / b / 2").evaluate(PARAMS) == 1.0


def _random_tree(rng: random.Random, depth: int) -> expr.ExprNode:
    if depth == 0 or rng.random() < 0.3:
        if rng.random() < 0.6:
            return expr.ParamRef(rng.choice(sorted(DIMS)))
        return expr.Constant(rng.choice([0, 1, 2, 3, 7, 0.5, 0.25, 1.5]))
    roll = rng.random()
    if roll < 0.15:
        op: str = rng.choice(["neg", "pos"])
        return expr.Unary(op, _random_tree(rng, depth - 1))  # type: ignore[arg-type]
    if roll < 0.6:
        binary_op: str = rng.choice(["add", "sub", "mul", "div"])
        return expr.Binary(  # type: ignore[arg-type]
            binary_op, _random_tree(rng, depth - 1), _random_tree(rng, depth - 1)
        )
    func = rng.choice(list(expr.Function))
    if func in (expr.Function.MIN, expr.Function.MAX):
        arity = rng.randint(2, 4)
    else:
        arity = 3 if func is expr.Function.CLAMP else 1
    return expr.Call(func, tuple(_random_tree(rng, depth - 1) for _ in range(arity)))


def test_rendering_round_trips_random_trees():
    """Rendering a tree and parsing the text again gives the same tree."""
    rng = random.Random(20261219)
    for _ in range(400):
        tree = _random_tree(rng, 4)
        rendered = expr.render_expr(tree)
        compiled = expr.compile_expr(rendered)
        assert compiled.root == tree
        assert compiled.source == rendered


def test_canonical_source_is_a_fixed_point():
    """Canonicalizing twice changes nothing."""
    rng = random.Random(7)
    for _ in range(100):
        tree = _random_tree(rng, 3)
        once = expr.compile_expr(expr.render_expr(tree)).source
        assert expr.compile_expr(once).source == once


@pytest.mark.parametrize(("source", "expected"), DIMENSION_CASES)
def test_infers_physical_dimension(source, expected):
    """Infer the dimension of an expression, or reject a unit mismatch."""
    expression = expr.Expr(source)
    if isinstance(expected, type):
        with pytest.raises(expected):
            expression.infer_dimension(DIMS)
    else:
        assert expression.infer_dimension(DIMS).describe() == expected


def test_a_constant_fits_every_unit_but_a_parameter_must_match():
    """Interpret a bare number in the unit of its field; check parameters."""
    expr.Expr("0.3").check_dimension(expr.LENGTH, DIMS)
    expr.Expr("2 * 3 - 1").check_dimension(expr.ANGLE, DIMS)
    expr.Expr("cab_w + 0.01").check_dimension(expr.LENGTH, DIMS)
    expr.Expr("cab_w").check_dimension(expr.LENGTH, DIMS)
    with pytest.raises(expr.ExprUnitError):
        expr.Expr("cab_w").check_dimension(expr.ANGLE, DIMS)
    with pytest.raises(expr.ExprUnitError):
        expr.Expr("cab_w * door_h").check_dimension(expr.LENGTH, DIMS)
    with pytest.raises(expr.ExprUnitError):
        expr.Expr("theta").check_dimension(expr.DIMENSIONLESS, DIMS)


def test_reports_parameter_references():
    """List the parameters an expression depends on."""
    expression = expr.Expr("cab_w - 2 * gap")
    assert expression.param_names() == frozenset({"cab_w", "gap"})
    assert not expression.is_constant
    assert expr.Expr("2 * 3").is_constant
    assert expr.Expr("2 * 3").param_names() == frozenset()
    nested = expr.Expr("-min(sin(a), abs(b))")
    assert nested.param_names() == frozenset({"a", "b"})
    assert not nested.is_constant
    assert expr.Expr("sin(1)").is_constant
    assert expr.Expr("sin(1)").param_names() == frozenset()


def test_compiled_expressions_expose_their_canonical_source():
    """Return the same canonical text from the compiled expression."""
    compiled = expr.compile_expr(" (cab_w) /2 ")
    assert compiled.to_source() == compiled.source == "cab_w / 2"


def test_numbers_become_constant_expressions():
    """Accept real numbers as constant expressions and reject anything else."""
    assert expr.Expr(2) == "2"
    assert expr.Expr(2.0) == "2.0"
    assert expr.Expr(0.1) == "0.1"
    assert expr.Expr(1e-9) == "1e-09"
    with pytest.raises(expr.ExprLimitError):
        expr.Expr(10**20)
    with pytest.raises(expr.ExprSyntaxError):
        expr.Expr(True)
    with pytest.raises(expr.ExprSyntaxError):
        expr.Expr("   ")


def test_a_bool_is_rejected_even_after_an_equal_number_was_compiled():
    """Keep ``True`` and ``False`` apart from ``1.0`` and ``0.0`` in the cache.

    They compare equal and share a hash, so a cache keyed on the raw value
    would hand back the number and skip the boolean check.
    """
    assert expr.Expr(1.0) == "1.0"
    assert expr.Expr(0.0) == "0.0"
    assert expr.Expr(1) == "1"
    for flag in (True, False):
        with pytest.raises(expr.ExprSyntaxError):
            expr.Expr(flag)
    assert expr.Expr(1.0) == "1.0"
    assert expr.Expr(0.0) == "0.0"
    with pytest.raises(expr.ExprSyntaxError):
        expr.compile_expr(1.0)


def test_error_messages_name_the_expression_and_the_parameter():
    """Carry the source text and the offending name in error messages."""
    with pytest.raises(expr.UnknownParameterError, match="missing.*'a \\+ missing'"):
        expr.Expr("a + missing").evaluate(PARAMS)
    with pytest.raises(expr.ExprEvalError, match="division by zero.*'1 / \\(a - a\\)'"):
        expr.Expr("1 / (a - a)").evaluate(PARAMS)
    with pytest.raises(expr.ExprSyntaxError, match="Pow is not allowed"):
        expr.Expr("a ** 2")


def test_dimensions_describe_their_units():
    """Name derived dimensions after their base units."""
    assert expr.DIMENSIONLESS.describe() == "dimensionless"
    assert expr.LENGTH.describe() == "m"
    assert expr.ANGLE.describe() == "rad"
    assert expr.LENGTH / expr.LENGTH == expr.DIMENSIONLESS
    assert (expr.LENGTH * expr.LENGTH).describe() == "m^2"
    force = expr.MASS / (expr.LENGTH * expr.TIME * expr.TIME)
    assert force.describe() == "m^-1 kg s^-2"
