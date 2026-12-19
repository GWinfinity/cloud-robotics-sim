"""Pure interpreted arithmetic expressions for the ``ProgramAST``.

Expressions are the only way an AST can depend on a named parameter, which is
what makes shared parameters work: a single ``cab_w`` drives the cabinet body,
the door width and the handle offset at once. The language is a deliberately
small arithmetic whitelist. Source text is parsed with Python's ``ast`` module,
checked against that whitelist and then evaluated by a recursive interpreter.
Nothing in this module calls :func:`eval`, :func:`exec` or :func:`compile`.

Grammar (anything else is rejected when the expression is compiled)::

    expr   := term (('+' | '-') term)*
    term   := factor (('*' | '/') factor)*
    factor := ('+' | '-') factor | atom
    atom   := NUMBER | NAME | func '(' args ')'
    func   := 'min' | 'max' | 'clamp' | 'abs' | 'sin' | 'cos'
    NAME   := a parameter of the enclosing ``ProgramAST``

``NAME`` must start with a letter, so underscore-prefixed identifiers cannot be
written, and a dotted name such as ``a.b`` is rejected when it appears.
Exponentiation, floor division, modulo, comparisons, boolean operators,
strings, subscripts and calls of anything but the six built-ins are not part
of the language. Source length, tree depth, node count and the magnitude of
every intermediate value are bounded by :class:`ExprLimits`.
"""

from __future__ import annotations

import ast as _pyast
import functools
import math
import numbers
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, ClassVar, Literal

from pydantic import GetCoreSchemaHandler
from pydantic_core import CoreSchema, core_schema

from cloud_robotics_sim.world_authoring.errors import WorldAuthoringError

#: Parameter names are ASCII identifiers that start with a letter.
PARAM_NAME_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
PARAM_NAME_MAX_LENGTH = 64

_ALLOWED_CHARS = re.compile(r"^[A-Za-z0-9_+\-*/()., \t\n\r]+$")
_FUNCTION_NAMES = ("min", "max", "clamp", "abs", "sin", "cos")


class ExprError(WorldAuthoringError):
    """Base class for every expression error."""


class ExprSyntaxError(ExprError):
    """The source is unparseable or uses a construct outside the whitelist."""


class ExprLimitError(ExprError):
    """The source exceeds a configured :class:`ExprLimits` bound."""


class ExprEvalError(ExprError):
    """Evaluation failed: division by zero or a non-finite / out-of-range value."""


class UnknownParameterError(ExprError):
    """The expression references a parameter that is not declared."""


class ExprUnitError(ExprError):
    """The physical dimension of the expression does not fit where it is used."""


class Function(StrEnum):
    """Built-in functions of the expression language."""

    MIN = "min"
    MAX = "max"
    CLAMP = "clamp"
    ABS = "abs"
    SIN = "sin"
    COS = "cos"


#: ``(minimum arity, maximum arity or None)`` for every built-in function.
_ARITY: dict[Function, tuple[int, int | None]] = {
    Function.MIN: (2, None),
    Function.MAX: (2, None),
    Function.CLAMP: (3, 3),
    Function.ABS: (1, 1),
    Function.SIN: (1, 1),
    Function.COS: (1, 1),
}

#: Names that cannot be used for parameters because they are built-in functions.
RESERVED_NAMES = frozenset(Function)


@dataclass(frozen=True)
class Dimension:
    """A physical dimension as exponents over length, mass, time and angle.

    Angle is tracked as its own base dimension rather than as a dimensionless
    number, so the checker can tell ``length + angle`` apart while still
    accepting ``length * sin(angle)``.

    Attributes:
        length: Exponent of length (metre).
        mass: Exponent of mass (kilogram).
        time: Exponent of time (second).
        angle: Exponent of angle (radian).
    """

    length: int = 0
    mass: int = 0
    time: int = 0
    angle: int = 0

    def __mul__(self, other: Dimension) -> Dimension:
        """Return the dimension of a product."""
        return Dimension(
            self.length + other.length,
            self.mass + other.mass,
            self.time + other.time,
            self.angle + other.angle,
        )

    def __truediv__(self, other: Dimension) -> Dimension:
        """Return the dimension of a quotient."""
        return Dimension(
            self.length - other.length,
            self.mass - other.mass,
            self.time - other.time,
            self.angle - other.angle,
        )

    def describe(self) -> str:
        """Return a short human-readable name such as ``"m"`` or ``"m^-1 kg s^-2"``."""
        parts = []
        for name, exponent in (
            ("m", self.length),
            ("kg", self.mass),
            ("s", self.time),
            ("rad", self.angle),
        ):
            if exponent == 1:
                parts.append(name)
            elif exponent != 0:
                parts.append(f"{name}^{exponent}")
        return " ".join(parts) if parts else "dimensionless"


DIMENSIONLESS = Dimension()
LENGTH = Dimension(length=1)
ANGLE = Dimension(angle=1)
MASS = Dimension(mass=1)
TIME = Dimension(time=1)


@dataclass(frozen=True)
class ExprLimits:
    """Bounds applied to every expression.

    Attributes:
        max_source_chars: Longest source text accepted for compilation.
        max_depth: Maximum nesting depth of the expression tree.
        max_nodes: Maximum number of expression nodes.
        max_abs_value: Largest absolute value accepted for literals, parameter
            values and every intermediate result.
    """

    max_source_chars: int = 4096
    max_depth: int = 32
    max_nodes: int = 256
    max_abs_value: float = 1e9


DEFAULT_LIMITS = ExprLimits()


@dataclass(frozen=True, slots=True)
class ExprNode:
    """Base class of the compiled expression tree.

    Dispatch on the :attr:`kind` class variable or on the node class; every
    node is immutable and comparable by value.
    """

    kind: ClassVar[str]


@dataclass(frozen=True, slots=True)
class Constant(ExprNode):
    """A finite real constant."""

    kind: ClassVar[str] = "literal"
    value: int | float


@dataclass(frozen=True, slots=True)
class ParamRef(ExprNode):
    """A reference to a named parameter."""

    kind: ClassVar[str] = "param"
    name: str


@dataclass(frozen=True, slots=True)
class Unary(ExprNode):
    """A unary ``+`` or ``-``."""

    kind: ClassVar[str] = "unary"
    op: Literal["neg", "pos"]
    operand: ExprNode


@dataclass(frozen=True, slots=True)
class Binary(ExprNode):
    """A binary ``+``, ``-``, ``*`` or ``/``."""

    kind: ClassVar[str] = "binary"
    op: Literal["add", "sub", "mul", "div"]
    left: ExprNode
    right: ExprNode


@dataclass(frozen=True, slots=True)
class Call(ExprNode):
    """A call of one built-in :class:`Function` with positional arguments."""

    kind: ClassVar[str] = "call"
    func: Function
    args: tuple[ExprNode, ...]


BinaryOp = Literal["add", "sub", "mul", "div"]
_BINOPS: dict[type[_pyast.operator], BinaryOp] = {
    _pyast.Add: "add",
    _pyast.Sub: "sub",
    _pyast.Mult: "mul",
    _pyast.Div: "div",
}
_SYMBOLS: dict[BinaryOp, str] = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
_LEVEL_SUM = 0
_LEVEL_TERM = 1
_LEVEL_UNARY = 2


def _walk(root: ExprNode) -> Iterator[ExprNode]:
    """Yield every node of the tree in pre-order (left before right)."""
    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, Binary):
            stack.append(node.right)
            stack.append(node.left)
        elif isinstance(node, Unary):
            stack.append(node.operand)
        elif isinstance(node, Call):
            stack.extend(reversed(node.args))


@dataclass(frozen=True)
class Expression:
    """A compiled expression.

    Attributes:
        source: Canonical source text of the expression.
        root: Root node of the compiled tree.
        limits: Bounds the expression was compiled with.
    """

    source: str
    root: ExprNode
    limits: ExprLimits = DEFAULT_LIMITS

    def to_source(self) -> str:
        """Return the canonical source text."""
        return self.source

    @property
    def is_constant(self) -> bool:
        """Whether the expression references no parameter."""
        return not any(isinstance(node, ParamRef) for node in _walk(self.root))

    def param_names(self) -> frozenset[str]:
        """Return the names of every parameter the expression references."""
        return frozenset(
            node.name for node in _walk(self.root) if isinstance(node, ParamRef)
        )

    def evaluate(self, params: Mapping[str, float]) -> float:
        """Evaluate the expression for concrete parameter values.

        Args:
            params: Resolved parameter values. Extra entries are ignored.

        Returns:
            The value of the expression. Always finite and within
            ``limits.max_abs_value``.

        Raises:
            UnknownParameterError: A referenced parameter is missing.
            ExprEvalError: A division by zero occurs or an intermediate value
                is non-finite or out of range.
        """
        try:
            return _eval(self.root, params, self.limits)
        except ExprError as exc:
            raise type(exc)(f"{exc} in expression {self.source!r}") from exc

    def infer_dimension(self, unit_dims: Mapping[str, Dimension]) -> Dimension:
        """Return the physical dimension of the expression.

        Args:
            unit_dims: Declared dimension of every parameter by name.

        Raises:
            UnknownParameterError: A referenced parameter is missing.
            ExprUnitError: Operands of incompatible dimensions are combined.
        """
        return self._typed_dimension(self.root, unit_dims)[0]

    def check_dimension(
        self, expected: Dimension, unit_dims: Mapping[str, Dimension]
    ) -> None:
        """Check that the expression fits a field of dimension ``expected``.

        A pure-constant expression fits every dimension because the number is
        interpreted in the unit of the field it is assigned to.

        Raises:
            UnknownParameterError: A referenced parameter is missing.
            ExprUnitError: The dimension does not match ``expected``.
        """
        dim, constant = self._typed_dimension(self.root, unit_dims)
        if not constant and dim != expected:
            raise ExprUnitError(
                f"expression {self.source!r} has dimension '{dim.describe()}' "
                f"but '{expected.describe()}' is required"
            )

    def _typed_dimension(
        self, node: ExprNode, unit_dims: Mapping[str, Dimension]
    ) -> tuple[Dimension, bool]:
        """Return the dimension of ``node`` and whether it is a pure constant."""
        if isinstance(node, Constant):
            return DIMENSIONLESS, True
        if isinstance(node, ParamRef):
            if node.name not in unit_dims:
                raise UnknownParameterError(f"unknown parameter {node.name!r}")
            return unit_dims[node.name], False
        if isinstance(node, Unary):
            return self._typed_dimension(node.operand, unit_dims)
        if isinstance(node, Binary):
            left = self._typed_dimension(node.left, unit_dims)
            right = self._typed_dimension(node.right, unit_dims)
            if node.op == "mul":
                return left[0] * right[0], left[1] and right[1]
            if node.op == "div":
                return left[0] / right[0], left[1] and right[1]
            return _unify(left, right, node), left[1] and right[1]
        if isinstance(node, Call):
            args = [self._typed_dimension(arg, unit_dims) for arg in node.args]
            if node.func in (Function.SIN, Function.COS):
                dim, constant = args[0]
                if dim not in (ANGLE, DIMENSIONLESS):
                    raise ExprUnitError(
                        f"{node.func.value}() needs an angle in radians, got "
                        f"'{dim.describe()}'"
                    )
                return DIMENSIONLESS, constant
            if node.func is Function.ABS:
                return args[0]
            result = args[0]
            for other in args[1:]:
                result = (_unify(result, other, node), result[1] and other[1])
            return result
        raise AssertionError("unreachable")  # pragma: no cover


def _unify(
    left: tuple[Dimension, bool], right: tuple[Dimension, bool], node: ExprNode
) -> Dimension:
    """Return the common dimension of two operands of ``+``, ``-``, ``min`` ... .

    A pure-constant operand is interpreted in the unit of the other operand.
    Two non-constant operands must have the same dimension.
    """
    if left[0] == right[0]:
        return left[0]
    if left[1]:
        return right[0]
    if right[1]:
        return left[0]
    raise ExprUnitError(
        f"cannot combine '{left[0].describe()}' with '{right[0].describe()}'"
    )


def _checked(value: float, limits: ExprLimits, what: str) -> float:
    """Return ``value`` if it is finite and within the magnitude bound."""
    if not math.isfinite(value):
        raise ExprEvalError(f"{what} is not finite")
    if abs(value) > limits.max_abs_value:
        raise ExprEvalError(
            f"{what} exceeds the magnitude limit {limits.max_abs_value}"
        )
    return value


def _checked_value(raw: object, limits: ExprLimits, what: str) -> float:
    """Validate a parameter value supplied by the caller."""
    if isinstance(raw, bool) or not isinstance(raw, numbers.Real):
        raise ExprEvalError(f"{what} is not a real number")
    return _checked(float(raw), limits, what)


def _eval(node: ExprNode, params: Mapping[str, float], limits: ExprLimits) -> float:
    """Evaluate ``node`` recursively (depth is bounded by ``limits``)."""
    if isinstance(node, Constant):
        return _checked(float(node.value), limits, "literal")
    if isinstance(node, ParamRef):
        if node.name not in params:
            raise UnknownParameterError(f"unknown parameter {node.name!r}")
        return _checked_value(params[node.name], limits, f"parameter {node.name!r}")
    if isinstance(node, Unary):
        value = _eval(node.operand, params, limits)
        return -value if node.op == "neg" else value
    if isinstance(node, Binary):
        left = _eval(node.left, params, limits)
        right = _eval(node.right, params, limits)
        if node.op == "add":
            return _checked(left + right, limits, "intermediate sum")
        if node.op == "sub":
            return _checked(left - right, limits, "intermediate difference")
        if node.op == "mul":
            return _checked(left * right, limits, "intermediate product")
        if right == 0.0:
            raise ExprEvalError("division by zero")
        return _checked(left / right, limits, "intermediate quotient")
    if isinstance(node, Call):
        args = [_eval(arg, params, limits) for arg in node.args]
        match node.func:
            case Function.MIN:
                return min(args)
            case Function.MAX:
                return max(args)
            case Function.CLAMP:
                return min(max(args[0], args[1]), args[2])
            case Function.ABS:
                return abs(args[0])
            case Function.SIN:
                return math.sin(args[0])
            case Function.COS:
                return math.cos(args[0])
    raise AssertionError(f"unexpected node {type(node).__name__}")  # pragma: no cover


def _level(node: ExprNode) -> int:
    """Return the precedence level of ``node`` (higher binds tighter)."""
    if isinstance(node, Binary):
        return _LEVEL_TERM if node.op in ("mul", "div") else _LEVEL_SUM
    if isinstance(node, Unary):
        return _LEVEL_UNARY
    return 3


def _is_atom(node: ExprNode) -> bool:
    """Return whether ``node`` is a literal, a parameter or a call."""
    return isinstance(node, (Constant, ParamRef, Call))


def render_expr(node: ExprNode) -> str:
    """Render a compiled expression tree as canonical source text.

    The text is minimal (a tighter-binding operand is never parenthesized) and
    exact: parsing it again yields the same tree, including the order of
    floating-point operations.
    """
    if isinstance(node, Constant):
        return repr(node.value)
    if isinstance(node, ParamRef):
        return node.name
    if isinstance(node, Unary):
        inner = render_expr(node.operand)
        if not _is_atom(node.operand):
            inner = f"({inner})"
        return f"-{inner}" if node.op == "neg" else f"+{inner}"
    if isinstance(node, Binary):
        left = _render_operand(node.left, _level(node), right=False)
        right = _render_operand(node.right, _level(node), right=True)
        return f"{left} {_SYMBOLS[node.op]} {right}"
    if isinstance(node, Call):
        args = ", ".join(render_expr(arg) for arg in node.args)
        return f"{node.func.value}({args})"
    raise AssertionError(f"unexpected node {type(node).__name__}")  # pragma: no cover


def _render_operand(child: ExprNode, parent_level: int, right: bool) -> str:
    """Render a binary operand, parenthesizing whenever the tree could change.

    A tighter-binding child never needs parentheses and a left operand is
    already associated the way Python parses it, so only a looser child or a
    same-level right operand is parenthesized.
    """
    text = render_expr(child)
    if _level(child) < parent_level or (right and _level(child) == parent_level):
        return f"({text})"
    return text


def _build(node: _pyast.expr) -> ExprNode:
    """Build the IR for a node that :func:`_validate_pyast` already accepted."""
    if isinstance(node, _pyast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return Constant(node.value)
        raise AssertionError(f"unexpected literal {node.value!r}")  # pragma: no cover
    if isinstance(node, _pyast.Name):
        return ParamRef(node.id)
    if isinstance(node, _pyast.UnaryOp):
        op: Literal["neg", "pos"] = "neg" if isinstance(node.op, _pyast.USub) else "pos"
        return Unary(op, _build(node.operand))
    if isinstance(node, _pyast.BinOp):
        return Binary(_BINOPS[type(node.op)], _build(node.left), _build(node.right))
    if isinstance(node, _pyast.Call) and isinstance(node.func, _pyast.Name):
        return Call(Function(node.func.id), tuple(_build(arg) for arg in node.args))
    raise AssertionError(f"unexpected node {type(node).__name__}")  # pragma: no cover


def _validate_pyast(tree: _pyast.Expression, limits: ExprLimits) -> None:
    """Check every node against the whitelist and enforce the limits."""
    stack: list[tuple[_pyast.expr, int]] = [(tree.body, 1)]
    count = 0
    while stack:
        node, depth = stack.pop()
        count += 1
        if count > limits.max_nodes:
            raise ExprLimitError(f"expression has more than {limits.max_nodes} nodes")
        if depth > limits.max_depth:
            raise ExprLimitError(
                f"expression nests deeper than {limits.max_depth} levels"
            )
        if isinstance(node, _pyast.Constant):
            value = node.value
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ExprSyntaxError(f"literal {value!r} is not a real number")
            magnitude = abs(value)
            if not math.isfinite(magnitude) or magnitude > limits.max_abs_value:
                raise ExprLimitError(
                    f"literal {value!r} is non-finite or exceeds the magnitude "
                    f"limit {limits.max_abs_value}"
                )
        elif isinstance(node, _pyast.Name):
            name = node.id
            if len(name) > PARAM_NAME_MAX_LENGTH or not PARAM_NAME_PATTERN.match(name):
                raise ExprSyntaxError(
                    f"invalid parameter name {name!r}: parameters must match "
                    f"{PARAM_NAME_PATTERN.pattern} and be at most "
                    f"{PARAM_NAME_MAX_LENGTH} characters"
                )
            if name in RESERVED_NAMES:
                raise ExprSyntaxError(
                    f"{name!r} is a built-in function and cannot name a parameter"
                )
        elif isinstance(node, _pyast.BinOp):
            if type(node.op) not in _BINOPS:
                raise ExprSyntaxError(
                    f"operator {type(node.op).__name__} is not allowed "
                    "(only + - * /)"
                )
            stack.append((node.right, depth + 1))
            stack.append((node.left, depth + 1))
        elif isinstance(node, _pyast.UnaryOp):
            if not isinstance(node.op, (_pyast.UAdd, _pyast.USub)):
                raise ExprSyntaxError(
                    f"operator {type(node.op).__name__} is not allowed "
                    "(only unary + -)"
                )
            stack.append((node.operand, depth + 1))
        elif isinstance(node, _pyast.Call):
            if not isinstance(node.func, _pyast.Name):
                raise ExprSyntaxError(
                    "only the built-in functions "
                    f"{', '.join(_FUNCTION_NAMES)} may be called"
                )
            if node.keywords:  # pragma: no cover - '=' is not an allowed character
                raise ExprSyntaxError("keyword arguments are not allowed")
            try:
                func = Function(node.func.id)
            except ValueError:
                raise ExprSyntaxError(
                    f"unknown function {node.func.id!r}: only "
                    f"{', '.join(_FUNCTION_NAMES)} are available"
                ) from None
            low, high = _ARITY[func]
            if len(node.args) < low or (high is not None and len(node.args) > high):
                raise ExprSyntaxError(
                    f"{func.value}() takes "
                    + (f"{low}" if high == low else f"at least {low}")
                    + " positional arguments"
                )
            for arg in node.args:
                stack.append((arg, depth + 1))
        else:
            raise ExprSyntaxError(
                f"{type(node).__name__} is not allowed in expressions"
            )


def _compile(source: str, limits: ExprLimits) -> Expression:
    """Parse, validate and canonicalize ``source``.

    Callers go through :func:`compile_expr`, which has already checked that
    ``source`` is a string.
    """
    if len(source) > limits.max_source_chars:
        raise ExprLimitError(
            f"expression is longer than {limits.max_source_chars} characters"
        )
    source = " ".join(source.split())
    if not source:
        raise ExprSyntaxError("expression must not be empty")
    if not _ALLOWED_CHARS.match(source):
        raise ExprSyntaxError(
            f"expression {source!r} contains characters outside letters, digits, "
            "underscore, + - * / ( ) , and whitespace"
        )
    try:
        tree = _pyast.parse(source, mode="eval")
    except (SyntaxError, MemoryError, RecursionError, ValueError) as exc:
        raise ExprSyntaxError(f"cannot parse expression {source!r}: {exc}") from exc
    _validate_pyast(tree, limits)
    root = _build(tree.body)
    return Expression(source=render_expr(root), root=root, limits=limits)


def compile_expr(source: str, limits: ExprLimits = DEFAULT_LIMITS) -> Expression:
    """Compile ``source`` into an :class:`Expression` (results are cached).

    Raises:
        ExprSyntaxError: The source is outside the expression language.
        ExprLimitError: The source exceeds a bound of ``limits``.
    """
    if not isinstance(source, str):
        raise ExprSyntaxError("expression source must be a string")
    return _compile_cached(source, limits)


@functools.lru_cache(maxsize=8192)
def _compile_cached(source: str, limits: ExprLimits) -> Expression:
    return _compile(source, limits)


def canonical_source(source: str | int | float) -> str:
    """Return the canonical source text of an expression or number.

    Numbers become constant expressions and whitespace or redundant
    parentheses are removed, so two sources that build the same tree share one
    canonical form.

    Raises:
        ExprSyntaxError: The input is not a string or a real number.
        ExprLimitError: The input is a non-finite number or exceeds a default bound.
    """
    # Booleans are rejected before anything is cached: ``True`` compares equal
    # to ``1.0``, so a cache keyed on the raw value could hand back the number.
    if isinstance(source, bool) or not isinstance(source, (str, int, float)):
        raise ExprSyntaxError("expression must be a string or a real number")
    if isinstance(source, int):
        text = repr(source)
    elif not isinstance(source, str):
        number = float(source)
        # Without this check repr(nan) / repr(inf) parses back as a Name node,
        # turning a non-finite number into a parameter reference named "nan".
        if not math.isfinite(number):
            raise ExprLimitError(f"literal {number!r} is non-finite")
        text = repr(number)
    else:
        text = source
    return compile_expr(text).source


class Expr(str):
    """A validated expression stored as its canonical source text.

    ``Expr`` is a :class:`str` subclass, so it serializes to a plain JSON
    string, compares and hashes like text and can be used as a mapping key.
    Strings and ``int``/``float`` numbers are accepted; numbers become constant
    expressions and strings are normalized to canonical form. Construction
    raises :class:`ExprError` for anything outside the expression language.

    Use :meth:`compile` to evaluate an expression repeatedly without paying the
    parse cost again.
    """

    __slots__ = ()

    def __new__(cls, source: str | int | float) -> Expr:
        return super().__new__(cls, canonical_source(source))

    __repr__ = str.__repr__

    def compile(self) -> Expression:
        """Return the compiled expression (cached)."""
        return compile_expr(str(self))

    def evaluate(self, params: Mapping[str, float]) -> float:
        """Evaluate the expression; see :meth:`Expression.evaluate`."""
        return self.compile().evaluate(params)

    @property
    def is_constant(self) -> bool:
        """Whether the expression references no parameter."""
        return self.compile().is_constant

    def param_names(self) -> frozenset[str]:
        """Return the names of every parameter the expression references."""
        return self.compile().param_names()

    def infer_dimension(self, unit_dims: Mapping[str, Dimension]) -> Dimension:
        """Return the physical dimension; see :meth:`Expression.infer_dimension`."""
        return self.compile().infer_dimension(unit_dims)

    def check_dimension(
        self, expected: Dimension, unit_dims: Mapping[str, Dimension]
    ) -> None:
        """Check the dimension against a field; see :meth:`Expression.check_dimension`."""
        self.compile().check_dimension(expected, unit_dims)

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source_type: Any, handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        """Accept strings and real numbers as expressions in pydantic models."""
        return core_schema.no_info_after_validator_function(
            cls._validate,
            core_schema.union_schema(
                [
                    core_schema.str_schema(),
                    core_schema.int_schema(strict=True),
                    core_schema.float_schema(strict=True, allow_inf_nan=False),
                ],
                mode="left_to_right",
            ),
        )

    @classmethod
    def _validate(cls, value: str | int | float) -> Expr:
        """Normalize a value that the union schema has already type-checked."""
        try:
            return cls(value)
        except ExprError as exc:
            raise ValueError(str(exc)) from exc
