"""Pinned Python 3.13 AST grammar, builtin tables, parser, and round-trip emitter.

Provenance: adapted from `kenosis/python313.py` at `kenosis@a7738d6` (MIT License).

The description-length score of a `seed42-program/2` submission depends on the
CPython 3.13 builtin vocabulary, built-in value attributes, and AST node fields.
Pinning those tables here — rather than inspecting the running interpreter —
ensures identical ASTs and identical bit counts across Python 3.10 through 3.14+.

Stdlib-only (Python 3.10+).
"""

from __future__ import annotations

import ast
import sys
from collections.abc import Iterator, Mapping
from typing import Any

GRADING_VERSION: tuple[int, int] = (3, 13)

BUILTIN_NAMES: tuple[str, ...] = tuple(
    """
    ArithmeticError AssertionError AttributeError BaseException BaseExceptionGroup BlockingIOError
    BrokenPipeError BufferError BytesWarning ChildProcessError ConnectionAbortedError
    ConnectionError ConnectionRefusedError ConnectionResetError DeprecationWarning EOFError Ellipsis
    EncodingWarning EnvironmentError Exception ExceptionGroup False FileExistsError
    FileNotFoundError FloatingPointError FutureWarning GeneratorExit IOError ImportError
    ImportWarning IndentationError IndexError InterruptedError IsADirectoryError KeyError
    KeyboardInterrupt LookupError MemoryError ModuleNotFoundError NameError None NotADirectoryError
    NotImplemented NotImplementedError OSError OverflowError PendingDeprecationWarning
    PermissionError ProcessLookupError PythonFinalizationError RecursionError ReferenceError
    ResourceWarning RuntimeError RuntimeWarning StopAsyncIteration StopIteration SyntaxError
    SyntaxWarning SystemError SystemExit TabError TimeoutError True TypeError UnboundLocalError
    UnicodeDecodeError UnicodeEncodeError UnicodeError UnicodeTranslateError UnicodeWarning
    UserWarning ValueError Warning ZeroDivisionError _IncompleteInputError __build_class__ __debug__
    __doc__ __import__ __loader__ __name__ __package__ __spec__ abs aiter all anext any ascii bin
    bool breakpoint bytearray bytes callable chr classmethod compile complex copyright credits
    delattr dict dir divmod enumerate eval exec exit filter float format frozenset getattr globals
    hasattr hash help hex id input int isinstance issubclass iter len license list locals map max
    memoryview min next object oct open ord pow print property quit range repr reversed round set
    setattr slice sorted staticmethod str sum super tuple type vars zip
    """.split()
)

# Attributes of built-in numbers, strings, containers, generators, properties, and regex objects.
VALUE_ATTRIBUTES: frozenset[str] = frozenset(
    """
    add append appendleft as_integer_ratio bit_count bit_length capitalize casefold center clear
    close conjugate copy count decode default_factory deleter denominator difference
    difference_update discard elements encode end endswith expand expandtabs extend extendleft fdel
    fget find findall finditer format format_map from_bytes fromhex fromkeys fset fullmatch get
    getter group groupdict groups hex imag index indices insert intersection intersection_update
    is_integer isalnum isalpha isascii isdecimal isdigit isdisjoint isidentifier islower isnumeric
    isprintable isspace issubset issuperset istitle isupper items join keys ljust lower lstrip
    maketrans mapping match maxlen most_common move_to_end numerator partition pop popitem popleft
    real remove removeprefix removesuffix replace reverse rfind rindex rjust rotate rpartition
    rsplit rstrip scanner search send setdefault setter sort span split splitlines start startswith
    step stop strip sub subn subtract swapcase symmetric_difference symmetric_difference_update
    throw title to_bytes total translate union update upper values zfill
    """.split()
)


def _node_table(text: str) -> dict[str, tuple[str, ...]]:
    return {
        kind: tuple(fields)
        for kind, *fields in (line.split() for line in text.splitlines() if line.strip())
    }


# Every kind of Python 3.13 syntax node with its ordered fields, including abstract/retired kinds.
NODE_FIELDS: Mapping[str, tuple[str, ...]] = _node_table(
    """
AnnAssign target annotation value simple
Assert test msg
Assign targets value type_comment
AsyncFor target iter body orelse type_comment
AsyncFunctionDef name args body decorator_list returns type_comment type_params
AsyncWith items body type_comment
Attribute value attr ctx
AugAssign target op value
Await value
BinOp left op right
BoolOp op values
Bytes s
Call func args keywords
ClassDef name bases keywords body decorator_list type_params
Compare left ops comparators
Constant value kind
Delete targets
Dict keys values
DictComp key value generators
ExceptHandler type name body
Expr value
Expression body
For target iter body orelse type_comment
FormattedValue value conversion format_spec
FunctionDef name args body decorator_list returns type_comment type_params
FunctionType argtypes returns
GeneratorExp elt generators
Global names
If test body orelse
IfExp test body orelse
Import names
ImportFrom module names level
Interactive body
JoinedStr values
Lambda args body
List elts ctx
ListComp elt generators
Match subject cases
MatchAs pattern name
MatchClass cls patterns kwd_attrs kwd_patterns
MatchMapping keys patterns rest
MatchOr patterns
MatchSequence patterns
MatchSingleton value
MatchStar name
MatchValue value
Module body type_ignores
Name id ctx
NameConstant value kind
NamedExpr target value
Nonlocal names
Num n
ParamSpec name default_value
Raise exc cause
Return value
Set elts
SetComp elt generators
Slice lower upper step
Starred value ctx
Str s
Subscript value slice ctx
Try body handlers orelse finalbody
TryStar body handlers orelse finalbody
Tuple elts ctx
TypeAlias name type_params value
TypeIgnore lineno tag
TypeVar name bound default_value
TypeVarTuple name default_value
UnaryOp op operand
While test body orelse
With items body type_comment
Yield value
YieldFrom value
alias name asname
arg arg annotation type_comment
arguments posonlyargs args vararg kwonlyargs kw_defaults kwarg defaults
comprehension target iter ifs is_async
keyword arg value
match_case pattern guard body
withitem context_expr optional_vars
"""
) | dict.fromkeys(
    """
    AST Add And AugLoad AugStore BitAnd BitOr BitXor Break Continue Del Div Ellipsis Eq ExtSlice
    FloorDiv Gt GtE In Index Invert Is IsNot LShift Load Lt LtE MatMult Mod Mult Not NotEq NotIn Or
    Param Pass Pow RShift Store Sub Suite UAdd USub boolop cmpop excepthandler expr expr_context mod
    operator pattern slice stmt type_ignore type_param unaryop
    """.split(),
    (),
)

# Bounded recursion and decimal-string limits matching CPython 3.13 / kenosis.
MAX_NESTING: int = 100
MAX_INT_DIGITS: int = 4300


def iter_fields(node: ast.AST) -> Iterator[tuple[str, Any]]:
    """Yield `(field_name, value)` in pinned Python 3.13 order; missing newer fields yield `None`."""
    for name in NODE_FIELDS[type(node).__name__]:
        yield name, getattr(node, name, None)


def _refusal(reason: str, path: str, node: ast.AST | None = None) -> SyntaxError:
    return SyntaxError(reason, (path, getattr(node, "lineno", None), None, None))


def _join_pieces(values: list[ast.expr]) -> list[ast.expr]:
    """Normalize f-string parts by dropping empty literals and merging adjacent text literals."""
    pieces: list[ast.expr] = []
    for value in values:
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            if not value.value:
                continue
            if pieces and isinstance(pieces[-1], ast.Constant) and isinstance(pieces[-1].value, str):
                pieces[-1].value += value.value
                continue
        pieces.append(value)
    return pieces


def parse_source(src: str, path: str = "<submission>") -> ast.Module:
    """Parse one Python source file under the pinned Python 3.13 grammar.

    Raises `SyntaxError` on syntax newer than 3.13, NUL bytes, lone surrogates,
    excessive nesting, or over-long integer literals.
    """
    try:
        tree = ast.parse(src, path, feature_version=min(sys.version_info[:2], GRADING_VERSION))
    except (ValueError, RecursionError, MemoryError) as exc:
        raise _refusal(f"unreadable source: {exc}", path) from exc

    level: list[ast.AST] = [tree]
    for _ in range(MAX_NESTING):
        deeper: list[ast.AST] = []
        for node in level:
            if isinstance(node, ast.JoinedStr):
                node.values = _join_pieces(node.values)
            elif isinstance(node, ast.Constant) and type(node.value) is int:
                if abs(node.value) >= 10**MAX_INT_DIGITS:
                    raise _refusal(f"integer of more than {MAX_INT_DIGITS} digits", path, node)
            # Python 3.15 accepts comprehension unpacking regardless of feature_version.
            elif isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
                if isinstance(node.elt, ast.Starred):
                    raise _refusal("iterable unpacking cannot be used in comprehension", path, node)
            elif isinstance(node, ast.DictComp) and None in (node.key, node.value):
                raise _refusal("dict unpacking cannot be used in dict comprehension", path, node)
            deeper.extend(ast.iter_child_nodes(node))
        if not deeper:
            return tree
        level = deeper
    raise _refusal(f"nested more than {MAX_NESTING} levels deep", path, level[0])


def write_source(tree: ast.Module, path: str = "<submission>") -> str:
    """Emit canonical source text for `tree` and verify exact AST round-trip."""
    text = ast.unparse(tree) + "\n"
    try:
        same = ast.dump(parse_source(text, path)) == ast.dump(tree)
    except SyntaxError:
        same = False
    if not same:
        raise _refusal("source cannot round-trip cleanly through AST unparse", path)
    return text
