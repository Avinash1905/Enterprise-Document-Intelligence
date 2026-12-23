"""Metadata filter AST compiler and evaluator for retrieval predicates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Union

from edi.indexing.base import FilterPredicate, IndexingError

_MISSING = object()


class FilterSyntaxError(IndexingError):
    """Raised when a metadata filter expression is malformed."""


@dataclass(frozen=True, slots=True)
class ComparisonNode:
    """Leaf comparison node evaluating a single metadata field."""

    field: str
    op: str
    value: Any


@dataclass(frozen=True, slots=True)
class LogicalNode:
    """Boolean conjunction (``and``) or disjunction (``or``) over child AST nodes."""

    op: str
    children: tuple[FilterNode, ...]


@dataclass(frozen=True, slots=True)
class NotNode:
    """Boolean negation over a single child AST node."""

    child: FilterNode


@dataclass(frozen=True, slots=True)
class MatchAllNode:
    """Tautology node used for empty filter expressions."""


FilterNode = Union[ComparisonNode, LogicalNode, NotNode, MatchAllNode]

_SUPPORTED_OPS = frozenset(
    {"$eq", "$ne", "$gt", "$gte", "$lt", "$lte", "$in", "$nin", "$contains", "$starts_with", "$exists"}
)


def _lookup_path(metadata: Mapping[str, Any], dotted_path: str) -> Any:
    current: Any = metadata
    for part in dotted_path.split("."):
        if isinstance(current, Mapping) and part in current:
            current = current[part]
        else:
            return _MISSING
    return current


def parse_filter(expr: Mapping[str, Any] | None) -> FilterNode:
    """Parse a Mongo-style metadata filter dictionary into a typed AST."""
    if not expr:
        return MatchAllNode()
    nodes: list[FilterNode] = []
    for key, value in expr.items():
        if key == "$and":
            if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
                raise FilterSyntaxError("$and expects a sequence of filter objects")
            children = tuple(parse_filter(sub) for sub in value)
            if not children:
                raise FilterSyntaxError("$and must contain at least one sub-expression")
            nodes.append(LogicalNode(op="and", children=children))
        elif key == "$or":
            if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
                raise FilterSyntaxError("$or expects a sequence of filter objects")
            children = tuple(parse_filter(sub) for sub in value)
            if not children:
                raise FilterSyntaxError("$or must contain at least one sub-expression")
            nodes.append(LogicalNode(op="or", children=children))
        elif key == "$not":
            if not isinstance(value, Mapping):
                raise FilterSyntaxError("$not expects a filter mapping")
            nodes.append(NotNode(child=parse_filter(value)))
        elif key.startswith("$"):
            raise FilterSyntaxError(f"Unsupported logical operator: {key}")
        else:
            if not key or not isinstance(key, str):
                raise FilterSyntaxError("Field names must be non-empty strings")
            if isinstance(value, Mapping) and any(str(k).startswith("$") for k in value):
                for op, target in value.items():
                    if op not in _SUPPORTED_OPS:
                        raise FilterSyntaxError(f"Unsupported comparison operator: {op}")
                    if op in {"$in", "$nin"} and (
                        not isinstance(target, Sequence) or isinstance(target, (str, bytes))
                    ):
                        raise FilterSyntaxError(f"{op} requires a list/tuple of values")
                    nodes.append(ComparisonNode(field=key, op=op, value=target))
            else:
                nodes.append(ComparisonNode(field=key, op="$eq", value=value))

    if len(nodes) == 1:
        return nodes[0]
    return LogicalNode(op="and", children=tuple(nodes))


def _eval_comparison(actual: Any, op: str, expected: Any) -> bool:
    if op == "$exists":
        exists = actual is not _MISSING and actual is not None
        return exists is bool(expected)
    if actual is _MISSING:
        return op == "$ne" or op == "$nin"
    if op == "$eq":
        return actual == expected
    if op == "$ne":
        return actual != expected
    if op == "$in":
        return actual in expected
    if op == "$nin":
        return actual not in expected
    if op == "$contains":
        if isinstance(actual, str) and isinstance(expected, str):
            return expected.lower() in actual.lower()
        if isinstance(actual, (list, tuple, set, frozenset)):
            return expected in actual
        return False
    if op == "$starts_with":
        return isinstance(actual, str) and isinstance(expected, str) and actual.startswith(expected)
    try:
        if op == "$gt":
            return bool(actual > expected)
        if op == "$gte":
            return bool(actual >= expected)
        if op == "$lt":
            return bool(actual < expected)
        if op == "$lte":
            return bool(actual <= expected)
    except TypeError:
        return False
    raise FilterSyntaxError(f"Unsupported operator at runtime: {op}")


def evaluate_node(node: FilterNode, metadata: Mapping[str, Any]) -> bool:
    """Evaluate a compiled filter AST node against a metadata mapping."""
    if isinstance(node, MatchAllNode):
        return True
    if isinstance(node, ComparisonNode):
        actual = _lookup_path(metadata, node.field)
        return _eval_comparison(actual, node.op, node.value)
    if isinstance(node, LogicalNode):
        if node.op == "and":
            return all(evaluate_node(child, metadata) for child in node.children)
        return any(evaluate_node(child, metadata) for child in node.children)
    if isinstance(node, NotNode):
        return not evaluate_node(node.child, metadata)
    raise FilterSyntaxError(f"Unknown AST node type: {type(node).__name__}")


def compile_filter(expr: Mapping[str, Any] | None) -> FilterPredicate:
    """Compile a filter dictionary into a reusable predicate callable."""
    ast = parse_filter(expr)
    return lambda metadata: evaluate_node(ast, metadata)


def evaluate_filter(expr: Mapping[str, Any] | None, metadata: Mapping[str, Any]) -> bool:
    """Convenience helper parsing and evaluating ``expr`` in one step."""
    return evaluate_node(parse_filter(expr), metadata)


def format_ast(node: FilterNode) -> str:
    """Render a filter AST as a readable logical expression for diagnostics."""
    if isinstance(node, MatchAllNode):
        return "TRUE"
    if isinstance(node, ComparisonNode):
        return f"({node.field} {node.op} {node.value!r})"
    if isinstance(node, NotNode):
        return f"(NOT {format_ast(node.child)})"
    if isinstance(node, LogicalNode):
        joiner = f" {node.op.upper()} "
        return "(" + joiner.join(format_ast(c) for c in node.children) + ")"
    raise FilterSyntaxError(f"Unknown AST node type: {type(node).__name__}")
